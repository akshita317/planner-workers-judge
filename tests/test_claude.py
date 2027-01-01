"""ClaudeLLM through the real SDK, against a fake HTTP transport."""

import json

import anthropic
import httpx2
import pytest

from pipeline.llm import MODEL, ClaudeLLM, LLMError
from pipeline.models import WorkerAnswer


def claude(status=200, text='{"answer": "hi"}', stop_reason="end_turn", seen=None):
    def handle(request):
        if seen is not None:
            seen.append(json.loads(request.content))
        if status != 200:
            error = {"type": "error", "error": {"type": "x", "message": "x"}}
            return httpx2.Response(status, json=error)
        body = {
            "id": "msg_1", "type": "message", "role": "assistant", "model": MODEL,
            "content": [{"type": "text", "text": text}],
            "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        return httpx2.Response(200, json=body)

    llm = ClaudeLLM.__new__(ClaudeLLM)
    llm.model = MODEL
    llm.client = anthropic.AsyncAnthropic(
        api_key="test", max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handle)),
    )
    return llm


async def test_success_and_request_shape():
    seen = []
    result = await claude(seen=seen).ask("sys", "prompt", WorkerAnswer)
    assert result.answer == "hi"
    assert seen[0]["output_config"]["effort"] == "medium"
    assert seen[0]["output_config"]["format"]["type"] == "json_schema"
    assert seen[0]["fallbacks"] == "default"


@pytest.mark.parametrize(
    "reply, retryable",
    [
        ({"status": 401}, False),
        ({"status": 400}, False),
        ({"status": 429}, True),
        ({"status": 529}, True),
        ({"text": '{"answer": "cut'}, True),
        ({"stop_reason": "refusal"}, False),
        ({"stop_reason": "schema_enforcement_failed"}, True),
    ],
)
async def test_failures_are_classified(reply, retryable):
    with pytest.raises(LLMError) as e:
        await claude(**reply).ask("sys", "prompt", WorkerAnswer)
    assert e.value.retryable is retryable

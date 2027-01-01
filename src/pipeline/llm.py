"""Model access. The graph only knows the `LLM` protocol, so tests need no network."""

import asyncio
from typing import Protocol, TypeVar

import anthropic
from pydantic import BaseModel, ValidationError

from .models import Judgement, Plan, PlannedTask, Verdict, WorkerAnswer

T = TypeVar("T", bound=BaseModel)
MODEL = "claude-opus-5-6"


class LLMError(Exception):
    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


class LLM(Protocol):
    async def ask(self, system: str, prompt: str, schema: type[T]) -> T: ...


class ClaudeLLM:
    """Calls Claude. The SDK already retries 429s, 5xxs and connection errors."""

    def __init__(self, model: str = MODEL) -> None:
        self.model = model
        self.client = anthropic.AsyncAnthropic()
        if not (self.client.api_key or self.client.auth_token or self.client.credentials):
            raise LLMError(
                "no Anthropic credentials found: set ANTHROPIC_API_KEY, or use --offline",
                retryable=False,
            )

    async def ask(self, system: str, prompt: str, schema: type[T]) -> T:
        try:
            response = await self.client.beta.messages.parse(
                model=self.model,
                max_tokens=16000,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_format=schema,
                output_config={"effort": "medium"},
                # If a safety classifier declines, the API retries on another model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except ValidationError as e:
            raise LLMError("model output did not match the schema", retryable=True) from e
        except anthropic.RateLimitError as e:
            raise LLMError("rate limited", retryable=True) from e
        except anthropic.APIStatusError as e:
            # Bad key, bad request and so on fail the same way every time.
            raise LLMError(f"API error {e.status_code}", retryable=e.status_code >= 500) from e
        except anthropic.APIConnectionError as e:
            raise LLMError("could not reach the API", retryable=True) from e

        if response.stop_reason != "end_turn" or response.parsed_output is None:
            raise LLMError(
                f"no usable output (stop_reason={response.stop_reason})",
                retryable=response.stop_reason != "refusal",
            )
        return response.parsed_output


class OfflineLLM:
    """Scripted replies, no model involved. Shows how the graph behaves, not answer quality."""

    def __init__(self, delay: float = 0.5) -> None:
        self.delay = delay

    async def ask(self, system: str, prompt: str, schema: type[T]) -> T:
        await asyncio.sleep(self.delay)
        if schema is Plan:
            angles = ["Background", "Benefits", "Risks"]
            tasks = [PlannedTask(title=a, instructions=f"Cover: {a}") for a in angles]
            return schema.model_validate(Plan(tasks=tasks).model_dump())
        if schema is WorkerAnswer:
            return schema.model_validate({"answer": "[offline scripted answer]"})
        if schema is Judgement:
            verdicts = []
            for block in prompt.split('<answer task_id="')[1:]:
                task_id, body = block.split('"', 1)
                ok = BAD_ANSWER not in body
                verdicts.append(
                    Verdict(
                        task_id=task_id,
                        accepted=ok,
                        score=4 if ok else 1,
                        feedback="On topic." if ok else "Does not answer the task.",
                    )
                )
            return schema.model_validate(Judgement(verdicts=verdicts).model_dump())
        raise NotImplementedError(schema)


BAD_ANSWER = "lorem ipsum"

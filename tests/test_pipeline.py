import asyncio

import pytest

from pipeline.faults import Fault
from pipeline.graph import Config, PlanError, build_graph
from pipeline.llm import LLMError, OfflineLLM
from pipeline.models import Judgement, Plan, Status, WorkerAnswer


class SpyLLM(OfflineLLM):
    """Offline replies, plus call counts and optional overrides per schema."""

    def __init__(self, **overrides):
        super().__init__(delay=0)
        self.overrides = overrides
        self.prompts = {"Plan": [], "WorkerAnswer": [], "Judgement": []}

    async def ask(self, system, prompt, schema):
        self.prompts[schema.__name__].append(prompt)
        if override := self.overrides.get(schema.__name__):
            return await override()
        return await super().ask(system, prompt, schema)


async def run(llm, *faults, **config):
    config = Config(faults=[Fault.parse(f) for f in faults], **config)
    return await build_graph(llm, config).ainvoke({"question": "q"})


async def test_all_workers_succeed():
    llm = SpyLLM()
    out = await run(llm)
    assert out["status"] == "complete"
    assert len(llm.prompts["WorkerAnswer"]) == 3
    assert "Missing" not in out["report"]


async def test_workers_overlap():
    # Each worker waits until all three are running; run one by one this would time out.
    barrier = asyncio.Barrier(3)

    async def wait_for_others():
        await barrier.wait()
        return WorkerAnswer(answer="ok")

    out = await run(SpyLLM(WorkerAnswer=wait_for_others), worker_timeout=5, max_rounds=1)
    assert out["status"] == "complete"


@pytest.mark.parametrize("kind", ["crash", "hang"])
async def test_one_failure_is_retried_alone(kind):
    llm = SpyLLM()
    out = await run(llm, f"w2:{kind}", worker_timeout=0.2)
    assert out["status"] == "complete"
    assert {k: r.attempt for k, r in out["results"].items()} == {"w1": 1, "w2": 2, "w3": 1}
    # w1 and w3 once, w2 on its retry (the injected fault replaces its first call).
    assert len(llm.prompts["WorkerAnswer"]) == 3


async def test_rejected_answer_is_redone_with_feedback():
    llm = SpyLLM()
    out = await run(llm, "w2:bad")
    assert out["status"] == "complete"
    assert "rejected: Does not answer the task." in llm.prompts["WorkerAnswer"][-1]
    # The second review only contains the redone task.
    assert 'task_id="w1"' not in llm.prompts["Judgement"][1]


async def test_worker_that_never_recovers_gives_partial_report():
    out = await run(SpyLLM(), "w2:crash:always")
    assert out["status"] == "partial"
    assert out["results"]["w2"].attempt == 3
    assert "w2 Benefits: failed after 3 attempt(s), RuntimeError: injected crash" in out["report"]
    assert "## Background" in out["report"] and "## Risks" in out["report"]


async def test_permanent_error_is_not_retried():
    out = await run(SpyLLM(), "w2:fatal:always")
    assert out["status"] == "partial"
    assert out["results"]["w2"].attempt == 1


async def test_every_worker_fails():
    llm = SpyLLM()
    out = await run(llm, *(f"w{i}:crash:always" for i in (1, 2, 3)))
    assert out["status"] == "failed"
    assert llm.prompts["Judgement"] == []


async def test_judge_failure_never_counts_as_approval():
    async def broken():
        raise LLMError("down", retryable=True)

    out = await run(SpyLLM(Judgement=broken))
    assert out["status"] == "failed"
    assert out["report"].count("(NOT REVIEWED)") == 3
    assert "judge did not finish" in out["report"]


async def test_missing_verdict_is_a_rejection():
    async def silent():
        return Judgement(verdicts=[])

    out = await run(SpyLLM(Judgement=silent), max_rounds=2)
    assert out["status"] == "failed"
    assert all(r.status is Status.REJECTED for r in out["results"].values())


async def test_planner_failures_stop_the_run():
    async def empty():
        return Plan(tasks=[])

    async def broken():
        raise LLMError("down", retryable=True)

    for planner in (empty, broken):
        with pytest.raises(PlanError):
            await run(SpyLLM(Plan=planner))


async def test_plan_is_capped():
    out = await run(SpyLLM(), max_workers=2)
    assert list(out["results"]) == ["w1", "w2"]


@pytest.mark.parametrize("text", ["w1", "w1:nope", ":crash", "w1:crash:sometimes"])
def test_bad_fault_spec(text):
    with pytest.raises(ValueError):
        Fault.parse(text)

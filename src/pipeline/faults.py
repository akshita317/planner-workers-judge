"""Deliberate worker failures, so the recovery paths can be seen and tested."""

import asyncio
from dataclasses import dataclass

from .llm import BAD_ANSWER, LLMError

KINDS = ("crash", "hang", "bad", "fatal")


@dataclass(frozen=True)
class Fault:
    """`task_id:kind` breaks the first attempt, `task_id:kind:always` breaks every one."""

    task_id: str
    kind: str
    always: bool = False

    @classmethod
    def parse(cls, text: str) -> "Fault":
        task_id, _, rest = text.partition(":")
        kind, _, when = rest.partition(":")
        if not task_id or kind not in KINDS or when not in ("", "always"):
            raise ValueError(f"expected TASK:KIND[:always] with KIND in {KINDS}, got {text!r}")
        return cls(task_id, kind, when == "always")

    async def trigger(self) -> str:
        """Raise, hang, or return a useless answer."""
        if self.kind == "crash":
            raise RuntimeError("injected crash")
        if self.kind == "fatal":
            raise LLMError("injected permanent error", retryable=False)
        if self.kind == "hang":
            await asyncio.Event().wait()
        return BAD_ANSWER

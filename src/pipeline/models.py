"""Data passed between the agents. *Plan* and *Judgement* are model output schemas."""

from enum import StrEnum

from pydantic import BaseModel, Field


class PlannedTask(BaseModel):
    title: str
    instructions: str = Field(description="Self-contained: the worker sees nothing else.")


class Plan(BaseModel):
    tasks: list[PlannedTask]


class WorkerAnswer(BaseModel):
    answer: str


class Verdict(BaseModel):
    task_id: str
    accepted: bool
    score: int = Field(description="1 (useless) to 5 (excellent)")
    feedback: str = Field(description="What to fix if rejected, otherwise one short reason.")


class Judgement(BaseModel):
    verdicts: list[Verdict]


class Task(BaseModel):
    """A planned task with an id assigned by our code, so ids are always unique."""

    id: str
    title: str
    instructions: str


class Status(StrEnum):
    ANSWERED = "answered"  # worker finished, judge has not decided yet
    FAILED = "failed"  # worker raised or timed out
    ACCEPTED = "accepted"
    REJECTED = "rejected"


class TaskResult(BaseModel):
    task_id: str
    attempt: int
    status: Status
    answer: str = ""
    error: str = ""
    retryable: bool = True
    score: int | None = None
    feedback: str = ""

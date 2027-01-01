# planner-workers-judge

A small [LangGraph](https://github.com/langchain-ai/langgraph) pipeline. One agent plans, several
work in parallel, and one judges the answers. It is built around one question: **what happens when
a worker fails?**

```mermaid
flowchart LR
    Q([question]) --> P[planner]
    P --> W1[worker w1]
    P --> W2[worker w2]
    P --> W3[worker w3]
    W1 --> J[judge]
    W2 --> J
    W3 --> J
    J -- "redo only failed or rejected tasks" --> W2
    J -- "all accepted, or out of rounds" --> R[report]
```

## Try it without an API key

Needs [uv](https://docs.astral.sh/uv/). `--offline` uses scripted replies instead of a model, so it
shows how the pipeline behaves, not answer quality.

```bash
uv run pipeline "Should we adopt LangGraph?" --offline --fault w2:crash
```

Real output, with w2 crashing on its first attempt:

```
[ 0.64s] planner  3 tasks: w1=Background, w2=Benefits, w3=Risks
[ 0.64s] w1       start (attempt 1)
[ 0.64s] w2       start (attempt 1)
[ 0.64s] w2       FAILED RuntimeError: injected crash
[ 0.64s] w3       start (attempt 1)
[ 1.15s] w1       done
[ 1.15s] w3       done
[ 1.65s] judge    w1 accepted: On topic.
[ 1.65s] judge    w3 accepted: On topic.
[ 1.66s] w2       start (attempt 2)
[ 2.16s] w2       done
[ 2.67s] judge    w2 accepted: On topic.
```

w1 and w3 finish as normal, and only w2 runs again. If w2 never recovers
(`--fault w2:crash:always`), the report says so:

```
Status: partial (2/3 accepted)
...
## Missing
- w2 Benefits: failed after 3 attempt(s), RuntimeError: injected crash
```

## What happens when something fails

| Failure | Try it with | Result |
|---|---|---|
| Worker crashes | `--fault w2:crash` | Others keep going, w2 is retried |
| Worker hangs | `--fault w2:hang --timeout 2` | Cut off at the timeout, then retried |
| Worker gives a poor answer | `--fault w2:bad` | Judge rejects it, w2 retries with the feedback |
| Error that retrying can't fix | `--fault w2:fatal` | Not retried, listed under Missing |
| Worker never recovers | `--fault w2:crash:always` | Partial report that names the gap |
| Judge fails | covered by tests | Answers are kept but marked NOT REVIEWED |
| Planner fails | covered by tests | Run stops, since there is nothing to work on |

Exit codes: `0` complete, `1` partial, `2` failed.

## Run it with Claude

```bash
export ANTHROPIC_API_KEY=...     # PowerShell: $env:ANTHROPIC_API_KEY = "..."
uv run pipeline "Should a 5-person startup use Kubernetes?"
```

It uses `claude-opus-5-6`, which requires 30-day data retention. With default settings a run makes
at most 16 model calls (1 plan, 4 workers x 3 rounds, 3 reviews), plus any SDK retries.

## Design choices

- **Workers return failures as data.** An uncaught exception in a LangGraph node ends the whole
  run, so each worker catches its own and records a `FAILED` result.
- **Accepted work is never repeated.** Retries go only to failed or rejected tasks.
- **Code decides the final status, not the judge.** The judge can't approve a task that has no
  answer, and a task the judge skips counts as rejected.

## Limitations

- Workers have no tools or web access. They answer from what the model already knows.
- Progress is kept in memory, so stopping the process loses the run.
- The judge uses the same model as the workers and may share its blind spots.

## Code and tests

[graph.py](src/pipeline/graph.py) has the agents and routing, [llm.py](src/pipeline/llm.py) the
model calls, and [faults.py](src/pipeline/faults.py) the injected failures.

```bash
uv run pytest
```

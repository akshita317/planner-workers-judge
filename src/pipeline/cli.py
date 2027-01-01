import argparse
import asyncio
import sys
import time

import anthropic

from .faults import KINDS, Fault
from .graph import Config, PlanError, build_graph
from .llm import ClaudeLLM, LLMError, OfflineLLM

EXIT_CODES = {"complete": 0, "partial": 1, "failed": 2}


async def run(question: str, llm, config: Config) -> str:
    start = time.perf_counter()
    final: dict = {}
    graph = build_graph(llm, config)
    async for mode, chunk in graph.astream(
        {"question": question}, stream_mode=["custom", "values"]
    ):
        if mode == "custom":
            print(f"[{time.perf_counter() - start:5.2f}s] {chunk}", flush=True)
        else:
            final = chunk
    print(f"\n{final['report']}")
    return final["status"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Planner, parallel workers, judge.")
    parser.add_argument("question")
    parser.add_argument("--offline", action="store_true", help="scripted replies, no API calls")
    parser.add_argument(
        "--fault",
        action="append",
        default=[],
        type=Fault.parse,
        metavar="TASK:KIND[:always]",
        help=f"break a worker on purpose, e.g. w2:crash. Kinds: {', '.join(KINDS)}",
    )
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=120, help="seconds per worker attempt")
    args = parser.parse_args()
    if min(args.max_workers, args.max_rounds) < 1 or args.timeout <= 0:
        parser.error("--max-workers and --max-rounds must be at least 1, --timeout above 0")
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles may default to cp1252.

    config = Config(args.max_workers, args.max_rounds, args.timeout, args.fault)
    try:
        llm = OfflineLLM() if args.offline else ClaudeLLM()
        status = asyncio.run(run(args.question, llm, config))
    except (PlanError, LLMError, anthropic.AnthropicError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return EXIT_CODES[status]


if __name__ == "__main__":
    sys.exit(main())

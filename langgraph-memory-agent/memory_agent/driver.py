"""Driver for the memory agent.

Two entry points:
  - chat(...)  : single-turn programmatic invocation
  - repl(...)  : interactive stdin/stdout loop (used by the CLI)

Both inject InMemorySaver + InMemoryStore by default. For durable runs,
build the graph yourself with `build_memory_graph(checkpointer=..., store=...)`
and pass it via the `graph=` argument.
"""
from __future__ import annotations

import argparse
import logging
import sys
import uuid

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from .graph import build_memory_graph


def chat(
    user_text: str,
    user_id: str,
    thread_id: str,
    graph=None,
) -> str:
    """Send one user message; return the assistant's reply text.

    `graph` may be reused across calls to preserve checkpointer state.
    Pass the same `thread_id` to continue a conversation; vary `user_id`
    to switch which long-term memory namespace is loaded.
    """
    graph = graph or build_memory_graph(
        checkpointer=InMemorySaver(),
        store=InMemoryStore(),
    )
    config = {"configurable": {"user_id": user_id, "thread_id": thread_id}}
    final_msg = None
    for chunk in graph.stream(
        {"messages": [HumanMessage(user_text)]},
        config,
        stream_mode="values",
    ):
        final_msg = chunk["messages"][-1]
    return final_msg.content if final_msg is not None else ""


def repl(user_id: str, thread_id: str | None = None) -> int:
    """Interactive REPL. Builds the graph once and threads it through chat()."""
    thread_id = thread_id or str(uuid.uuid4())
    graph = build_memory_graph(
        checkpointer=InMemorySaver(),
        store=InMemoryStore(),
    )
    print(
        f"[memory_agent] user_id={user_id} thread_id={thread_id}",
        file=sys.stderr,
    )
    print("[memory_agent] type 'exit' or send EOF to quit.", file=sys.stderr)
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            return 0
        if not line:
            continue
        if line.lower() in {"exit", "quit"}:
            return 0
        reply = chat(line, user_id=user_id, thread_id=thread_id, graph=graph)
        print(reply)


# ---------- CLI ----------

def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="memory_agent",
        description="Run the memory agent (profile + todo + instructions) as a REPL.",
    )
    p.add_argument(
        "--user-id",
        required=True,
        help="Identifier for memory namespacing in the BaseStore",
    )
    p.add_argument(
        "--thread-id",
        default=None,
        help="Resume an existing thread (default: new uuid4)",
    )
    p.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="INFO-level logging to stderr",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stderr,
    )
    load_dotenv()
    return repl(user_id=args.user_id, thread_id=args.thread_id)


if __name__ == "__main__":
    raise SystemExit(main())

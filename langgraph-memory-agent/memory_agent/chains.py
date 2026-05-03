"""Pure functions wrapping LLM / Trustcall calls for the memory agent.

Chains are state-agnostic: they take primitives (message lists, prior
memories, current instructions) and return primitives. Graph nodes in
nodes.py adapt store reads/writes around these calls.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
    merge_message_runs,
)
from trustcall import create_extractor

from .llm import llm_for
from .prompts import (
    CREATE_INSTRUCTIONS,
    MODEL_SYSTEM_MESSAGE,
    TRUSTCALL_INSTRUCTION,
)
from .schemas import Profile, ToDo, UpdateMemory
from .trustcall_utils import Spy, summarize_tool_calls


# Existing-memories payload shape expected by Trustcall:
#   list of (doc_key, schema_name, value_dict)
ExistingMemories = list[tuple[str, str, dict]] | None


# Profile extractor is stateless — build once and reuse. The ToDo
# extractor needs a per-call Spy listener, so it's built in extract_todos.
_PROFILE_EXTRACTOR = create_extractor(
    llm_for("extractor"),
    tools=[Profile],
    tool_choice="Profile",
)


def _trustcall_messages(history: list[BaseMessage]) -> list[BaseMessage]:
    """Reshape chat history for a Trustcall extractor.

    - Prepends the time-stamped TRUSTCALL_INSTRUCTION as a SystemMessage.
    - Drops history[-1], which is the AIMessage carrying the UpdateMemory
      tool call from task_mAIstro; Trustcall reasons over the *prior* turns.
    - Merges consecutive same-role runs (Anthropic-friendly).
    """
    sys = SystemMessage(
        TRUSTCALL_INSTRUCTION.format(time=datetime.now().isoformat())
    )
    return list(merge_message_runs(messages=[sys, *history[:-1]]))


def decide_memory_update(
    history: list[BaseMessage],
    user_profile: dict | None,
    todo: str,
    instructions: str,
) -> BaseMessage:
    """Run task_mAIstro: respond to the user, optionally calling UpdateMemory.

    Tool calls are sequential (parallel_tool_calls=False) so the router can
    dispatch one update node per turn.
    """
    sys = SystemMessage(
        MODEL_SYSTEM_MESSAGE.format(
            user_profile=user_profile,
            todo=todo,
            instructions=instructions,
        )
    )
    return (
        llm_for("chat")
        .bind_tools([UpdateMemory], parallel_tool_calls=False)
        .invoke([sys, *history])
    )


def extract_profile(
    history: list[BaseMessage],
    existing: ExistingMemories,
) -> dict[str, Any]:
    """Run the Profile extractor over chat history; return Trustcall's raw result."""
    return _PROFILE_EXTRACTOR.invoke({
        "messages": _trustcall_messages(history),
        "existing": existing,
    })


def extract_todos(
    history: list[BaseMessage],
    existing: ExistingMemories,
) -> tuple[dict[str, Any], str]:
    """Run the ToDo extractor with a Spy attached.

    Returns (raw result, human-readable change summary). The summary is
    surfaced back to the user via the ToolMessage so they see what changed.
    """
    spy = Spy()
    extractor = create_extractor(
        llm_for("extractor"),
        tools=[ToDo],
        tool_choice="ToDo",
        enable_inserts=True,
    ).with_listeners(on_end=spy)

    result = extractor.invoke({
        "messages": _trustcall_messages(history),
        "existing": existing,
    })
    return result, summarize_tool_calls(spy.called_tools, schema_name="ToDo")


def rewrite_instructions(
    history: list[BaseMessage],
    current_instructions: str | None,
) -> str:
    """Reflect on the conversation and emit a refreshed instruction string."""
    sys = SystemMessage(
        CREATE_INSTRUCTIONS.format(current_instructions=current_instructions)
    )
    msg = llm_for("chat").invoke([
        sys,
        *history[:-1],  # drop the trailing UpdateMemory tool-call AIMessage
        HumanMessage("Please update the instructions based on the conversation"),
    ])
    return msg.content

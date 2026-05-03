"""Graph node functions for the memory agent.

Nodes own everything that touches LangGraph runtime:
  - reading/writing the BaseStore (cross-thread long-term memory)
  - returning ToolMessages that close out the UpdateMemory tool call
  - dispatching via the conditional router

All model interaction is delegated to chains.py.

Graph state is plain `MessagesState`: there is no fan-in or per-node
custom state. Cross-conversation memory lives in the BaseStore, namespaced
by user_id, not in graph state.
"""
from __future__ import annotations

import uuid

# from langchain_core.runnables import RunnableConfig
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, MessagesState
from langgraph.store.base import BaseStore

from . import configuration  # user_id lives here

from .chains import (
    ExistingMemories,
    decide_memory_update,
    extract_profile,
    extract_todos,
    rewrite_instructions,
)


# Internal node-name constants for the router.
# These are strings (not N.*) to avoid a circular import: graph.py imports
# from nodes.py, so nodes.py can't import N from graph.py.
# THESE MUST MATCH THE VALUES IN graph.py.
_UPDATE_PROFILE = "update_profile"
_UPDATE_TODOS = "update_todos"
_UPDATE_INSTRUCTIONS = "update_instructions"

# update_type → next node
_ROUTE: dict[str, str] = {
    "user":         _UPDATE_PROFILE,
    "todo":         _UPDATE_TODOS,
    "instructions": _UPDATE_INSTRUCTIONS,
}


# ---------- helpers ----------

def _user_id(config: RunnableConfig) -> str:
    return configuration.Configuration.from_runnable_config(config).user_id


def _format_existing(items, schema_name: str) -> ExistingMemories:
    """Reshape store.search() items into Trustcall's `existing` payload."""
    return (
        [(it.key, schema_name, it.value) for it in items]
        if items
        else None
    )


def _tool_response(state: MessagesState, content: str) -> dict:
    """Build the ToolMessage that closes the UpdateMemory call from task_mAIstro."""
    tool_call_id = state["messages"][-1].tool_calls[0]["id"]
    return {
        "messages": [{
            "role": "tool",
            "content": content,
            "tool_call_id": tool_call_id,
        }],
    }


# ---------- chat node ----------

def task_mAIstro(
    state: MessagesState,
    config: RunnableConfig,
    store: BaseStore,
) -> dict:
    """Load all three memory namespaces, then run the chat/decide chain."""
    user_id = _user_id(config)

    profile_items = store.search(("profile", user_id))
    user_profile = profile_items[0].value if profile_items else None

    todo_items = store.search(("todo", user_id))
    todo = "\n".join(f"{m.value}" for m in todo_items)

    instr_items = store.search(("instructions", user_id))
    instructions = instr_items[0].value if instr_items else ""

    response = decide_memory_update(
        history=state["messages"],
        user_profile=user_profile,
        todo=todo,
        instructions=instructions,
    )
    return {"messages": [response]}


# ---------- memory writer nodes ----------

def update_profile(
    state: MessagesState,
    config: RunnableConfig,
    store: BaseStore,
) -> dict:
    """Run the Profile extractor and persist its results to the store."""
    namespace = ("profile", _user_id(config))
    existing = _format_existing(store.search(namespace), "Profile")

    result = extract_profile(state["messages"], existing)
    for r, rmeta in zip(result["responses"], result["response_metadata"]):
        store.put(
            namespace,
            rmeta.get("json_doc_id", str(uuid.uuid4())),
            r.model_dump(mode="json"),
        )
    return _tool_response(state, "updated profile")


def update_todos(
    state: MessagesState,
    config: RunnableConfig,
    store: BaseStore,
) -> dict:
    """Run the ToDo extractor, persist results, return a change summary."""
    namespace = ("todo", _user_id(config))
    existing = _format_existing(store.search(namespace), "ToDo")

    result, change_summary = extract_todos(state["messages"], existing)
    for r, rmeta in zip(result["responses"], result["response_metadata"]):
        store.put(
            namespace,
            rmeta.get("json_doc_id", str(uuid.uuid4())),
            r.model_dump(mode="json"),
        )
    return _tool_response(state, change_summary)


def update_instructions(
    state: MessagesState,
    config: RunnableConfig,
    store: BaseStore,
) -> dict:
    """Rewrite the user's ToDo-update instructions and overwrite in store."""
    namespace = ("instructions", _user_id(config))
    existing = store.get(namespace, "user_instructions")

    new_text = rewrite_instructions(
        state["messages"],
        current_instructions=existing.value if existing else None,
    )
    store.put(namespace, "user_instructions", {"memory": new_text})
    return _tool_response(state, "updated instructions")


# ---------- conditional router ----------

def route_message(
    state: MessagesState,
    config: RunnableConfig,
    store: BaseStore,
) -> str:
    """End the turn if no UpdateMemory tool call was made; otherwise dispatch."""
    last = state["messages"][-1]
    if not last.tool_calls:
        return END
    update_type = last.tool_calls[0]["args"]["update_type"]
    try:
        return _ROUTE[update_type]
    except KeyError as e:
        raise ValueError(f"Unknown update_type: {update_type!r}") from e

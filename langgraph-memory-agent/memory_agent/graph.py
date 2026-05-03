"""Graph wiring for the memory agent.

Exports:
  - N                  : node-name constants (kept in sync with the strings
                         hardcoded in nodes.py's router)
  - build_memory_graph : factory; pass real saver/store for CLI/prod runs,
                         pass nothing for `langgraph dev` / Studio
  - graph              : compiled instance with no checkpointer/store —
                         what Studio / langgraph.json picks up
"""
from langgraph.graph import END, START, MessagesState, StateGraph

from . import configuration

from .nodes import (
    route_message,
    task_mAIstro,
    update_instructions,
    update_profile,
    update_todos,
)


class N:
    TASK_MAISTRO        = "task_mAIstro"
    UPDATE_PROFILE      = "update_profile"
    UPDATE_TODOS        = "update_todos"
    UPDATE_INSTRUCTIONS = "update_instructions"


def build_memory_graph(checkpointer=None, store=None):
    """Build and compile the memory agent graph.

    Compile-arg policy mirrors the research pipeline:
      * LangGraph Studio / `langgraph dev`: pass None for both. The platform
        injects its own checkpointer + store and rejects supplied ones.
      * CLI / programmatic: caller supplies InMemorySaver + InMemoryStore
        (see driver.repl / driver.chat).
      * Production: caller supplies durable equivalents (Sqlite/Postgres
        savers, persistent stores).

    The hasattr() guards filter out anything that isn't a real saver/store
    instance — in particular Studio's sentinel values that would raise
    TypeError if passed through.
    """
    g = StateGraph(MessagesState, config_schema=configuration.Configuration)
    g.add_node(N.TASK_MAISTRO, task_mAIstro)
    g.add_node(N.UPDATE_PROFILE, update_profile)
    g.add_node(N.UPDATE_TODOS, update_todos)
    g.add_node(N.UPDATE_INSTRUCTIONS, update_instructions)

    g.add_edge(START, N.TASK_MAISTRO)
    g.add_conditional_edges(
        N.TASK_MAISTRO,
        route_message,
        [N.UPDATE_PROFILE, N.UPDATE_TODOS, N.UPDATE_INSTRUCTIONS, END],
    )
    g.add_edge(N.UPDATE_PROFILE, N.TASK_MAISTRO)
    g.add_edge(N.UPDATE_TODOS, N.TASK_MAISTRO)
    g.add_edge(N.UPDATE_INSTRUCTIONS, N.TASK_MAISTRO)

    compile_kwargs: dict = {}
    if hasattr(checkpointer, "put") and hasattr(checkpointer, "get_tuple"):
        compile_kwargs["checkpointer"] = checkpointer
    if hasattr(store, "search") and hasattr(store, "put"):
        compile_kwargs["store"] = store

    return g.compile(**compile_kwargs)


# Module-level compiled graph for `langgraph dev` / Studio.
# Equivalent to the original file's `graph = builder.compile()` export.
graph = build_memory_graph()

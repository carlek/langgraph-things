# memory_agent — usage

## Layout

```
langgraph-memory-agent/
├── configuration.py          # configuration (see below)
├── langgraph.json            # if using Studio / `langgraph dev`
├── .env                      # ANTHROPIC_API_KEY, TAVILY_API_KEY, etc.
└── memory_agent/             # the package
    ├── __init__.py
    ├── __main__.py
    ├── schemas.py
    ├── prompts.py
    ├── llm.py
    ├── trustcall_utils.py
    ├── chains.py
    ├── nodes.py
    ├── graph.py
    └── driver.py
```

`configuration.py` lives **outside** the package because `nodes.py` and `graph.py` import it as a top-level module.

## Install

```bash
pip install -e .
```

## CLI (REPL)

```bash
python -m memory_agent --user-id elrack
python -m memory_agent --user-id elrack --thread-id existing-uuid -v
```

- `user-id` namespaces long-term memory in the store
- `thread-id` resumes a checkpointed conversation; defaults to a fresh uuid4
- both saver and store default to in-memory (lost when the process exits)

Example session:

```
> remind me to renew my passport next month
[assistant lists the new todo back to you]
> I'm a senior full-stack engineer in Toronto
[profile updated silently]
> when adding tasks, always include estimated time
[instructions updated silently]
```

## Programmatic — single turn

```python
from memory_agent import chat

reply = chat(
    "remind me to renew my passport next month",
    user_id="elrack",
    thread_id="conv-001",
)
print(reply)
```

Each call without a reused `graph=` builds a fresh in-memory store/saver — fine for one-shots. For multi-turn, build the graph once:

## Programmatic — conversation

```python
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from memory_agent import build_memory_graph, chat

graph = build_memory_graph(
    checkpointer=InMemorySaver(),
    store=InMemoryStore(),
)
cfg = dict(user_id="elrack", thread_id="conv-001", graph=graph)

print(chat("remind me to renew my passport next month", **cfg))
print(chat("actually make it next week, high priority", **cfg))
print(chat("what's on my list?", **cfg))
```

## Studio / langsmith

```bash
langgraph dev
```

The platform injects its own checkpointer and store; the `hasattr` guards in `build_memory_graph` ensure the module-level `graph = build_memory_graph()` doesn't clash.

In Studio's config panel, set `user_id` (and optionally `thread_id`) under `configurable`.

## Production — durable storage

```python
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore
from memory_agent import build_memory_graph

with PostgresStore.from_conn_string(DSN) as store, \
     PostgresSaver.from_conn_string(DSN) as saver:
    store.setup()
    saver.setup()
    graph = build_memory_graph(checkpointer=saver, store=store)
    # ... use graph.invoke / graph.stream as normal
```

Same pattern for `SqliteSaver` / `SqliteStore`.

## Inspecting what's in memory

```python
from langgraph.store.memory import InMemoryStore
from memory_agent import build_memory_graph, chat

store = InMemoryStore()
graph = build_memory_graph(store=store)
chat("I work at the Acme Software Factory", user_id="elrack", thread_id="t1", graph=graph)

print(store.search(("profile", "elrack")))
print(store.search(("todo", "elrack")))
print(store.search(("instructions", "elrack")))
```

Namespaces:

| Namespace                  | Schema   | Cardinality           |
|----------------------------|----------|-----------------------|
| `("profile", user_id)`     | Profile  | 1 doc per user        |
| `("todo", user_id)`        | ToDo     | N docs per user       |
| `("instructions", user_id)`| `{memory: str}` | 1 doc, key=`user_instructions` |

## Extending

- **New memory namespace** → add schema in `schemas.py`, extend `UpdateMemory.update_type` Literal, add a chain in `chains.py`, add a node + register in `_ROUTE` in `nodes.py`, add a `N.*` constant + wire edges in `graph.py`.
- **Different model per task** → split `llm_for("chat" | "extractor")` into finer task names; cached per call site.
- **Tracing** → port `observability.py` from the research pipeline and wrap chain functions with `@traced(...)`.

## Gotchas

- `parallel_tool_calls=False` is intentional — the router dispatches one update node per turn. If it is on, then multiple `tool_calls` entries in `route_message` and `_tool_response` must be handled.
- `extract_todos` builds a fresh extractor + Spy on every call (Spy carries per-invocation state). 
- `_trustcall_messages` drops `history[-1]` because that's the `AIMessage` carrying the `UpdateMemory` tool call from `task_mAIstro`. Trustcall reasons over *prior* turns, not over its own dispatch message.

# langgraph-memory-agent

A long-term memory chatbot built on [LangGraph](https://langchain-ai.github.io/langgraph/). The agent — **task_mAIstro** — chats with the user while curating three independent memory namespaces per user: a **Profile**, a **ToDo list**, and a free-text **Instructions** memory that captures how the user wants their todos managed. On each turn the chat node decides whether to reply directly or to dispatch an `UpdateMemory` tool call that routes to one of three [Trustcall](https://github.com/hinthornw/trustcall)-powered extractor nodes.

![Parent graph as rendered by LangGraph Studio](studio-graph.png)

## Credits / Inspiration

The design is adapted from the `4-memory-agent` notebook in LangChain Academy's [Intro to LangGraph](https://academy.langchain.com/courses/take/intro-to-langgraph/) course. The notebook is great for learning the ideas; the code here is a reorganization aimed at being runnable as an installable package, a CLI, a LangGraph Studio app, and a library — all from the same graph definition.

Key differences vs. the notebook:

- **Layered modules** instead of one cell-ordered notebook: configuration, prompts, schemas, llm, trustcall_utils, chains (LLM calls), nodes (graph handlers), graph (topology), driver (REPL + CLI).
- **Single graph, three run modes.** `build_memory_graph()` takes optional `checkpointer` and `store`. Studio injects its own, the CLI driver uses `InMemorySaver` + `InMemoryStore`, and production callers can pass `SqliteSaver` / `PostgresSaver` + matching stores — see [graph.py](memory_agent/graph.py).
- **Driver split into `chat()` and `repl()`.** `chat()` is a single-turn programmatic entry point; `repl()` wraps it for the CLI. See [driver.py](memory_agent/driver.py).
- **`hasattr` guards on compile** so the module-level `graph = build_memory_graph()` export works under `langgraph dev` (which rejects pre-supplied savers/stores) without changing the factory signature.

## Architecture

A single graph with one chat node and three memory-writer nodes:

```
START
  → task_mAIstro              # chat node: loads memories, replies OR emits UpdateMemory tool call
      ├─[no tool call]→ END
      ├─[update_type="user"]→         update_profile      → task_mAIstro
      ├─[update_type="todo"]→         update_todos        → task_mAIstro
      └─[update_type="instructions"]→ update_instructions → task_mAIstro
```

The chat node always runs first. It loads all three memory namespaces from the `BaseStore` (namespaced by `user_id`), inlines them into the system prompt, and either:

1. answers the user directly (graph ends), or
2. emits an `UpdateMemory` tool call declaring which namespace to update.

The conditional router `route_message` reads the tool call's `update_type` field and dispatches to one of the three extractor nodes. Each writer persists to the store and returns a `ToolMessage` closing the tool call, then control returns to `task_mAIstro` so the assistant can summarize the change to the user.

## State and storage

Graph **state** is plain `MessagesState` — there is no fan-in or per-node custom state. Cross-conversation memory lives entirely in the LangGraph `BaseStore`, namespaced by `user_id`:

| Namespace                   | Schema            | Cardinality                       |
|-----------------------------|-------------------|-----------------------------------|
| `("profile", user_id)`      | `Profile`         | 1 doc per user                    |
| `("todo", user_id)`         | `ToDo`            | N docs per user (collection)      |
| `("instructions", user_id)` | `{memory: str}`   | 1 doc, key = `user_instructions`  |

The `Profile` and `ToDo` schemas are Pydantic models in [schemas.py](memory_agent/schemas.py); Trustcall handles in-place updates so existing fields are preserved across turns.

## Module map

| File | Responsibility |
|---|---|
| [graph.py](memory_agent/graph.py) | Graph topology; node registration; checkpointer/store strategy with `hasattr` guards |
| [nodes.py](memory_agent/nodes.py) | Node handlers (chat + 3 writers) + conditional router; all `BaseStore` reads/writes live here |
| [chains.py](memory_agent/chains.py) | LLM calls and Trustcall extractor wiring; all prompt-building lives here |
| [trustcall_utils.py](memory_agent/trustcall_utils.py) | Helpers for Trustcall payload reshaping and change-summary generation |
| [prompts.py](memory_agent/prompts.py) | Prompt templates (chat / profile / todo / instructions) |
| [schemas.py](memory_agent/schemas.py) | Pydantic models (`Profile`, `ToDo`) + `UpdateMemory` tool TypedDict |
| [llm.py](memory_agent/llm.py) | Task-specific `ChatAnthropic` factories |
| [configuration.py](memory_agent/configuration.py) | `Configuration` dataclass; reads `user_id` from `RunnableConfig` |
| [driver.py](memory_agent/driver.py) | `chat()` + `repl()` entry points + `argparse` CLI |

## How to Run

```bash
# setup in project-dir
cd {project-dir}/
cp .env.example .env       # then fill in your keys (ANTHROPIC_API_KEY)
pip install -e ".[cli]"    # installs the package + langgraph-cli

# Studio
langgraph dev              # opens Studio in your browser; set user_id under `configurable`

# CLI (REPL)
langgraph-memory-agent --user-id elrack
# or: python -m memory_agent --user-id elrack

# Programmatic
python -c "
from memory_agent import chat
print(chat('remind me to renew my passport next month',
           user_id='elrack', thread_id='conv-001'))
"
```

### CLI flags

| Flag | Default | Description |
|---|---|---|
| `--user-id` (required) | — | Namespaces long-term memory in the `BaseStore` |
| `--thread-id` | random UUID | Resume an existing checkpointed thread |
| `-v`, `--verbose` | off | `INFO`-level tracing to stderr |

### Programmatic — multi-turn conversation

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

### Production — durable storage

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

The same pattern works for `SqliteSaver` / `SqliteStore`.

### Inspecting what's in memory

```python
from langgraph.store.memory import InMemoryStore
from memory_agent import build_memory_graph, chat

store = InMemoryStore()
graph = build_memory_graph(store=store)
chat("I work at the Acme Software Factory",
     user_id="elrack", thread_id="t1", graph=graph)

print(store.search(("profile", "elrack")))
print(store.search(("todo", "elrack")))
print(store.search(("instructions", "elrack")))
```

## Extending

- **New memory namespace** → add a schema in [schemas.py](memory_agent/schemas.py), extend `UpdateMemory.update_type`, add an extractor in [chains.py](memory_agent/chains.py), add a writer node in [nodes.py](memory_agent/nodes.py) and register it in `_ROUTE`, then wire a constant + edges in [graph.py](memory_agent/graph.py).
- **Different model per task** → split the factories in [llm.py](memory_agent/llm.py) into finer task names.

## Gotchas

- `parallel_tool_calls=False` is intentional — the router dispatches one update node per turn. Enabling parallel calls would require handling multiple `tool_calls` entries in `route_message` and `_tool_response`.
- `extract_todos` rebuilds the extractor + Spy on each call because the Spy carries per-invocation state.
- The Trustcall message-prep helper drops `history[-1]` because that is the `AIMessage` carrying the dispatching `UpdateMemory` tool call — Trustcall reasons over *prior* turns, not its own dispatch message.

## Sample session

```
> I'm a senior full-stack engineer in Toronto
[profile updated silently]
> remind me to renew my passport next month
[assistant lists the new todo back to you]
> when adding tasks, always include an estimated time
[instructions updated silently]
> what's on my list?
[assistant reads back the current todos, now with time estimates]
```

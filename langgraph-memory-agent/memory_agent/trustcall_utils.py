"""Helpers for inspecting Trustcall tool calls.

Trustcall returns a flat result, but the in-flight tool calls (`PatchDoc`
for in-place edits vs. the schema's inserter tool for new docs) are only
visible via run-listener callbacks. We attach a `Spy` and then render its
captures with `summarize_tool_calls` for the user-visible ToolMessage.
"""
from __future__ import annotations


class Spy:
    """Run listener that records every chat-model tool_calls list.

    Attach via `extractor.with_listeners(on_end=spy)`. After invocation,
    `spy.called_tools` is a list of per-turn tool_calls lists.
    """

    def __init__(self) -> None:
        self.called_tools: list[list[dict]] = []

    def __call__(self, run) -> None:
        q = [run]
        while q:
            r = q.pop()
            if r.child_runs:
                q.extend(r.child_runs)
            if r.run_type == "chat_model":
                self.called_tools.append(
                    r.outputs["generations"][0][0]["message"]["kwargs"]["tool_calls"]
                )


def summarize_tool_calls(
    tool_calls: list[list[dict]],
    schema_name: str = "Memory",
) -> str:
    """Render Trustcall tool calls as a human-readable change summary.

    Recognized tool names:
      * PatchDoc       — in-place update of an existing doc
      * <schema_name>  — insertion of a new doc (e.g. "ToDo", "Profile")
    """
    parts: list[str] = []
    for call_group in tool_calls:
        for call in call_group:
            if call["name"] == "PatchDoc":
                parts.append(
                    f"Document {call['args']['json_doc_id']} updated:\n"
                    f"Plan: {call['args']['planned_edits']}\n"
                    f"Added content: {call['args']['patches'][0]['value']}"
                )
            elif call["name"] == schema_name:
                parts.append(
                    f"New {schema_name} created:\n"
                    f"Content: {call['args']}"
                )
    return "\n\n".join(parts)

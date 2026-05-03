"""Model factory for the memory agent.

Two task profiles, both deterministic today but kept distinct so the chat
and extractor paths can be tuned independently without touching call sites:

    chat      — task_mAIstro: bound to UpdateMemory, produces tool calls
    extractor — Trustcall extractors over chat history
"""
from functools import cache
from typing import Literal

from langchain_anthropic import ChatAnthropic

_MODEL = "claude-sonnet-4-6"


@cache
def llm_for(task: Literal["chat", "extractor"]) -> ChatAnthropic:
    cfg = {
        "chat":      dict(temperature=0, max_tokens=2048),
        "extractor": dict(temperature=0, max_tokens=4096),
    }[task]
    return ChatAnthropic(model=_MODEL, **cfg)

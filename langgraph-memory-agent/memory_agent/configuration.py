from dataclasses import dataclass, fields
from typing import Optional
from langchain_core.runnables import RunnableConfig

@dataclass(kw_only=True)
class Configuration:
    user_id: str = "default-user"

    @classmethod
    def from_runnable_config(cls, config: Optional[RunnableConfig] = None) -> "Configuration":
        cfg = (config or {}).get("configurable", {}) or {}
        values = {f.name: cfg.get(f.name) for f in fields(cls) if f.init}
        return cls(**{k: v for k, v in values.items() if v is not None})
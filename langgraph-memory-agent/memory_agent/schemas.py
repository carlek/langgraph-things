"""Pydantic schemas for the memory agent.

- Profile      : long-term user profile (one doc per user_id in the store)
- ToDo         : a single task entry (collection per user; supports inserts)
- UpdateMemory : tool schema used by the chat node to declare which
                 memory namespace (if any) should be updated this turn
"""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field
from typing_extensions import TypedDict


class Profile(BaseModel):
    """Long-term user profile."""

    name: str | None = Field(default=None, description="The user's name")
    location: str | None = Field(default=None, description="The user's location")
    job: str | None = Field(default=None, description="The user's job")
    connections: list[str] = Field(
        default_factory=list,
        description="Personal connections (family, friends, coworkers).",
    )
    interests: list[str] = Field(
        default_factory=list,
        description="Interests that the user has.",
    )


class ToDo(BaseModel):
    """A single task with candidate solutions."""

    task: str = Field(description="The task to be completed.")
    time_to_complete: int | None = Field(
        default=None,
        description="Estimated time to complete the task (minutes).",
    )
    deadline: datetime | None = Field(
        default=None,
        description="When the task needs to be completed by (if applicable).",
    )
    solutions: list[str] = Field(
        default_factory=list,
        min_length=1,
        description=(
            "Specific, actionable solutions — concrete ideas, service "
            "providers, or options relevant to completing the task."
        ),
    )
    status: Literal["not started", "in progress", "done", "archived"] = Field(
        default="not started",
        description="Current status of the task.",
    )


class UpdateMemory(TypedDict):
    """Routing tool: declares which memory namespace to update next."""

    update_type: Literal["user", "todo", "instructions"]

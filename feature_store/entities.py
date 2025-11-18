from __future__ import annotations

from feast import Entity

user = Entity(name="user", join_keys=["user_id"], description="End user identifier")
session = Entity(
    name="session",
    join_keys=["session_id"],
    description="Session identifier for short-term context",
)
item = Entity(name="item", join_keys=["item_id"], description="Catalog item")


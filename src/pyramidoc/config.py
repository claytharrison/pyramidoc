from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    base_url: str
    api_key: str
    embed_model: str
    chat_model: str
    vision_model: str = ""

    @classmethod
    def from_env(cls) -> Config:
        return cls(
            base_url=os.environ.get("PYRAMIDOC_BASE_URL", "").rstrip("/"),
            api_key=os.environ.get("PYRAMIDOC_API_KEY", ""),
            embed_model=os.environ.get("PYRAMIDOC_EMBED_MODEL", ""),
            chat_model=os.environ.get("PYRAMIDOC_CHAT_MODEL", ""),
            vision_model=os.environ.get("PYRAMIDOC_VISION_MODEL", ""),
        )

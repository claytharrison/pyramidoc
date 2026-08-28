from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


def config_env_path() -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME", "") or (Path.home() / ".config"))
    return (base / "pyramidoc" / "config.env").resolve()


def parse_env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        out[k.strip()] = v.strip()
    return out


@lru_cache(maxsize=1)
def _file_values() -> dict[str, str]:
    return parse_env_file(config_env_path())


def _resolve(key: str) -> str:
    env = os.environ.get(key)
    if env:
        return env
    return _file_values().get(key, "")


@dataclass(frozen=True)
class Config:
    base_url: str
    api_key: str
    embed_model: str
    chat_model: str
    vision_model: str = ""

    def complete(self) -> bool:
        return all((self.base_url, self.api_key, self.embed_model, self.chat_model))

    @classmethod
    def from_env(cls) -> Config:
        return cls(
            base_url=_resolve("PYRAMIDOC_BASE_URL").rstrip("/"),
            api_key=_resolve("PYRAMIDOC_API_KEY"),
            embed_model=_resolve("PYRAMIDOC_EMBED_MODEL"),
            chat_model=_resolve("PYRAMIDOC_CHAT_MODEL"),
            vision_model=_resolve("PYRAMIDOC_VISION_MODEL"),
        )

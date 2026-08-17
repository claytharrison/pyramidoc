from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Node:
    id: str
    level: int
    kind: str
    doc_id: str
    text: str
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None
    children: list[str] = field(default_factory=list)
    element_type: str | None = None
    bbox: tuple[float, float, float, float] | None = None
    image: str | None = None

    def to_dict(self) -> dict:
        d = {
            "id": self.id,
            "level": self.level,
            "kind": self.kind,
            "doc_id": self.doc_id,
            "text": self.text,
            "children": self.children,
        }
        for k in ("page_start", "page_end", "section", "element_type", "bbox", "image"):
            v = getattr(self, k)
            if v is not None:
                d[k] = v
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Node:
        return cls(
            id=d["id"], level=d["level"], kind=d["kind"], doc_id=d["doc_id"],
            text=d.get("text", ""), page_start=d.get("page_start"),
            page_end=d.get("page_end"), section=d.get("section"),
            children=d.get("children", []), element_type=d.get("element_type"),
            bbox=tuple(d["bbox"]) if d.get("bbox") else None, image=d.get("image"),
        )


def doc_id_for(title: str, source: str) -> str:
    import re
    base = title or Path(source).stem
    s = re.sub(r"[^a-z0-9]+", "-", base.lower()).strip("-")
    return s[:60] or "doc"


def write_manifest(store_dir: Path, manifest: dict) -> None:
    store_dir.mkdir(parents=True, exist_ok=True)
    (store_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))


def read_manifest(store_dir: Path) -> dict:
    f = store_dir / "manifest.json"
    return json.loads(f.read_text()) if f.exists() else {"version": 1, "docs": {}}


def _nodes_path(doc_dir: Path, level: int) -> Path:
    return doc_dir / "nodes" / f"L{level}.jsonl"


def write_nodes(doc_dir: Path, level: int, nodes: list[Node]) -> None:
    p = _nodes_path(doc_dir, level)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        for n in nodes:
            f.write(json.dumps(n.to_dict(), ensure_ascii=False) + "\n")


def write_embeddings(doc_dir: Path, ids: list[str], emb: np.ndarray) -> None:
    doc_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        doc_dir / "index.npz",
        ids=np.array(ids, dtype=object),
        emb=emb.astype(np.float32),
    )


def write_image(doc_dir: Path, rel_path: str, data: bytes) -> None:
    (doc_dir / rel_path).parent.mkdir(parents=True, exist_ok=True)
    (doc_dir / rel_path).write_bytes(data)


def read_doc_meta(doc_dir: Path) -> dict:
    return json.loads((doc_dir / "meta.json").read_text())


def load_nodes(doc_dir: Path) -> list[Node]:
    nodes: list[Node] = []
    nodes_dir = doc_dir / "nodes"
    if not nodes_dir.exists():
        return nodes
    for fp in sorted(nodes_dir.glob("L*.jsonl")):
        with fp.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    nodes.append(Node.from_dict(json.loads(line)))
    return nodes


def load_embeddings(doc_dir: Path) -> tuple[list[str], np.ndarray]:
    f = doc_dir / "index.npz"
    if not f.exists():
        return [], np.zeros((0, 1), dtype=np.float32)
    z = np.load(f, allow_pickle=True)
    ids = list(z["ids"])
    emb = z["emb"]
    return ids, emb

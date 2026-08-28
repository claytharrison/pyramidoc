from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymupdf

from .config import Config
from .llm import LLMClient
from .store import Node, load_embeddings, load_nodes, read_doc_meta, read_manifest


@dataclass
class Hit:
    node: Node
    score: float

    def to_dict(self, snippet: int = 280) -> dict:
        return {
            "id": self.node.id, "level": self.node.level, "kind": self.node.kind,
            "section": self.node.section, "page_start": self.node.page_start,
            "page_end": self.node.page_end, "score": round(float(self.score), 4),
            "text": (self.node.text or "")[:snippet],
        }


def _node_dict(n: Node, *, full: bool) -> dict:
    d: dict = {
        "id": n.id, "level": n.level, "kind": n.kind, "section": n.section,
        "page_start": n.page_start, "page_end": n.page_end,
        "text": n.text if full else (n.text or "")[:200],
    }
    for key in ("children", "element_type", "image"):
        v = getattr(n, key)
        if v:
            d[key] = v
    return d


def _section_of(meta: dict, page_idx: int) -> str | None:
    chosen = None
    for entry in meta.get("toc", []):
        if entry[2] - 1 <= page_idx:
            chosen = entry[1]
        else:
            break
    return chosen


_DESC_PROMPT = (
    "This is a figure cropped from a scientific report page. Describe it precisely for retrieval: "
    "chart type, axes/units, what is shown, key numbers or patterns, and any visible caption text. "
    "Be factual and concise."
)


class DocStore:
    def __init__(self, doc_dir: Path, doc_id: str):
        self.doc_dir = doc_dir
        self.doc_id = doc_id
        self.meta = read_doc_meta(doc_dir)
        self.nodes: list[Node] = load_nodes(doc_dir)
        self.by_id: dict[str, Node] = {n.id: n for n in self.nodes}
        self.by_level: dict[int, list[Node]] = {}
        for n in self.nodes:
            self.by_level.setdefault(n.level, []).append(n)
        self.levels_arr = np.array([n.level for n in self.nodes], dtype=np.int32)
        ids, emb = load_embeddings(doc_dir)
        self.ids = ids
        self.emb = emb
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        self.nemb = emb / np.maximum(norms, 1e-9)
        self._pdf: pymupdf.Document | None = None

    @property
    def source_pdf(self) -> Path:
        return Path(self.meta["source_pdf"])

    def _open_pdf(self) -> pymupdf.Document:
        if self._pdf is None:
            self._pdf = pymupdf.open(str(self.source_pdf))
        return self._pdf

    def _try_open_pdf(self) -> pymupdf.Document | None:
        if self._pdf is not None:
            return self._pdf
        try:
            self._pdf = pymupdf.open(str(self.source_pdf))
        except Exception:
            return None
        return self._pdf

    def search(self, qvec: np.ndarray, *, k: int = 10,
               min_level: int | None = None, max_level: int | None = None) -> list[Hit]:
        q = qvec / (np.linalg.norm(qvec) + 1e-9)
        scores = self.nemb @ q
        allowed = np.ones(len(self.nodes), dtype=bool)
        if min_level is not None:
            allowed &= self.levels_arr >= min_level
        if max_level is not None:
            allowed &= self.levels_arr <= max_level
        scores = np.where(allowed, scores, -np.inf)
        order = np.argsort(-scores)
        hits: list[Hit] = []
        for idx in order:
            if scores[idx] == -np.inf:
                break
            hits.append(Hit(self.nodes[idx], float(scores[idx])))
            if len(hits) >= k:
                break
        return hits

    def zoom(self, node_id: str) -> dict:
        n = self.by_id.get(node_id)
        if n is None:
            return {"error": f"unknown node_id {node_id}"}
        children = [self.by_id[c] for c in n.children if c in self.by_id]
        return {"node": _node_dict(n, full=True),
                "children": [_node_dict(c, full=False) for c in children]}

    def get_node(self, node_id: str) -> dict:
        n = self.by_id.get(node_id)
        if n is None:
            return {"error": f"unknown node_id {node_id}"}
        return _node_dict(n, full=True)

    def _page_elements(self, page_idx: int) -> list[dict]:
        out: list[dict] = []
        for e in self.by_level.get(0, []):
            if e.page_start == page_idx:
                out.append({
                    "id": e.id, "type": e.element_type, "section": e.section,
                    "bbox": list(e.bbox) if e.bbox else None,
                    "has_image": bool(e.image), "text": (e.text or "")[:300],
                })
        return out

    def get_page(self, page: int, *, with_image: bool = False, dpi: int = 130) -> dict:
        page_idx = page - 1
        total = self.meta.get("pages") or 0
        if page_idx < 0 or page_idx >= total:
            return {"error": f"page {page} out of range (1..{total})"}
        text, image = self._read_page(page_idx, with_image, dpi)
        out: dict = {"page": page, "section": _section_of(self.meta, page_idx),
                     "text": text, "elements": self._page_elements(page_idx)}
        if with_image:
            out["image_path"] = image or \
                f"source PDF not found at {self.source_pdf}; cannot render page image"
        return out

    def _read_page(self, page_idx: int, with_image: bool, dpi: int) -> tuple[str, str | None]:
        pdf = self._try_open_pdf()
        if pdf is None:
            return self._assemble_page_text(page_idx), None
        text = pdf[page_idx].get_text("text")
        image = str(self._render_page(page_idx, dpi)) if with_image else None
        return text, image

    def _assemble_page_text(self, page_idx: int) -> str:
        nodes = [n for n in self.by_level.get(0, []) if n.page_start == page_idx]
        return "\n".join((n.text or "") for n in nodes)

    def _render_page(self, page_idx: int, dpi: int) -> Path:
        doc = self._open_pdf()
        pg = doc[page_idx]
        zoom = dpi / 72.0
        pix = pg.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
        img_dir = self.doc_dir / "cache"
        img_dir.mkdir(parents=True, exist_ok=True)
        p = img_dir / f"page_{page_idx:04d}.png"
        p.write_bytes(pix.tobytes("png"))
        return p

    def element_image_path(self, node: Node) -> Path | None:
        if node.image:
            return self.doc_dir / node.image
        return None

    async def describe_element(self, node: Node, llm: LLMClient, *, prompt: str | None = None,
                              max_tokens: int = 400) -> str:
        p = self.element_image_path(node)
        if p is None or not p.exists():
            return f"[no image for element {node.id}]"
        b64 = base64.b64encode(p.read_bytes()).decode()
        return await llm.describe_image(b64, prompt or _DESC_PROMPT, max_tokens=max_tokens)


class Retriever:
    def __init__(self, store_dir: Path, config: Config):
        self.store_dir = store_dir
        self.config = config
        self.docs: dict[str, DocStore] = {}
        self.llm = LLMClient(config, max_concurrency=4)

    def load(self) -> None:
        manifest = read_manifest(self.store_dir)
        for doc_id in manifest.get("docs", {}):
            doc_dir = self.store_dir / "docs" / doc_id
            if (doc_dir / "meta.json").exists():
                self.docs[doc_id] = DocStore(doc_dir, doc_id)

    def list_docs(self) -> list[dict]:
        return [
            {
                "doc_id": d.doc_id, "title": d.meta.get("title"),
                "pages": d.meta.get("pages"), "nodes": len(d.nodes),
                "root_id": d.meta.get("root_id"),
                "levels": {lvl: len(ns) for lvl, ns in d.by_level.items()},
            }
            for d in self.docs.values()
        ]

    def resolve_doc(self, doc_id: str | None) -> DocStore | None:
        if doc_id and doc_id in self.docs:
            return self.docs[doc_id]
        if not doc_id and len(self.docs) == 1:
            return next(iter(self.docs.values()))
        return None

    async def embed_query(self, query: str) -> np.ndarray:
        emb = await self.llm.embed([query])
        return np.array(emb[0], dtype=np.float32)

    async def ask(self, question: str, doc_id: str | None = None, k: int = 12) -> dict:
        d = self.resolve_doc(doc_id)
        if d is None:
            if not self.docs:
                return {"error": "no documents indexed"}
            return {"error": f"specify doc_id; available: {list(self.docs)}"}
        qvec = await self.embed_query(question)
        hits = d.search(qvec, k=k)
        ctx_parts: list[str] = []
        sources: list[dict] = []
        for h in hits:
            n = h.node
            tag = f"[{n.id}|L{n.level}|{n.kind}"
            if n.section:
                tag += f"|{n.section}"
            if n.page_start is not None:
                tag += f"|p{n.page_start + 1}"
                if n.page_end != n.page_start:
                    tag += f"-{n.page_end + 1}"
            tag += "]"
            ctx_parts.append(f"{tag}\n{n.text}")
            sources.append({"id": n.id, "level": n.level, "kind": n.kind,
                            "section": n.section, "page_start": n.page_start,
                            "page_end": n.page_end, "score": round(h.score, 4)})
        context = "\n\n---\n\n".join(ctx_parts)
        system = (
            "You answer questions about a scientific report using ONLY the provided context, which is a "
            "set of summaries/elements retrieved from a multiscale index. Each chunk is tagged with "
            "[node_id|level|kind|section|page]. Cite the node id and page in your answer. If the context "
            "is insufficient, say so and suggest which node id to zoom or which page to fetch. Be precise "
            "with numbers, instrument names, and methods."
        )
        user = f"Question: {question}\n\nContext:\n{context[:12000]}"
        answer = await self.llm.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=1200, temperature=0.2,
        )
        return {"question": question, "doc_id": d.doc_id, "answer": answer.strip(), "sources": sources}

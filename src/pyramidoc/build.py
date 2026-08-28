from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from .config import Config
from .llm import LLMClient
from .pdf_parse import DocMeta, Page, Element, parse_pdf
from .store import (Node, doc_id_for, read_manifest, write_image, write_manifest,
                    write_nodes, write_embeddings)


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _page_summary_prompt(page: Page, prev_summary: str | None) -> tuple[str, str]:
    system = (
        "You are indexing a scientific report into a multiscale retrieval store. "
        "Summarize this single page for later semantic retrieval. Be factual, dense, and specific: "
        "keep numbers, instrument/sensor names, algorithm names, equations, parameter names, dates, and results. "
        "Capture the page's main point. Max 130 words. No preamble, no headings, just the summary."
    )
    section = page.section_path[-1] if page.section_path else page.section
    ctx = f"Section: {section or '(none)'}\nPage number: {page.number + 1}"
    if prev_summary:
        ctx += f"\nPrevious page summary: {prev_summary}"
    nfig = sum(1 for e in page.elements if e.kind == "figure")
    if nfig:
        ctx += f"\nThis page contains {nfig} figure(s)."
    user = f"{ctx}\n\nPage text:\n{page.text[:6000]}"
    return system, user


async def _summarize_page(llm: LLMClient, page: Page, prev_summary: str | None) -> str:
    system, user = _page_summary_prompt(page, prev_summary)
    out = await llm.chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=400, temperature=0.2,
    )
    return out.strip()


def _caption_for(fig: Element, idx: int, caps: list[Element]) -> str:
    if idx < len(caps):
        return caps[idx].text
    if caps:
        return caps[-1].text
    return f"[figure on page {fig.page + 1}]"


def _associate_captions(elements: list[Element]) -> None:
    figs = [e for e in elements if e.kind == "figure"]
    caps = [e for e in elements if e.kind == "caption"]
    for i, fig in enumerate(figs):
        fig.text = _caption_for(fig, i, caps)
    for cap in caps[:len(figs)]:
        cap.text = ""


def build_level0(doc_meta: DocMeta, doc_id: str) -> list[Node]:
    nodes: list[Node] = []
    for page in doc_meta.pages:
        _associate_captions(page.elements)
        for el in page.elements:
            if el.kind == "caption" and not el.text:
                continue
            text = el.text if el.text else f"[{el.kind} on page {el.page + 1}]"
            nodes.append(Node(
                id=f"L0:{len(nodes):05d}", level=0, kind="element", doc_id=doc_id,
                text=text, page_start=page.number, page_end=page.number,
                section=page.section, children=[],
                element_type=el.kind, bbox=el.bbox, image=el.image_path,
            ))
    return nodes


async def build_page_summaries(doc_meta: DocMeta, doc_id: str, llm: LLMClient,
                               concurrency: int) -> list[Node]:
    sem = asyncio.Semaphore(concurrency)
    done = 0
    total = doc_meta.page_count
    lock = asyncio.Lock()

    async def one(i: int) -> tuple[int, str]:
        nonlocal done
        async with sem:
            s = await _summarize_page(llm, doc_meta.pages[i], None)
        async with lock:
            done += 1
            if done % 10 == 0 or done == total:
                _log(f"  page summaries {done}/{total}")
        return i, s

    results = await asyncio.gather(*[one(i) for i in range(total)])
    summaries = dict(results)
    nodes: list[Node] = []
    for i, page in enumerate(doc_meta.pages):
        nodes.append(Node(
            id=f"L1:{i:05d}", level=1, kind="page", doc_id=doc_id,
            text=summaries[i], page_start=i, page_end=i,
            section=page.section, children=[],
        ))
    return nodes


def _group_children(nodes: list[Node]) -> list[list[Node]]:
    groups: list[list[Node]] = []
    i = 0
    n = len(nodes)
    while i < n:
        leftover = (i == n - 1)
        if leftover and groups:
            groups[-1].append(nodes[i])
        else:
            grp = [nodes[i]]
            if i + 1 < n:
                grp.append(nodes[i + 1])
            groups.append(grp)
        i += 2
    return groups


_MERGE_SYSTEM = (
    "You are merging adjacent summaries of a scientific report into one coarser summary "
    "for a multiscale retrieval index. Preserve the key facts, numbers, methods, and results "
    "from all inputs. Same length as a single input (max 150 words). No preamble."
)


def _group_text(group: list[Node]) -> str:
    labels = "ABCDEFGH"
    return "\n".join(f"[{labels[i]}]: {c.text}" for i, c in enumerate(group))


def _page_span(group: list[Node]) -> tuple[int, int]:
    starts = [c.page_start for c in group if c.page_start is not None]
    ends = [c.page_end for c in group if c.page_end is not None]
    return (min(starts) if starts else 0, max(ends) if ends else 0)


async def _merge_group(llm: LLMClient, group: list[Node], level: int, idx: int,
                       doc_id: str) -> Node:
    user = f"Merge these {len(group)} summaries into one:\n{_group_text(group)}"
    text = (await llm.chat(
        [{"role": "system", "content": _MERGE_SYSTEM}, {"role": "user", "content": user}],
        max_tokens=500, temperature=0.2,
    )).strip()
    pstart, pend = _page_span(group)
    sections = [c.section for c in group if c.section]
    return Node(
        id=f"L{level}:{idx:05d}", level=level, kind="merge", doc_id=doc_id,
        text=text, page_start=pstart, page_end=pend,
        section=sections[0] if sections else None, children=[c.id for c in group],
    )


async def build_merge_tree(leaf_nodes: list[Node], doc_id: str, llm: LLMClient,
                           start_level: int, concurrency: int) -> tuple[list[Node], Node]:
    sem = asyncio.Semaphore(concurrency)

    async def one(g: list[Node], level: int, idx: int) -> Node:
        async with sem:
            return await _merge_group(llm, g, level, idx, doc_id)

    all_nodes: list[Node] = []
    cur = leaf_nodes
    level = start_level
    while len(cur) > 1:
        groups = _group_children(cur)
        parents = await asyncio.gather(*[one(g, level, i) for i, g in enumerate(groups)])
        all_nodes.extend(parents)
        cur = list(parents)
        _log(f"  level {level}: {len(parents)} nodes from {len(groups)} groups")
        level += 1
    root = cur[0] if cur else leaf_nodes[0]
    root.kind = "root"
    return all_nodes, root


async def _embed_all(llm: LLMClient, texts: list[str], batch: int = 48) -> list[list[float]]:
    out: list[list[float]] = []
    n = len(texts)
    for i in range(0, n, batch):
        out.extend(await llm.embed(texts[i:i + batch]))
        _log(f"  embedded {min(i + batch, n)}/{n}")
    return out


def _build_layout(levels: dict[int, int]) -> list[dict]:
    layout = []
    for level in sorted(levels):
        if level == 0:
            transform = {"scale": "element"}
        elif level == 1:
            transform = {"scale": "page", "derived_from": "L0"}
        else:
            transform = {"scale": 2, "derived_from": f"L{level - 1}"}
        layout.append({"level": level, "asset": f"nodes/L{level}.jsonl",
                       "count": levels[level], "transform": transform})
    return layout


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_store(doc_dir: Path, doc_id: str, doc_meta: DocMeta, all_nodes: list[Node],
                 root: Node, emb: np.ndarray, ids: list[str], config: Config,
                 t0: float, source_sha256: str, source_size: int) -> None:
    by_level: dict[int, list[Node]] = {}
    for n in all_nodes:
        by_level.setdefault(n.level, []).append(n)
    for level, nodes in by_level.items():
        write_nodes(doc_dir, level, nodes)
    write_embeddings(doc_dir, ids, emb)
    for page in doc_meta.pages:
        for el in page.elements:
            if el._pix_bytes is not None and el.image_path:
                write_image(doc_dir, el.image_path, el._pix_bytes)
    levels_count = {lvl: len(ns) for lvl, ns in by_level.items()}
    meta = {
        "title": doc_meta.title, "author": doc_meta.author, "creator": doc_meta.creator,
        "source_pdf": doc_meta.source_path, "pages": doc_meta.page_count,
        "toc": doc_meta.toc, "doc_id": doc_id, "root_id": root.id,
        "embedding_model": config.embed_model,
        "summary_model": config.chat_model, "levels": _build_layout(levels_count),
        "node_count": len(all_nodes), "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "build_seconds": round(time.time() - t0, 1),
        "source": {"path": doc_meta.source_path, "sha256": source_sha256, "size": source_size},
    }
    (doc_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))


async def build(pdf_path: Path, store_dir: Path, config: Config, *,
                concurrency: int = 16, rebuild: bool = False) -> str:
    t0 = time.time()
    _log(f"parsing {pdf_path.name} ...")
    doc_meta = parse_pdf(pdf_path)
    doc_id = doc_id_for(doc_meta.title, doc_meta.source_path)
    doc_dir = store_dir / "docs" / doc_id

    manifest = read_manifest(store_dir)
    if doc_id in manifest["docs"] and not rebuild:
        _log(f"doc '{doc_id}' already indexed (use --rebuild to redo)")
        return doc_id

    _log(f"building level 0 ({sum(len(p.elements) for p in doc_meta.pages)} elements) ...")
    l0 = build_level0(doc_meta, doc_id)
    _log(f"  {len(l0)} element nodes")

    llm = LLMClient(config, max_concurrency=concurrency)
    try:
        _log(f"building level 1 ({doc_meta.page_count} page summaries, c={concurrency}) ...")
        l1 = await build_page_summaries(doc_meta, doc_id, llm, concurrency)
        _log("building merge tree (levels 2..N) ...")
        merges, root = await build_merge_tree(l1, doc_id, llm, start_level=2, concurrency=concurrency)
        _log(f"  root at level {root.level}; {len(merges)} merge nodes")

        all_nodes = l0 + l1 + merges
        _log(f"embedding {len(all_nodes)} nodes ...")
        embs = await _embed_all(llm, [n.text for n in all_nodes])
        emb = np.array(embs, dtype=np.float32)
        ids = [n.id for n in all_nodes]

        _log("writing store ...")
        source_sha256 = _sha256(pdf_path)
        source_size = pdf_path.stat().st_size
        _write_store(doc_dir, doc_id, doc_meta, all_nodes, root, emb, ids, config, t0,
                     source_sha256, source_size)

        levels_count: dict[int, int] = {}
        for n in all_nodes:
            levels_count[n.level] = levels_count.get(n.level, 0) + 1
        manifest.setdefault("docs", {})[doc_id] = {
            "title": doc_meta.title, "source_pdf": doc_meta.source_path,
            "pages": doc_meta.page_count, "doc_id": doc_id, "root_id": root.id,
            "source": {"path": doc_meta.source_path, "sha256": source_sha256, "size": source_size},
            "node_count": len(all_nodes), "levels": _build_layout(levels_count),
        }
        write_manifest(store_dir, manifest)
        _log(f"done in {time.time() - t0:.1f}s — doc_id={doc_id}, {len(all_nodes)} nodes, root=L{root.level}")
    finally:
        await llm.aclose()
    return doc_id

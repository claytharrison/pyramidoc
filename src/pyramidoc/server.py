from __future__ import annotations

import os
from pathlib import Path

from mcp.server import MCPServer

from .config import Config
from .retriever import Retriever

STORE_DIR = Path(os.environ.get("PYRAMIDOC_STORE", Path.cwd() / "store"))
_config = Config.from_env()
_retriever = Retriever(STORE_DIR, _config)
_retriever.load()

mcp = MCPServer(
    "pyramidoc",
    title="pyramidoc",
    description="Multiscale retrieval over large scientific reports (SlideAgent + OptMem + Zarr-multiscales).",
    instructions=(
        "pyramidoc indexes a scientific report into a multiscale pyramid: level 0 = elements "
        "(text blocks, figures, tables), level 1 = per-page summaries, levels 2..N = pairwise-merged "
        "summaries up to a single global root. Every node has an embedding. "
        "Typical flow: list_documents -> overview (read the global summary + section map) -> search "
        "(semantic hits across all scales) -> zoom into a summary node to see its children, or "
        "get_page/get_element for ground truth. Use ask for end-to-end retrieval+synthesis."
    ),
)


def _doc(doc_id: str = ""):
    d = _retriever.resolve_doc(doc_id or None)
    if d is None:
        if not _retriever.docs:
            return None, {"error": "no documents indexed"}
        return None, {"error": f"specify doc_id; available: {list(_retriever.docs)}"}
    return d, None


@mcp.tool(description="List all indexed reports with node counts and pyramid levels.")
async def list_documents() -> dict:
    return {"documents": _retriever.list_docs(), "store_dir": str(STORE_DIR)}


@mcp.tool(description=(
    "Read the global summary (pyramid root) + the table of contents + per-level counts. "
    "This is the reading-budget entry point: start here, then search or zoom."))
async def overview(doc_id: str = "") -> dict:
    d, err = _doc(doc_id)
    if err:
        return err
    root = d.by_id.get(d.meta.get("root_id", ""))
    toc = [{"level": e[0], "title": e[1], "page": e[2]} for e in d.meta.get("toc", [])]
    return {
        "doc_id": d.doc_id, "title": d.meta.get("title"),
        "pages": d.meta.get("pages"), "nodes": len(d.nodes),
        "root_summary": root.text if root else None,
        "root_id": d.meta.get("root_id"), "toc": toc,
        "levels": {lvl: len(ns) for lvl, ns in d.by_level.items()},
    }


@mcp.tool(description=(
    "Semantic search across the whole pyramid. Returns ranked hits with id, level, kind, section, "
    "page range, score, and a text snippet. Lower levels = finer detail (0=element, 1=page); higher "
    "levels = coarser summaries. Use returned ids with zoom/get_node/get_page/get_element. "
    "min_level/max_level filter the pyramid (-1 = unset)."))
async def search(query: str, doc_id: str = "", k: int = 10,
                 min_level: int = -1, max_level: int = -1) -> dict:
    d, err = _doc(doc_id)
    if err:
        return err
    qvec = await _retriever.embed_query(query)
    hits = d.search(qvec, k=k,
                    min_level=min_level if min_level >= 0 else None,
                    max_level=max_level if max_level >= 0 else None)
    return {"query": query, "doc_id": d.doc_id, "hits": [h.to_dict() for h in hits]}


@mcp.tool(description=(
    "Open a summary node into its children (coarse -> fine). Returns the node (full text) and its "
    "children (snippets). On a level-0 element there are no children — use get_element."))
async def zoom(node_id: str, doc_id: str = "") -> dict:
    d, err = _doc(doc_id)
    if err:
        return err
    return d.zoom(node_id)


@mcp.tool(description="Return the full text of any node by id (any level).")
async def get_node(node_id: str, doc_id: str = "") -> dict:
    d, err = _doc(doc_id)
    if err:
        return err
    return d.get_node(node_id)


@mcp.tool(description=(
    "Return the full extracted text of a page (1-indexed) plus its elements list. "
    "Set with_image=True to also render the page to a PNG (path in image_path)."))
async def get_page(page: int, doc_id: str = "", with_image: bool = False) -> dict:
    d, err = _doc(doc_id)
    if err:
        return err
    return d.get_page(page, with_image=with_image)


@mcp.tool(description=(
    "Return a level-0 element (text/figure/table) by id, with bbox and image path. "
    "Set describe=True to get a vision-model description of a figure (uses the LLM)."))
async def get_element(element_id: str, doc_id: str = "", describe: bool = False) -> dict:
    d, err = _doc(doc_id)
    if err:
        return err
    node = d.by_id.get(element_id)
    if node is None:
        return {"error": f"unknown element_id {element_id}"}
    out = d.get_node(element_id)
    if describe and node.element_type == "figure":
        out["vision_description"] = await d.describe_element(node, _retriever.llm)
    return out


@mcp.tool(description=(
    "End-to-end: retrieve the most relevant nodes across all pyramid levels, then synthesize an "
    "answer with an LLM grounded in them. Returns the answer plus source node ids and page ranges "
    "so you can zoom/get_page to verify."))
async def ask(question: str, doc_id: str = "", k: int = 12) -> dict:
    d, err = _doc(doc_id)
    if err:
        return err
    qvec = await _retriever.embed_query(question)
    hits = d.search(qvec, k=k)
    ctx_parts: list[str] = []
    sources: list[dict] = []
    for h in hits:
        tag = f"[{h.node.id}|L{h.node.level}|{h.node.kind}"
        if h.node.section:
            tag += f"|{h.node.section}"
        if h.node.page_start is not None:
            tag += f"|p{h.node.page_start + 1}"
            if h.node.page_end != h.node.page_start:
                tag += f"-{h.node.page_end + 1}"
        tag += "]"
        ctx_parts.append(f"{tag}\n{h.node.text}")
        sources.append({"id": h.node.id, "level": h.node.level, "kind": h.node.kind,
                        "section": h.node.section, "page_start": h.node.page_start,
                        "page_end": h.node.page_end, "score": round(h.score, 4)})
    context = "\n\n---\n\n".join(ctx_parts)
    system = (
        "You answer questions about a scientific report using ONLY the provided context, which is a "
        "set of summaries/elements retrieved from a multiscale index. Each chunk is tagged with "
        "[node_id|level|kind|section|page]. Cite the node id and page in your answer. If the context "
        "is insufficient, say so and suggest which node id to zoom or which page to fetch. Be precise "
        "with numbers, instrument names, and methods."
    )
    user = f"Question: {question}\n\nContext:\n{context[:12000]}"
    answer = await _retriever.llm.chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=1200, temperature=0.2,
    )
    return {"question": question, "doc_id": d.doc_id, "answer": answer.strip(), "sources": sources}


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()

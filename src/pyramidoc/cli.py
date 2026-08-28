from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from .config import Config

if TYPE_CHECKING:
    from .retriever import DocStore, Retriever


def _retriever(store: str) -> "Retriever":
    from .retriever import Retriever
    r = Retriever(Path(store), Config.from_env())
    r.load()
    return r


def _resolve(r: "Retriever", doc: str) -> "DocStore":
    d = r.resolve_doc(doc or None)
    if d is not None:
        return d
    if not r.docs:
        print("error: no documents indexed", file=sys.stderr)
    else:
        print(f"error: specify -d with one of: {', '.join(r.docs)}", file=sys.stderr)
    sys.exit(1)


def _levels(d: "DocStore") -> dict:
    return {lvl: len(ns) for lvl, ns in d.by_level.items()}


def _span(n: object) -> str:
    ps = n.page_start if hasattr(n, "page_start") else n.get("page_start")
    pe = n.page_end if hasattr(n, "page_end") else n.get("page_end")
    if ps is None:
        return ""
    if pe is not None and pe != ps:
        return f"p{ps + 1}-{pe + 1}"
    return f"p{ps + 1}"


def _require_config() -> "Config | None":
    cfg = Config.from_env()
    if not cfg.complete():
        print("error: set PYRAMIDOC_BASE_URL, PYRAMIDOC_API_KEY, PYRAMIDOC_EMBED_MODEL "
              "and PYRAMIDOC_CHAT_MODEL (env or `pyramidoc setup`)", file=sys.stderr)
        return None
    return cfg


def _cmd_build(args: argparse.Namespace) -> int:
    cfg = _require_config()
    if cfg is None:
        return 2
    from .build import build
    doc_id = asyncio.run(build(Path(args.pdf), Path(args.store), cfg,
                               concurrency=args.concurrency, rebuild=args.rebuild))
    print(doc_id)
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    os.environ["PYRAMIDOC_STORE"] = args.store
    from .server import main
    main()
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    import json
    from .store import read_manifest
    print(json.dumps(read_manifest(Path(args.store)), indent=2, ensure_ascii=False))
    return 0


def _cmd_docs(args: argparse.Namespace) -> int:
    r = _retriever(args.store)
    if not r.docs:
        print("no documents indexed")
        return 0
    for d in r.docs.values():
        print(f"{d.doc_id} — {d.meta.get('title')}")
        print(f"  pages={d.meta.get('pages')} nodes={len(d.nodes)} root={d.meta.get('root_id')}")
        print(f"  levels={_levels(d)}")
    return 0


def _cmd_overview(args: argparse.Namespace) -> int:
    r = _retriever(args.store)
    d = _resolve(r, args.doc)
    print(f"{d.doc_id} — {d.meta.get('title')}  (nodes={len(d.nodes)}, pages={d.meta.get('pages')})")
    root = d.by_id.get(d.meta.get("root_id", ""))
    if root:
        print("\nROOT SUMMARY:\n")
        print(root.text)
    print("\nTABLE OF CONTENTS:")
    for e in d.meta.get("toc", []):
        print(f"  L{e[0]} p{e[2]}  {e[1]}")
    print("\nLEVELS:", _levels(d))
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    r = _retriever(args.store)
    d = _resolve(r, args.doc)
    qvec = asyncio.run(r.embed_query(args.query))
    hits = d.search(qvec, k=args.k,
                    min_level=args.min_level if args.min_level >= 0 else None,
                    max_level=args.max_level if args.max_level >= 0 else None)
    print(f'{len(hits)} hits for "{args.query}" ({d.doc_id}):')
    for h in hits:
        print(f"  {h.score:.3f} {h.node.id} L{h.node.level} {h.node.kind} "
              f"{_span(h.node)} | {(h.node.text or '')[:110]}")
    return 0


def _cmd_zoom(args: argparse.Namespace) -> int:
    r = _retriever(args.store)
    d = _resolve(r, args.doc)
    z = d.zoom(args.node)
    if "error" in z:
        print(z["error"], file=sys.stderr)
        return 1
    n = z["node"]
    print(f"{n['id']} L{n['level']} {n['kind']} {n.get('page_start', '')}: {n['text']}\n")
    print("children:")
    for c in z["children"]:
        print(f"  {c['id']} L{c['level']} p{c.get('page_start', '')} | {c['text'][:110]}")
    return 0


def _cmd_node(args: argparse.Namespace) -> int:
    r = _retriever(args.store)
    d = _resolve(r, args.doc)
    n = d.get_node(args.node)
    if "error" in n:
        print(n["error"], file=sys.stderr)
        return 1
    print(f"{n['id']} L{n['level']} {n['kind']} {n.get('page_start', '')}: {n['text']}")
    return 0


def _cmd_page(args: argparse.Namespace) -> int:
    r = _retriever(args.store)
    d = _resolve(r, args.doc)
    p = d.get_page(args.page, with_image=args.image)
    if "error" in p:
        print(p["error"], file=sys.stderr)
        return 1
    print(f"page {p['page']} — {p['section']}")
    print(p["text"])
    if p.get("image_path"):
        print("\nimage:", p["image_path"])
    print("\nelements:")
    for e in p["elements"]:
        print(f"  {e['id']} {e['type']} img={int(e['has_image'])} | {(e['text'] or '')[:80]}")
    return 0


def _cmd_element(args: argparse.Namespace) -> int:
    r = _retriever(args.store)
    d = _resolve(r, args.doc)
    node = d.by_id.get(args.element)
    if node is None:
        print(f"unknown element {args.element}", file=sys.stderr)
        return 1
    print(f"{node.id} L0 element {node.element_type} image={node.image or ''}")
    print(node.text or "")
    if args.describe and node.element_type == "figure":
        print("\nvision:\n", asyncio.run(d.describe_element(node, r.llm)))
    return 0


_SETUP_KEYS = ("PYRAMIDOC_BASE_URL", "PYRAMIDOC_API_KEY", "PYRAMIDOC_EMBED_MODEL",
               "PYRAMIDOC_CHAT_MODEL", "PYRAMIDOC_VISION_MODEL")


def _prompt_values() -> dict[str, str]:
    from .config import config_env_path, parse_env_file
    values = parse_env_file(config_env_path())
    for k in _SETUP_KEYS:
        default = os.environ.get(k) or values.get(k) or ""
        entry = input(f"{k} [{default}]: " if default else f"{k}: ").strip()
        values[k] = entry or default
    return values


def _cmd_setup(args: argparse.Namespace) -> int:
    from .config import config_env_path
    values = _prompt_values()
    path = config_env_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(f"{k}={values.get(k, '')}" for k in _SETUP_KEYS) + "\n")
    empty = [k for k in _SETUP_KEYS if not values.get(k)]
    print(f"wrote {path}")
    if empty:
        print(f"still missing: {', '.join(empty)} — search/ask/build need all of them except VISION_MODEL.")
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    if _require_config() is None:
        return 2
    r = _retriever(args.store)
    res = asyncio.run(r.ask(args.question, args.doc or None, args.k))
    if "error" in res:
        print(res["error"], file=sys.stderr)
        return 1
    print(f"Q: {res['question']}\n")
    print(res["answer"])
    print("\nsources:")
    for s in res["sources"]:
        pg = _span(s)
        print(f"  {s['id']} L{s['level']} {s['kind']} {pg} ({s.get('section', '')}) score={s['score']}")
    return 0


def main() -> None:
    p = argparse.ArgumentParser(prog="pyramidoc", description="Multiscale report retrieval store.")
    sub = p.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-s", "--store", default=str(Path.cwd() / "store"), help="Store directory.")
    common.add_argument("-d", "--doc", default="", help="doc_id (default: the only indexed doc).")

    pb = sub.add_parser("build", help="Index a PDF into the multiscale store.")
    pb.add_argument("pdf", help="Path to the PDF to index.")
    pb.add_argument("-s", "--store", default=str(Path.cwd() / "store"), help="Store directory.")
    pb.add_argument("-c", "--concurrency", type=int, default=16)
    pb.add_argument("--rebuild", action="store_true", help="Reindex even if already present.")
    pb.set_defaults(func=_cmd_build)

    ps = sub.add_parser("serve", help="Run the MCP retrieval server over stdio.")
    ps.add_argument("-s", "--store", default=str(Path.cwd() / "store"), help="Store directory.")
    ps.set_defaults(func=_cmd_serve)

    sub.add_parser("status", parents=[common], help="Print the store manifest.").set_defaults(func=_cmd_status)
    sub.add_parser("setup", help="Interactively write the machine config file (~/.config/pyramidoc/config.env).").set_defaults(func=_cmd_setup)
    sub.add_parser("docs", parents=[common], help="List indexed documents.").set_defaults(func=_cmd_docs)
    sub.add_parser("overview", parents=[common], help="Print the root summary + table of contents.").set_defaults(func=_cmd_overview)

    psr = sub.add_parser("search", parents=[common], help="Semantic search across the pyramid.")
    psr.add_argument("query")
    psr.add_argument("-k", type=int, default=10)
    psr.add_argument("--min-level", type=int, default=-1)
    psr.add_argument("--max-level", type=int, default=-1)
    psr.set_defaults(func=_cmd_search)

    pz = sub.add_parser("zoom", parents=[common], help="Open a node into its children.")
    pz.add_argument("node")
    pz.set_defaults(func=_cmd_zoom)

    pn = sub.add_parser("node", parents=[common], help="Print the full text of a node.")
    pn.add_argument("node")
    pn.set_defaults(func=_cmd_node)

    pp = sub.add_parser("page", parents=[common], help="Print a page (1-indexed) and its elements.")
    pp.add_argument("page", type=int)
    pp.add_argument("--image", action="store_true", help="Also render the page to PNG.")
    pp.set_defaults(func=_cmd_page)

    pe = sub.add_parser("element", parents=[common], help="Print a level-0 element (figure/text/table).")
    pe.add_argument("element")
    pe.add_argument("--describe", action="store_true", help="Add a vision description (figures).")
    pe.set_defaults(func=_cmd_element)

    pa = sub.add_parser("ask", parents=[common], help="End-to-end retrieval + LLM synthesis.")
    pa.add_argument("question")
    pa.add_argument("-k", type=int, default=12)
    pa.set_defaults(func=_cmd_ask)

    args = p.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from .config import Config


def _cmd_build(args: argparse.Namespace) -> int:
    from .build import build
    store_dir = Path(args.store)
    config = Config.from_env()
    if not config.api_key or not config.base_url or not config.embed_model or not config.chat_model:
        print("error: set PYRAMIDOC_BASE_URL, PYRAMIDOC_API_KEY, PYRAMIDOC_EMBED_MODEL and PYRAMIDOC_CHAT_MODEL (see README)", file=sys.stderr)
        return 2
    doc_id = asyncio.run(build(Path(args.pdf), store_dir, config,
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
    manifest = read_manifest(Path(args.store))
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


def main() -> None:
    p = argparse.ArgumentParser(prog="pyramidoc", description="Multiscale report retrieval store.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build", help="Index a PDF into the multiscale store.")
    pb.add_argument("pdf", help="Path to the PDF to index.")
    pb.add_argument("-s", "--store", default=str(Path.cwd() / "store"), help="Store directory.")
    pb.add_argument("-c", "--concurrency", type=int, default=16)
    pb.add_argument("--rebuild", action="store_true", help="Reindex even if already present.")
    pb.set_defaults(func=_cmd_build)

    ps = sub.add_parser("serve", help="Run the MCP retrieval server over stdio.")
    ps.add_argument("-s", "--store", default=str(Path.cwd() / "store"), help="Store directory.")
    ps.set_defaults(func=_cmd_serve)

    pst = sub.add_parser("status", help="Print the store manifest.")
    pst.add_argument("-s", "--store", default=str(Path.cwd() / "store"), help="Store directory.")
    pst.set_defaults(func=_cmd_status)

    args = p.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()

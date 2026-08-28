from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pymupdf


@dataclass
class Element:
    page: int
    kind: str
    bbox: tuple[float, float, float, float]
    text: str
    image_path: str | None = None
    section: str | None = None
    _pix_bytes: bytes | None = None


@dataclass
class Page:
    number: int
    width: float
    height: float
    text: str
    section: str | None
    section_path: list[str]
    elements: list[Element] = field(default_factory=list)


@dataclass
class DocMeta:
    title: str
    author: str
    creator: str
    page_count: int
    toc: list[list] = field(default_factory=list)
    pages: list[Page] = field(default_factory=list)
    source_path: str = ""


_CAPTION_PREFIXES = ("figure", "fig.", "fig ", "table", "tab.", "tab ", "listing")


def section_for_page(toc: list[list], page_no: int) -> tuple[str | None, list[str]]:
    path: list[str] = []
    chosen_path: list[str] = []
    chosen_title: str | None = None
    for entry in toc:
        level, title, p = entry[0], entry[1], entry[2]
        if p > page_no:
            break
        while len(path) >= level:
            path.pop()
        path.append(title)
        chosen_path = list(path)
        chosen_title = title
    return chosen_title, chosen_path


def _is_caption(text: str) -> bool:
    t = text.strip().lower()
    return any(t.startswith(p) for p in _CAPTION_PREFIXES)


def _block_text(block: dict) -> str:
    parts: list[str] = []
    for line in block.get("lines", []):
        line_text = "".join(span.get("text", "") for span in line.get("spans", []))
        if line_text:
            parts.append(line_text)
    return "\n".join(parts).strip()


def _bbox_area(bbox: tuple[float, float, float, float]) -> float:
    x0, y0, x1, y1 = bbox
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _classify_blocks(d: dict) -> tuple[list, list]:
    image_blocks: list[tuple[tuple, dict]] = []
    text_blocks: list[tuple[tuple, str]] = []
    for block in d.get("blocks", []):
        bbox = tuple(block.get("bbox", (0, 0, 0, 0)))
        if block.get("type") == 1:
            image_blocks.append((bbox, block))
            continue
        t = _block_text(block)
        if t:
            text_blocks.append((bbox, t))
    return image_blocks, text_blocks


def _extract_figures(page: pymupdf.Page, page_index: int, image_blocks: list,
                    page_area: float, matrix: pymupdf.Matrix,
                    min_area_frac: float) -> list[Element]:
    elements: list[Element] = []
    for bbox, _block in image_blocks:
        area = _bbox_area(bbox)
        if page_area > 0 and area / page_area < min_area_frac:
            continue
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        el = Element(page=page_index, kind="figure", bbox=bbox, text="")
        try:
            clip = pymupdf.Rect(bbox)
            pix = page.get_pixmap(matrix=matrix, clip=clip)
            el.image_path = f"images/page_{page_index:04d}_fig_{int(bbox[0])}_{int(bbox[1])}.png"
            el._pix_bytes = pix.tobytes("png")
        except Exception:
            el.text = "[figure: render failed]"
        elements.append(el)
    return elements


def _extract_text(page_index: int, text_blocks: list) -> list[Element]:
    elements: list[Element] = []
    captions = [t for _, t in text_blocks if _is_caption(t)]
    for bbox, t in text_blocks:
        if _is_caption(t) and t in captions:
            continue
        elements.append(Element(page=page_index, kind="text", bbox=bbox, text=t))
    if captions:
        elements.append(Element(page=page_index, kind="caption", bbox=(0, 0, 0, 0),
                                text=" | ".join(captions)))
    return elements


def parse_pdf(
    path: Path,
    *,
    image_min_area_frac: float = 0.01,
    render_dpi: int = 150,
) -> DocMeta:
    doc = pymupdf.open(str(path))
    m = doc.metadata or {}
    toc = doc.get_toc()
    doc_meta = DocMeta(
        title=m.get("title", "") or path.stem,
        author=m.get("author", ""),
        creator=m.get("creator", ""),
        page_count=doc.page_count,
        toc=toc,
        source_path=str(path.resolve()),
    )

    zoom = render_dpi / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)

    for i in range(doc.page_count):
        page = doc[i]
        rect = page.rect
        title, spath = section_for_page(toc, i)
        p = Page(number=i, width=rect.width, height=rect.height,
                 text=page.get_text("text"), section=title, section_path=spath)
        d = page.get_text("dict")
        image_blocks, text_blocks = _classify_blocks(d)
        p.elements = _extract_figures(page, i, image_blocks, rect.width * rect.height,
                                      matrix, image_min_area_frac)
        p.elements += _extract_text(i, text_blocks)
        for el in p.elements:
            el.section = title
        doc_meta.pages.append(p)

    doc.close()
    return doc_meta

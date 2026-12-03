"""原文件预览：统一转成按页的 PNG（PDF / Office / HTML 经 LibreOffice → PDF → pypdfium2 渲染），带缓存。

注意：pdfium 不是线程安全的，FastAPI 会在线程池里并发处理请求，所以所有 pdfium 调用必须串行（_pdfium_lock）。
实测并发渲染同一文件的多页会导致进程崩溃（SIGTRAP）。
"""
from __future__ import annotations

import threading
from pathlib import Path

import pypdfium2 as pdfium

from . import pipeline, registry
from .settings import KB_ROOT

_pdfium_lock = threading.Lock()


def page_count(doc_id) -> int:
    doc = registry.get_doc(doc_id)
    if doc["file_type"] in ("png", "jpg", "jpeg"):
        return 1
    pdf = pipeline.preview_pdf(doc_id)
    if not pdf:
        return 0
    with _pdfium_lock:
        d = pdfium.PdfDocument(str(pdf))
        try:
            return len(d)
        finally:
            d.close()


def page_png(doc_id, page: int, width: int = 1100) -> Path:
    doc = registry.get_doc(doc_id)
    if doc["file_type"] in ("png", "jpg", "jpeg"):
        return pipeline.raw_file(doc)
    out = KB_ROOT / "preview" / doc_id / f"{doc['version']}_p{page}_{width}.png"
    if out.exists():
        return out
    pdf = pipeline.preview_pdf(doc_id)
    with _pdfium_lock:
        if out.exists():
            return out
        d = pdfium.PdfDocument(str(pdf))
        try:
            pg = d[page]
            img = pg.render(scale=width / pg.get_width()).to_pil()
            pg.close()
        finally:
            d.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.png")
    img.save(tmp, optimize=True)
    try:
        tmp.replace(out)                   # 原子写入，避免并发读到半个文件
    except PermissionError:
        if out.exists():
            tmp.unlink(missing_ok=True)    # Windows 下若目标缓存正被读取流占用，保留已有完整文件即可
        else:
            raise
    return out

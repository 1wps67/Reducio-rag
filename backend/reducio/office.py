"""LibreOffice 调用（预览 PDF、旧格式转换，兼容 macOS / Linux / Windows）。

跨平台工程处理：
  1. LibreOffice 图形界面正在运行时，headless 进程会连到同一个用户配置并直接退出、不产生文件。
     解决：每次用独立的 -env:UserInstallation=file:///... 临时配置目录。
  2. Windows 上 soffice.bin 子进程退出后可能短暂持有临时配置目录句柄，清理时采用容错删除避免触发 WinError 32。
  3. 未安装 LibreOffice 时按当前操作系统返回准确的安装指令提示。
"""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time

from .settings import IS_WIN, KB_ROOT, SOFFICE, soffice_install_hint

_lock = threading.Lock()          # 同时只跑一个 soffice，避免内存和配置争用


class SofficeMissing(RuntimeError):
    pass


def available() -> bool:
    return bool(SOFFICE) and (Path(SOFFICE).exists() or shutil.which(SOFFICE) is not None)


def convert(src: Path, to: str, outdir: Path, timeout: int = 300) -> Path:
    """把 src 转成 to（pdf / docx / pptx / xlsx），返回输出文件路径"""
    if not available():
        raise SofficeMissing(f"没有找到 LibreOffice。{soffice_install_hint()}")
    outdir.mkdir(parents=True, exist_ok=True)
    tmp_root = KB_ROOT / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    prof_dir = Path(tempfile.mkdtemp(dir=tmp_root, prefix="lo_"))
    try:
        with _lock:
            cmd = [
                SOFFICE,
                f"-env:UserInstallation={prof_dir.as_uri()}",
                "--headless",
                "--norestore",
                "--convert-to",
                to,
                "--outdir",
                str(outdir),
                str(src),
            ]
            run_kwargs: dict = {
                "capture_output": True,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "timeout": timeout,
            }
            if IS_WIN and hasattr(subprocess, "CREATE_NO_WINDOW"):
                run_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            r = subprocess.run(cmd, **run_kwargs)
    finally:
        for attempt in range(3):
            shutil.rmtree(prof_dir, ignore_errors=(attempt == 2))
            if not prof_dir.exists():
                break
            time.sleep(0.08)

    out = outdir / f"{src.stem}.{to.split(':')[0]}"
    if not out.exists():
        raise RuntimeError(f"LibreOffice 转换失败（{src.name} → {to}）：{(r.stderr or r.stdout or '').strip()[-300:]}")
    return out

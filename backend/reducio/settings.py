"""运行配置：全部本地路径，支持由环境变量覆盖。原生适配 macOS（Apple Silicon）、Linux（x86_64 / aarch64）与 Windows（10/11 x64）。"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

IS_MAC = sys.platform == "darwin"
IS_WIN = sys.platform == "win32"
IS_LINUX = sys.platform.startswith("linux")


def _default_reducio_home(platform_name: str | None = None) -> Path:
    """按各操作系统标准目录规范返回运行环境与模型默认根目录：
      - macOS:   ~/Library/Application Support/Reducio-rag
      - Windows: %LOCALAPPDATA%\\Reducio-rag（避开 OneDrive 桌面/文档同步）
      - Linux:   $XDG_DATA_HOME/reducio-rag（默认 ~/.local/share/reducio-rag）
    """
    plat = platform_name or sys.platform
    if plat == "darwin":
        return Path.home() / "Library" / "Application Support" / "Reducio-rag"
    if plat == "win32":
        local_appdata = os.environ.get("LOCALAPPDATA")
        base = Path(local_appdata) if local_appdata else (Path.home() / "AppData" / "Local")
        return base / "Reducio-rag"
    xdg_data = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data) if xdg_data else (Path.home() / ".local" / "share")
    return base / "reducio-rag"


BASE_DIR = Path(__file__).resolve().parent.parent          # backend/
KB_ROOT = Path(os.path.expandvars(os.environ.get("REDUCIO_KB_ROOT", str(BASE_DIR.parent / "kb")))).expanduser().resolve()
FRONTEND_DIST = Path(os.path.expandvars(os.environ.get("REDUCIO_FRONTEND_DIST", str(BASE_DIR.parent / "frontend" / "dist")))).expanduser().resolve()
REDUCIO_HOME = Path(os.path.expandvars(os.environ.get("REDUCIO_HOME", str(_default_reducio_home())))).expanduser()
INDEX_ROOT = Path(os.path.expandvars(os.environ.get("REDUCIO_INDEX_ROOT", str(KB_ROOT / "index")))).expanduser().resolve()
MODEL_DIR = Path(os.path.expandvars(os.environ.get("REDUCIO_MODEL_DIR", str(REDUCIO_HOME / "models")))).expanduser()
AUTO_DOWNLOAD_MODELS = os.environ.get("REDUCIO_AUTO_DOWNLOAD_MODELS", "1") != "0"


def _find_mineru_kit(platform_name: str | None = None, py_executable: Path | None = None) -> str:
    """优先使用当前 Python 所在虚拟环境里的 mineru-kit（兼容 Windows Scripts/mineru-kit.exe），避免误用全局版本。"""
    env = os.environ.get("REDUCIO_MINERU_KIT")
    if env:
        return env
    plat = platform_name or sys.platform
    py_path = Path(py_executable or sys.executable)
    exe_names = ("mineru-kit.exe", "mineru-kit") if plat == "win32" else ("mineru-kit",)
    candidate_dirs = [py_path.parent]
    if plat == "win32":
        candidate_dirs.append(py_path.parent / "Scripts")
    for d in candidate_dirs:
        for name in exe_names:
            cand = d / name
            if cand.is_file():
                return str(cand)
    for name in exe_names:
        found = shutil.which(name)
        if found:
            return found
    return exe_names[0]


def _find_soffice(platform_name: str | None = None) -> str:
    """LibreOffice 探测：环境变量 → PATH → 各操作系统标准安装路径（Windows 优先使用无控制台弹窗的 soffice.com）。"""
    env = os.environ.get("REDUCIO_SOFFICE")
    if env:
        return env
    plat = platform_name or sys.platform
    path_names = ("soffice.com", "soffice.exe", "soffice") if plat == "win32" else ("soffice", "libreoffice")
    for name in path_names:
        found = shutil.which(name)
        if found:
            return found

    candidates: list[Path] = []
    if plat == "darwin":
        candidates.extend([
            Path("/Applications/LibreOffice.app/Contents/MacOS/soffice"),
            Path.home() / "Applications/LibreOffice.app/Contents/MacOS/soffice",
        ])
    elif plat == "win32":
        for env_key in ("ProgramFiles", "ProgramFiles(x86)", "PROGRAMW6432"):
            pf = os.environ.get(env_key)
            if pf:
                prog_dir = Path(pf) / "LibreOffice" / "program"
                candidates.extend([prog_dir / "soffice.com", prog_dir / "soffice.exe"])
        candidates.extend([
            Path(r"C:\Program Files\LibreOffice\program\soffice.com"),
            Path(r"C:\Program Files\LibreOffice\program\soffice.exe"),
        ])
    else:
        candidates.extend([
            Path("/usr/bin/soffice"),
            Path("/usr/bin/libreoffice"),
            Path("/usr/local/bin/soffice"),
            Path("/snap/bin/libreoffice"),
        ])

    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return ""


def soffice_install_hint(platform_name: str | None = None) -> str:
    plat = platform_name or sys.platform
    if plat == "darwin":
        return "安装：brew install --cask libreoffice（或从 libreoffice.org 下载安装后重启服务）"
    if plat == "win32":
        return "安装：winget install TheDocumentFoundation.LibreOffice（或从 libreoffice.org 下载安装后重启服务）"
    return "安装：Ubuntu/Debian 执行 sudo apt install libreoffice；RHEL/Rocky 执行 sudo dnf install libreoffice"


def scan_permission_hint(target: Path, platform_name: str | None = None) -> str:
    plat = platform_name or sys.platform
    if plat == "darwin":
        return (
            f"没有权限读取 {target}。macOS 上请在“系统设置 › 隐私与安全性 › 文件与文件夹（或完全磁盘访问权限）”"
            f"中允许终端访问该位置，然后重新启动 Reducio-rag"
        )
    if plat == "win32":
        return f"没有权限读取 {target}。请检查该文件夹的读取权限，或避免直接扫描受系统保护目录"
    return f"没有权限读取 {target}。请检查当前运行用户对该目录的读/执行权限（chmod +rx）"


MINERU_KIT = _find_mineru_kit()
SOFFICE = _find_soffice()

SUPPORTED = {
    "pdf": "paged", "png": "paged", "jpg": "paged", "jpeg": "paged",
    "docx": "paged", "doc": "paged", "html": "paged", "htm": "paged", "mhtml": "paged", "mht": "paged",
    "md": "flow", "markdown": "flow",
    "pptx": "slides", "ppt": "slides",
    "xlsx": "sheets", "xls": "sheets", "csv": "sheets",
}
LEGACY_CONVERT = {"doc": "docx", "ppt": "pptx", "xls": "xlsx"}   # 旧格式先用 LibreOffice 转换
COVERAGE_THRESHOLD = 0.95
WORKERS = int(os.environ.get("REDUCIO_WORKERS", "2"))
# 扫描目录时跳过的系统目录 / 工程依赖目录（兼容 macOS / Windows / Linux）
SKIP_DIRS = {
    ".git", "node_modules", ".venv", "__pycache__",
    ".Trash", ".DocumentRevisions-V100", ".Spotlight-V100",
    "$RECYCLE.BIN", "System Volume Information",
}

for sub in ("raw", "parsed", "preview", "vlm_cache", "config", "tmp", "index"):
    (KB_ROOT / sub).mkdir(parents=True, exist_ok=True)

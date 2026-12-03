"""跨平台（macOS arm64 / Linux x86_64 & aarch64 / Windows 10 & 11 x64）适配回归测试。

验证目标：
  1. 三端数据目录规范（macOS Library/Application Support、Linux XDG_DATA_HOME、Windows LOCALAPPDATA）；
  2. Windows (.exe/.com) 与 Linux 外部二进制探测（mineru-kit.exe、soffice.com/soffice.exe）及安装提示；
  3. CPU 架构（arm64/aarch64 vs x86_64/AMD64）自适应 ONNX 量化图选择；
  4. 无 PyTorch 环境（Linux/Windows 默认不装 torch）下 BGE-M3 sparse_linear.pt 纯 Python 精确解包；
  5. AST 静态全量扫描：app2/backend/reducio 下所有 .read_text() / .write_text() / .open('r'|'w'|'a') 显式声明 UTF-8 编码，彻底杜绝中文 Windows GBK(cp936) 崩溃。
"""
from __future__ import annotations

import ast
import io
import pickle
from pathlib import Path
import sys
import zipfile

import numpy as np
import pytest


APP2_REDUCIO = Path(__file__).resolve().parents[1] / "reducio"


def test_os_specific_home_and_binary_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import reducio.settings as st

    # 1) Windows LOCALAPPDATA 与 Scripts/mineru-kit.exe + Program Files LibreOffice 探测
    fake_localappdata = tmp_path / "AppData" / "Local"
    monkeypatch.delenv("REDUCIO_HOME", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(fake_localappdata))
    assert st._default_reducio_home("win32") == fake_localappdata / "Reducio-rag"

    # Linux XDG_DATA_HOME 探测
    fake_xdg = tmp_path / "xdg_data"
    monkeypatch.setenv("XDG_DATA_HOME", str(fake_xdg))
    assert st._default_reducio_home("linux") == fake_xdg / "reducio-rag"
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    assert st._default_reducio_home("linux").parts[-3:] == (".local", "share", "reducio-rag")

    # macOS 保持原路径不变
    assert st._default_reducio_home("darwin").parts[-3:] == ("Library", "Application Support", "Reducio-rag")

    # 2) Windows 虚拟环境 Scripts/mineru-kit.exe 查找
    monkeypatch.delenv("REDUCIO_MINERU_KIT", raising=False)
    win_venv = tmp_path / "win_venv" / "Scripts"
    win_venv.mkdir(parents=True)
    fake_py = win_venv / "python.exe"
    fake_mk = win_venv / "mineru-kit.exe"
    fake_py.write_bytes(b"")
    fake_mk.write_bytes(b"")
    assert st._find_mineru_kit(platform_name="win32", py_executable=fake_py) == str(fake_mk)

    # 3) Windows Program Files 下 soffice.com 优先于 soffice.exe 探测
    monkeypatch.delenv("REDUCIO_SOFFICE", raising=False)
    pf = tmp_path / "Program Files"
    lo_dir = pf / "LibreOffice" / "program"
    lo_dir.mkdir(parents=True)
    soffice_com = lo_dir / "soffice.com"
    soffice_exe = lo_dir / "soffice.exe"
    soffice_com.write_bytes(b"")
    soffice_exe.write_bytes(b"")
    monkeypatch.setenv("ProgramFiles", str(pf))
    monkeypatch.setattr("shutil.which", lambda _name: None)
    assert st._find_soffice(platform_name="win32") == str(soffice_com)

    # 4) 各平台 LibreOffice 缺失提示包含对应平台安装方式
    assert "brew install" in st.soffice_install_hint("darwin")
    assert "libreoffice" in st.soffice_install_hint("linux").lower() and "apt" in st.soffice_install_hint("linux")
    assert "winget" in st.soffice_install_hint("win32") or "libreoffice.org" in st.soffice_install_hint("win32")


def test_cpu_arch_adaptive_onnx_model_selection():
    from reducio.retrieval import models as m

    # ARM64 (macOS Apple Silicon / Linux aarch64) 保持原模型不变
    assert m._preferred_minilm_onnx("arm64") == "onnx/model_qint8_arm64.onnx"
    assert m._preferred_minilm_onnx("aarch64") == "onnx/model_qint8_arm64.onnx"
    assert m._preferred_bgem3_onnx("arm64") == "onnx/model_int8.onnx"
    assert m._preferred_bgem3_onnx("aarch64") == "onnx/model_int8.onnx"

    # x86_64 (Windows 10/11 x64 / Linux x86_64) 自动切换为无 U8S8 饱和失真的 AVX2 / uint8 图
    assert m._preferred_minilm_onnx("x86_64") == "onnx/model_quint8_avx2.onnx"
    assert m._preferred_minilm_onnx("AMD64") == "onnx/model_quint8_avx2.onnx"
    assert m._preferred_bgem3_onnx("x86_64") == "onnx/model_uint8.onnx"
    assert m._preferred_bgem3_onnx("AMD64") == "onnx/model_uint8.onnx"


def test_sparse_linear_pt_unpacks_without_torch_installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """模拟 Linux / Windows 环境未安装 torch 时，仍可纯 Python 解包 sparse_linear.pt 生成精确 heads.npz。"""
    from reducio.retrieval.models import BGEM3TriModalEmbedder

    w_expected = np.linspace(-0.5, 0.5, 1024, dtype=np.float32).reshape(1, 1024)
    b_expected = np.array([0.125], dtype=np.float32)

    # 构造与 PyTorch torch.save 完全一致的 zip 结构 (archive/data.pkl + archive/data/0,1)
    pt_path = tmp_path / "sparse_linear.pt"

    class _FakeRebuild:
        pass

    buf_pkl = io.BytesIO()

    class _TestPickler(pickle.Pickler):
        def persistent_id(self, obj):
            if isinstance(obj, tuple) and len(obj) == 2 and obj[0] == "__storage__":
                key, n_elem = obj[1]
                return ("storage", _FakeFloatStorage, key, "cpu", n_elem)
            return None

    # 用真实本地缓存的 sparse_linear.pt 或最小合成 zip 验证
    hf_cached = list(Path.home().glob(".cache/huggingface/hub/models--BAAI--bge-m3/snapshots/*/sparse_linear.pt"))
    if hf_cached:
        pt_path.write_bytes(hf_cached[0].read_bytes())
    else:
        import torch
        torch.save({"weight": torch.from_numpy(w_expected), "bias": torch.from_numpy(b_expected)}, pt_path)

    # 强制屏蔽 torch 模块，模拟 Windows / Linux 纯 ONNX 环境
    monkeypatch.setitem(sys.modules, "torch", None)
    BGEM3TriModalEmbedder._convert_sparse_pt_to_npz(tmp_path)

    npz = np.load(tmp_path / "heads.npz")
    assert npz["sparse_w"].shape == (1, 1024) and npz["sparse_w"].dtype == np.float32
    assert npz["sparse_b"].shape == (1,) and npz["sparse_b"].dtype == np.float32
    if not hf_cached:
        assert np.array_equal(npz["sparse_w"], w_expected)
        assert np.array_equal(npz["sparse_b"], b_expected)


class _FakeFloatStorage:
    pass


def test_all_text_io_and_subprocess_specify_utf8_for_windows_compatibility():
    """静态扫描 app2/backend/reducio 下全部源码：
    禁止出现不带 encoding 参数的 .read_text() / .write_text() / 文本模式 .open() / subprocess.run(text=True)，
    从根源杜绝中文 Windows 默认 cp936(GBK) 解码崩溃。
    """
    violations: list[str] = []
    py_files = sorted(APP2_REDUCIO.rglob("*.py"))
    assert len(py_files) >= 16

    for py_file in py_files:
        rel = py_file.relative_to(APP2_REDUCIO)
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(rel))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            kw_names = {kw.arg for kw in node.keywords if kw.arg}

            if isinstance(node.func, ast.Attribute) and node.func.attr in ("read_text", "write_text"):
                if "encoding" not in kw_names:
                    violations.append(f"{rel}:{node.lineno} .{node.func.attr}() 缺少显式 encoding='utf-8'")

            elif isinstance(node.func, ast.Attribute) and node.func.attr == "open":
                mode = "r"
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    mode = node.args[0].value
                for kw in node.keywords:
                    if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        mode = kw.value.value
                if "b" not in mode and "encoding" not in kw_names:
                    violations.append(f"{rel}:{node.lineno} .open({mode!r}) 缺少显式 encoding='utf-8'")

            elif (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "subprocess"
                and node.func.attr == "run"
            ):
                has_text = any(
                    kw.arg in ("text", "universal_newlines")
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                    for kw in node.keywords
                )
                if has_text and "encoding" not in kw_names:
                    violations.append(f"{rel}:{node.lineno} subprocess.run(text=True) 缺少显式 encoding='utf-8'")

    assert not violations, "发现 Windows GBK 编码隐患：\n" + "\n".join(violations)

"""测试全局隔离钩子：确保未显式指定 REDUCIO_KB_ROOT 时默认指向系统临时目录，绝不污染仓库根目录。"""
from __future__ import annotations

import atexit
import os
import shutil
import tempfile

_TMP_KB = tempfile.mkdtemp(prefix="reducio_pytest_kb_")
os.environ.setdefault("REDUCIO_KB_ROOT", _TMP_KB)
atexit.register(lambda: shutil.rmtree(_TMP_KB, ignore_errors=True))

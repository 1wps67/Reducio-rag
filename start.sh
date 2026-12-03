#!/bin/bash
# =============================================================================
# Reducio-rag 跨平台启动脚本（macOS Apple Silicon + Linux x86_64 / aarch64）
#
#   ./start.sh              启动（首次运行自动安装 uv、Python 3.12 环境与依赖）
#   ./start.sh --check      仅执行运行环境自检，不启动服务
#   ./start.sh --reinstall  重新安装 Python 依赖
#
# Windows 用户请运行：.\start.ps1 或双击 Reducio-rag.bat
#
# 可选环境变量：
#   REDUCIO_PORT            服务监听端口，默认 8077
#   REDUCIO_KB_ROOT         本地知识库存储目录，默认 ./kb
#   REDUCIO_HOME            Python 虚拟环境与本地 ONNX 模型目录
#                           - macOS 默认: ~/Library/Application Support/Reducio-rag
#                           - Linux 默认: ${XDG_DATA_HOME:-~/.local/share}/reducio-rag
#   PIP_INDEX               PyPI 镜像源，如 https://pypi.tuna.tsinghua.edu.cn/simple
#   NPM_REGISTRY            npm 镜像源，如 https://registry.npmmirror.com
#   MINERU_MODEL_SOURCE     MinerU 模型下载来源：huggingface（默认）/ modelscope
#   NO_BROWSER=1            启动后不自动唤起浏览器
# =============================================================================
set -eu

APP_DIR="$(cd "$(dirname "$0")" && pwd)"
PORT="${REDUCIO_PORT:-8077}"
export REDUCIO_KB_ROOT="${REDUCIO_KB_ROOT:-${APP_DIR}/kb}"

OS="$(uname -s)"
ARCH="$(uname -m)"

if [ -z "${REDUCIO_HOME:-}" ]; then
  if [ "${OS}" = "Darwin" ]; then
    REDUCIO_HOME="${HOME}/Library/Application Support/Reducio-rag"
  else
    REDUCIO_HOME="${XDG_DATA_HOME:-${HOME}/.local/share}/reducio-rag"
  fi
fi
export REDUCIO_HOME

VENV="${REDUCIO_HOME}/venv"
PY_VERSION="3.12"
STAMP="${VENV}/.reducio-installed"
LOCK="${APP_DIR}/backend/requirements.lock"
REQ="${APP_DIR}/backend/requirements.txt"

say()  { printf '\033[1m› %s\033[0m\n' "$*"; }
ok()   { printf '  \033[32m✓\033[0m %s\n' "$*"; }
warn() { printf '  \033[33m!\033[0m %s\n' "$*"; }
die()  { printf '\n\033[31m✗ %s\033[0m\n' "$*" >&2; exit 1; }

MODE="run"
for a in "$@"; do
  case "${a}" in
    --check) MODE="check" ;;
    --reinstall) rm -f "${STAMP}" ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
  esac
done

for p in /opt/homebrew/bin /usr/local/bin "${HOME}/.local/bin" "${HOME}/.cargo/bin" /snap/bin; do
  case ":${PATH}:" in *":${p}:"*) ;; *) [ -d "${p}" ] && PATH="${p}:${PATH}" ;; esac
done
export PATH

# ---------------------------------------------------------------- 操作系统与架构检查
say "检查运行环境"
case "${OS}" in
  Darwin)
    MACOS_VER="$(sw_vers -productVersion)"
    MACOS_MAJOR="${MACOS_VER%%.*}"
    if [ "${ARCH}" != "arm64" ]; then
      die "当前 Mac 为 Intel 架构（${ARCH}）。MinerU 依赖的 docvortex 仅提供 Apple Silicon（arm64）构建。"
    fi
    if [ "${MACOS_MAJOR}" -lt 14 ]; then
      die "需要 macOS 14（Sonoma）或更新版本，当前为 ${MACOS_VER}。"
    fi
    ok "macOS ${MACOS_VER}（${ARCH}）"
    ;;
  Linux)
    case "${ARCH}" in
      x86_64|aarch64) ;;
      *) die "Linux 仅支持 x86_64 与 aarch64 架构，当前为 ${ARCH}。" ;;
    esac
    if command -v ldd >/dev/null 2>&1; then
      LDD_OUT="$(ldd --version 2>&1 | head -n 1 || true)"
      case "${LDD_OUT}" in
        *musl*)
          die "检测到 musl libc（如 Alpine Linux）。docvortex 要求 glibc >= 2.28，请改用 Ubuntu 20.04+ / Debian 11+ / Rocky 8+。"
          ;;
      esac
      GLIBC_VER="$(printf '%s' "${LDD_OUT}" | grep -oE '[0-9]+\.[0-9]+$' || true)"
      if [ -n "${GLIBC_VER}" ]; then
        G_MAJ="${GLIBC_VER%%.*}"
        G_MIN="${GLIBC_VER#*.}"
        if [ "${G_MAJ}" -lt 2 ] || { [ "${G_MAJ}" -eq 2 ] && [ "${G_MIN}" -lt 28 ]; }; then
          die "当前系统 glibc 版本为 ${GLIBC_VER}，需要 glibc >= 2.28（如 Ubuntu 20.04+、Debian 11+、Rocky 8+）。"
        fi
        ok "Linux（${ARCH}，glibc ${GLIBC_VER}）"
      else
        ok "Linux（${ARCH}）"
      fi
    else
      ok "Linux（${ARCH}）"
    fi
    ;;
  MINGW*|MSYS*|CYGWIN*)
    die "检测到 Windows Git Bash / MSYS 环境。请在 PowerShell 中运行 .\\start.ps1，或直接双击 Reducio-rag.bat 启动。"
    ;;
  *)
    warn "未专门验证的操作系统：${OS}（${ARCH}），将尝试按通用 POSIX 流程启动。"
    ;;
esac

# ---------------------------------------------------------------- uv 与外部工具检查
if ! command -v uv >/dev/null 2>&1; then
  if [ "${MODE}" = "check" ]; then
    warn "未检测到 uv（首次启动会自动安装）"
  else
    say "安装 uv（Python 环境管理工具）"
    if [ "${OS}" = "Darwin" ] && command -v brew >/dev/null 2>&1; then
      brew install uv
    else
      curl -LsSf https://astral.sh/uv/install.sh | sh
      PATH="${HOME}/.local/bin:${PATH}"
    fi
    command -v uv >/dev/null 2>&1 || die "uv 安装失败，请参考 https://docs.astral.sh/uv/ 手动安装。"
  fi
fi
command -v uv >/dev/null 2>&1 && ok "uv $(uv --version | awk '{print $2}')"

SOFFICE_BIN=""
if command -v soffice >/dev/null 2>&1; then
  SOFFICE_BIN="$(command -v soffice)"
elif command -v libreoffice >/dev/null 2>&1; then
  SOFFICE_BIN="$(command -v libreoffice)"
elif [ "${OS}" = "Darwin" ] && [ -x /Applications/LibreOffice.app/Contents/MacOS/soffice ]; then
  SOFFICE_BIN="/Applications/LibreOffice.app/Contents/MacOS/soffice"
elif [ "${OS}" = "Darwin" ] && [ -x "${HOME}/Applications/LibreOffice.app/Contents/MacOS/soffice" ]; then
  SOFFICE_BIN="${HOME}/Applications/LibreOffice.app/Contents/MacOS/soffice"
elif [ -x /snap/bin/libreoffice ]; then
  SOFFICE_BIN="/snap/bin/libreoffice"
fi

if [ -n "${SOFFICE_BIN}" ]; then
  ok "LibreOffice：${SOFFICE_BIN}"
  export REDUCIO_SOFFICE="${SOFFICE_BIN}"
else
  if [ "${OS}" = "Darwin" ]; then
    warn "未检测到 LibreOffice：Office/HTML 原文件预览与 .doc/.ppt/.xls 转换不可用（解析与检索不受影响）。安装：brew install --cask libreoffice"
  else
    warn "未检测到 LibreOffice：Office/HTML 原文件预览与 .doc/.ppt/.xls 转换不可用（解析与检索不受影响）。安装：sudo apt install libreoffice 或 sudo dnf install libreoffice"
  fi
fi

if [ -f "${APP_DIR}/frontend/dist/index.html" ]; then
  ok "前端已构建（frontend/dist）"
else
  command -v npm >/dev/null 2>&1 && ok "Node.js $(node -v)" || warn "未检测到 Node.js，且 frontend/dist 尚未构建。"
fi

if [ "${OS}" = "Darwin" ]; then
  case "${APP_DIR}" in
    *"Mobile Documents"*|*"/Desktop/"*|*"/Documents/"*)
      warn "程序目录可能位于 iCloud 同步范围内，建议用 REDUCIO_KB_ROOT=~/Reducio-kb 指向非同步目录。" ;;
  esac
fi

if [ -x "${VENV}/bin/python" ] && [ -f "${STAMP}" ]; then
  ok "Python 运行环境：${VENV}"
else
  warn "Python 运行环境尚未初始化（首次启动将自动创建并安装依赖）"
fi
[ "${MODE}" = "check" ] && { say "环境检查完成"; exit 0; }

# ---------------------------------------------------------------- Python 依赖安装
if [ ! -x "${VENV}/bin/python" ] || [ ! -f "${STAMP}" ]; then
  say "初始化 Python ${PY_VERSION} 虚拟环境与依赖（目标目录：${VENV}）"
  mkdir -p "${REDUCIO_HOME}"
  [ -x "${VENV}/bin/python" ] || uv venv -p "${PY_VERSION}" "${VENV}" || die "创建 Python 虚拟环境失败"
  INDEX_ARGS=""
  [ -n "${PIP_INDEX:-}" ] && INDEX_ARGS="--index-url ${PIP_INDEX}"
  if [ -f "${LOCK}" ]; then REQ_FILE="${LOCK}"; else REQ_FILE="${REQ}"; fi
  # shellcheck disable=SC2086
  uv pip install -p "${VENV}/bin/python" ${INDEX_ARGS} -r "${REQ_FILE}" \
    || die "Python 依赖安装失败。网络受限时可使用镜像重试：PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple ./start.sh --reinstall"
  "${VENV}/bin/python" -c "import mineru, docvortex, fastapi, pypdfium2, openai, onnxruntime" \
    || die "核心依赖校验失败，请执行 ./start.sh --reinstall"
  date > "${STAMP}"
  ok "Python 依赖安装完成"
fi
export REDUCIO_MINERU_KIT="${VENV}/bin/mineru-kit"

# ---------------------------------------------------------------- 前端静态包检查
if [ ! -f "${APP_DIR}/frontend/dist/index.html" ]; then
  command -v npm >/dev/null 2>&1 || die "缺少 frontend/dist 且未安装 Node.js，请先安装 Node.js 20+。"
  say "构建前端静态产物"
  (
    cd "${APP_DIR}/frontend"
    if [ -n "${NPM_REGISTRY:-}" ]; then npm install --registry "${NPM_REGISTRY}"; else npm install; fi
    npm run build
  ) || die "前端构建失败"
fi

# ---------------------------------------------------------------- 端口占用检测与浏览器唤起
port_in_use() {
  if command -v lsof >/dev/null 2>&1; then
    lsof -nP -iTCP:"${PORT}" -sTCP:LISTEN >/dev/null 2>&1
    return $?
  fi
  if command -v ss >/dev/null 2>&1; then
    ss -tln 2>/dev/null | awk '{print $4}' | grep -Eq "(^|:)${PORT}$"
    return $?
  fi
  return 1
}

open_browser() {
  local url="$1"
  [ -n "${NO_BROWSER:-}" ] && return 0
  if [ "${OS}" = "Darwin" ] && command -v open >/dev/null 2>&1; then
    open "${url}" >/dev/null 2>&1 || true
  elif [ "${OS}" = "Linux" ] && [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] && command -v xdg-open >/dev/null 2>&1; then
    xdg-open "${url}" >/dev/null 2>&1 || true
  fi
}

if port_in_use; then
  if curl -s -m 2 "http://127.0.0.1:${PORT}/api/kb/health" | grep -q kb_root; then
    say "Reducio-rag 已在运行：http://127.0.0.1:${PORT}"
    open_browser "http://127.0.0.1:${PORT}"
    exit 0
  fi
  die "端口 ${PORT} 已被其他进程占用，请更换端口：REDUCIO_PORT=8078 ./start.sh"
fi

# ---------------------------------------------------------------- 启动服务
mkdir -p "${REDUCIO_KB_ROOT}"
export PYTHONUTF8=1
export PYTHONUNBUFFERED=1
export MINERU_MODEL_SMALL_BACKEND="${MINERU_MODEL_SMALL_BACKEND:-onnx}"
if [ "${OS}" = "Darwin" ]; then
  export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
fi

say "Reducio-rag 启动中：http://127.0.0.1:${PORT}"
echo "  知识库目录：${REDUCIO_KB_ROOT}"
echo "  运行环境与模型目录：${REDUCIO_HOME}"
echo "  按 Ctrl+C 停止服务"

if [ -z "${NO_BROWSER:-}" ]; then
  (
    for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30; do
      sleep 1
      if curl -s -m 1 "http://127.0.0.1:${PORT}/api/kb/health" >/dev/null 2>&1; then
        open_browser "http://127.0.0.1:${PORT}"
        break
      fi
    done
  ) &
fi

cd "${APP_DIR}/backend"
exec "${VENV}/bin/python" -m uvicorn reducio.main:app --host 127.0.0.1 --port "${PORT}"

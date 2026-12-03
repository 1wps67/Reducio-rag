# =============================================================================
# Reducio-rag 启动脚本（Windows 10 / 11 x64）
#
#   .\start.ps1             启动（首次运行自动安装 uv、Python 3.12 与全部依赖）
#   .\start.ps1 -Check      仅执行运行环境自检，不启动服务
#   .\start.ps1 -Reinstall  重新安装 Python 依赖
#
# 也可在资源管理器中直接双击 Reducio-rag.bat 启动。
# =============================================================================
param(
    [switch]$Check,
    [switch]$Reinstall,
    [switch]$Help
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

if ($Help) {
    Get-Content -LiteralPath $MyInvocation.MyCommand.Path -TotalCount 10 | ForEach-Object { $_ }
    exit 0
}

function Say($msg)  { Write-Host "› $msg" -ForegroundColor Cyan }
function Ok($msg)   { Write-Host "  ✓ $msg" -ForegroundColor Green }
function Warn($msg) { Write-Host "  ! $msg" -ForegroundColor Yellow }
function Die($msg)  { Write-Host "`n✗ $msg" -ForegroundColor Red; exit 1 }

$AppDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Port = if ($env:REDUCIO_PORT) { [int]$env:REDUCIO_PORT } else { 8077 }
if (-not $env:REDUCIO_KB_ROOT) {
    $env:REDUCIO_KB_ROOT = Join-Path $AppDir "kb"
}
if (-not $env:REDUCIO_HOME) {
    $LocalBase = if ($env:LOCALAPPDATA) { $env:LOCALAPPDATA } else { Join-Path $HOME "AppData\Local" }
    $env:REDUCIO_HOME = Join-Path $LocalBase "Reducio-rag"
}

$Venv = Join-Path $env:REDUCIO_HOME "venv"
$VenvPy = Join-Path $Venv "Scripts\python.exe"
$VenvMineru = Join-Path $Venv "Scripts\mineru-kit.exe"
$Stamp = Join-Path $Venv ".reducio-installed"
$LockFile = Join-Path $AppDir "backend\requirements.lock"
$ReqFile = Join-Path $AppDir "backend\requirements.txt"
$PyVersion = "3.12"

if ($Reinstall -and (Test-Path -LiteralPath $Stamp)) {
    Remove-Item -LiteralPath $Stamp -Force
}

foreach ($extraPath in @((Join-Path $HOME ".local\bin"), (Join-Path $HOME ".cargo\bin"))) {
    if ((Test-Path -LiteralPath $extraPath) -and ($env:Path -notlike "*$extraPath*")) {
        $env:Path = "$extraPath;$env:Path"
    }
}

# ---------------------------------------------------------------- 系统与架构检查
Say "检查 Windows 运行环境"
$Arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
if ($Arch -notin @("X64", "Arm64")) {
    Die "仅支持 64 位 Windows 10/11（X64 / Arm64），当前架构为 $Arch。"
}
$WinVer = [System.Environment]::OSVersion.Version
if ($WinVer.Major -lt 10) {
    Die "需要 Windows 10 或 Windows 11，当前版本为 $WinVer。"
}
Ok "Windows $($WinVer.Major).$($WinVer.Minor) Build $($WinVer.Build) ($Arch)"

# ---------------------------------------------------------------- 检查 / 安装 uv
$UvCmd = Get-Command uv -ErrorAction SilentlyContinue
if (-not $UvCmd) {
    if ($Check) {
        Warn "未检测到 uv（首次启动将自动安装）"
    } else {
        Say "安装 uv（Python 环境管理工具）"
        powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
        foreach ($p in @((Join-Path $HOME ".local\bin"), (Join-Path $HOME ".cargo\bin"))) {
            if ((Test-Path -LiteralPath $p) -and ($env:Path -notlike "*$p*")) {
                $env:Path = "$p;$env:Path"
            }
        }
        $UvCmd = Get-Command uv -ErrorAction SilentlyContinue
        if (-not $UvCmd) {
            Die "uv 自动安装失败，请手动执行：winget install --id=astral-sh.uv -e"
        }
    }
}
if ($UvCmd) {
    $UvVer = (& uv --version) -replace "^uv\s+", ""
    Ok "uv $UvVer"
}

# ---------------------------------------------------------------- 探测 LibreOffice
$SofficeBin = $env:REDUCIO_SOFFICE
if (-not $SofficeBin) {
    foreach ($cmdName in @("soffice.com", "soffice.exe")) {
        $hit = Get-Command $cmdName -ErrorAction SilentlyContinue
        if ($hit) { $SofficeBin = $hit.Source; break }
    }
}
if (-not $SofficeBin) {
    $LoCandidates = @(
        (Join-Path $env:ProgramFiles "LibreOffice\program\soffice.com"),
        (Join-Path $env:ProgramFiles "LibreOffice\program\soffice.exe")
    )
    if (${env:ProgramFiles(x86)}) {
        $LoCandidates += (Join-Path ${env:ProgramFiles(x86)} "LibreOffice\program\soffice.com")
        $LoCandidates += (Join-Path ${env:ProgramFiles(x86)} "LibreOffice\program\soffice.exe")
    }
    foreach ($cand in $LoCandidates) {
        if ($cand -and (Test-Path -LiteralPath $cand)) {
            $SofficeBin = $cand
            break
        }
    }
}
if ($SofficeBin) {
    Ok "LibreOffice：$SofficeBin"
    $env:REDUCIO_SOFFICE = $SofficeBin
} else {
    Warn "未检测到 LibreOffice：Office/HTML 原文件预览与 .doc/.ppt/.xls 转换不可用（解析与检索不受影响）。安装：winget install TheDocumentFoundation.LibreOffice"
}

# ---------------------------------------------------------------- 检查前端构建产物
$DistIndex = Join-Path $AppDir "frontend\dist\index.html"
if (Test-Path -LiteralPath $DistIndex) {
    Ok "前端已构建（frontend\dist）"
} else {
    $NpmCmd = Get-Command npm -ErrorAction SilentlyContinue
    if ($NpmCmd) {
        Ok "Node.js $(& node -v)"
    } else {
        Warn "未检测到 Node.js，且 frontend\dist 尚未构建。"
    }
}

if ((Test-Path -LiteralPath $VenvPy) -and (Test-Path -LiteralPath $Stamp)) {
    Ok "Python 运行环境：$Venv"
} else {
    Warn "Python 运行环境尚未初始化（首次启动将自动安装，需要几分钟）"
}

if ($Check) {
    Say "环境检查完成"
    exit 0
}

# ---------------------------------------------------------------- 安装 Python 3.12 与依赖
if ((-not (Test-Path -LiteralPath $VenvPy)) -or (-not (Test-Path -LiteralPath $Stamp))) {
    Say "初始化 Python $PyVersion 虚拟环境与依赖（目标目录：$Venv）"
    New-Item -ItemType Directory -Force -Path $env:REDUCIO_HOME | Out-Null
    if (-not (Test-Path -LiteralPath $VenvPy)) {
        & uv venv -p $PyVersion $Venv
        if ($LASTEXITCODE -ne 0) { Die "创建 Python 虚拟环境失败" }
    }
    $TargetReq = if (Test-Path -LiteralPath $LockFile) { $LockFile } else { $ReqFile }
    $PipArgs = @("pip", "install", "-p", $VenvPy, "-r", $TargetReq)
    if ($env:PIP_INDEX) {
        $PipArgs += @("--index-url", $env:PIP_INDEX)
    }
    & uv @PipArgs
    if ($LASTEXITCODE -ne 0) {
        Die 'Python 依赖安装失败。网络受限时可设置镜像后重试：$env:PIP_INDEX="https://pypi.tuna.tsinghua.edu.cn/simple"; .\start.ps1 -Reinstall'
    }
    & $VenvPy -c "import mineru, docvortex, fastapi, pypdfium2, openai, onnxruntime"
    if ($LASTEXITCODE -ne 0) {
        Die "核心依赖加载校验失败，请执行 .\start.ps1 -Reinstall"
    }
    Set-Content -LiteralPath $Stamp -Value (Get-Date -Format o) -Encoding UTF8
    Ok "Python 依赖安装完成"
}
$env:REDUCIO_MINERU_KIT = $VenvMineru

# ---------------------------------------------------------------- 前端构建（仅在缺少 dist 时执行）
if (-not (Test-Path -LiteralPath $DistIndex)) {
    if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
        Die "缺少 frontend\dist 且未安装 Node.js，请先安装 Node.js 20+。"
    }
    Say "构建前端静态产物"
    Push-Location (Join-Path $AppDir "frontend")
    try {
        if ($env:NPM_REGISTRY) {
            & npm install --registry $env:NPM_REGISTRY
        } else {
            & npm install
        }
        if ($LASTEXITCODE -ne 0) { Die "npm install 失败" }
        & npm run build
        if ($LASTEXITCODE -ne 0) { Die "前端构建失败" }
    } finally {
        Pop-Location
    }
}

# ---------------------------------------------------------------- 端口检查与启动服务
$Listening = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($Listening) {
    try {
        $Health = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/kb/health" -TimeoutSec 2
        if ($Health.kb_root) {
            Say "Reducio-rag 已在运行：http://127.0.0.1:$Port"
            if ($env:NO_BROWSER -ne "1") { Start-Process "http://127.0.0.1:$Port" | Out-Null }
            exit 0
        }
    } catch {}
    Die "端口 $Port 已被其他程序占用，请更换端口后重试：`$env:REDUCIO_PORT=8078; .\start.ps1"
}

New-Item -ItemType Directory -Force -Path $env:REDUCIO_KB_ROOT | Out-Null
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
if (-not $env:MINERU_MODEL_SMALL_BACKEND) {
    $env:MINERU_MODEL_SMALL_BACKEND = "onnx"
}

Say "Reducio-rag 启动中：http://127.0.0.1:$Port"
Write-Host "  知识库目录：$($env:REDUCIO_KB_ROOT)"
Write-Host "  运行环境与模型目录：$($env:REDUCIO_HOME)"
Write-Host "  按 Ctrl+C 停止服务"

if ($env:NO_BROWSER -ne "1") {
    Start-Job -ScriptBlock {
        param($TargetUrl, $HealthUrl)
        for ($i = 0; $i -lt 30; $i++) {
            Start-Sleep -Seconds 1
            try {
                $r = Invoke-WebRequest -Uri $HealthUrl -UseBasicParsing -TimeoutSec 1
                if ($r.StatusCode -eq 200) {
                    Start-Process $TargetUrl | Out-Null
                    break
                }
            } catch {}
        }
    } -ArgumentList "http://127.0.0.1:$Port", "http://127.0.0.1:$Port/api/kb/health" | Out-Null
}

Push-Location (Join-Path $AppDir "backend")
try {
    & $VenvPy -m uvicorn reducio.main:app --host 127.0.0.1 --port $Port
} finally {
    Pop-Location
}

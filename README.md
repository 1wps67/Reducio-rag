<div align="center">
  <img src="frontend/public/favicon.svg" alt="Reducio-rag Logo" width="76" height="76" />
  <h1>Reducio-rag</h1>
  <p><strong>面向复杂办公文档与本地 AI Agent 的全链路可溯源知识库系统，解决文档解析黑盒漏字、内嵌表格漏检与无显卡设备毫秒级精确检索难题。</strong></p>
  <p>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2D3EA8.svg" alt="License: Apache 2.0" /></a>
    <img src="https://img.shields.io/badge/Python-3.11--3.14-0F766E.svg" alt="Python 3.11-3.14" />
    <img src="https://img.shields.io/badge/Platform-macOS_%7C_Linux_%7C_Windows-182026.svg" alt="Platform" />
    <img src="https://img.shields.io/badge/Inference-Pure_CPU_(ONNX)-2D3EA8.svg" alt="Pure CPU ONNX" />
    <img src="https://img.shields.io/badge/Agent-MCP_%2B_Skill_Ready-0F766E.svg" alt="MCP Ready" />
  </p>
</div>


---

## 一句话介绍与 30 秒适用性判断

**Reducio-rag** 是一个运行在你自己电脑或内网服务器上的本地知识库系统：它把 Word、PPT、Excel、PDF、扫描件、HTML、CSV、Markdown 等异构办公文档解析为统一的文档树（`DocTree`）与结构化切片（`Chunks`），提供**五栏双向对照看板**供你逐页检查解析有无漏字错表，并通过**零外部数据库依赖的纯 CPU 三模态混合索引**与**标准 MCP 协议**向你日常使用的 AI 编程/办公助手（DeepSeek harness、Codex、Claude Code、Workbuddy等）提供精确到页码和表格行号的证据。

- **适合你，如果你需要**：
  - 处理含跨页合并表格、同页多图表、扫描截图的真实企业/学术办公文档，且不能容忍“解析静默丢掉一半内容却毫无提示”；
  - 在没有独立显卡（GPU）、不想维护 Docker + Elasticsearch + Milvus 集群的笔记本或普通 Linux 主机上开箱即用；
  - 让同机 AI Agent 按项目隔离查阅本地私有资料，要求每次回答必须给出可核验的《文档名》+ 页码/行号，并在资料无记载时诚实拒答。
- **不适合你，如果你的场景是**：
  - 百亿级网页规模的分布式公网搜索引擎，或多租户公网 SaaS 托管平台（本系统专注单机/内网十万切片量级的高保真知识底座，10 万切片仅占约 `635 MB` 磁盘与 `1.5 GB` 内存）。

---

## 关键特性

- **五栏双向血缘对照看板 + `>=95%` 完整度门控**：每个文件均提供「原文件预览 ↔ 解析块 ↔ 统一文档树 `DocTree` ↔ 结构切分规则 ↔ 检索切片 `Chunks`」五栏并排视图，点击任意一栏即时联动高亮其余四栏；独立提取原生文本做词元覆盖率对账，低于 `95%` 自动标为 `待复核` 并列出缺失词元，彻底告别黑盒调参。
- **17 种后缀高保真解析与混合块表格穿透**：以 `MinerU 4.2.3 Flash` 与原生 Markdown AST 为主干，结合 `python-docx / python-pptx / openpyxl` 靶向校准标题层级、集合签名对齐双图表、提取 Excel 计算值与原始公式落盘 SQLite；索引层穿透章节混合块（`kind="section"`）提取内嵌表格，解决传统方案漏检过半内嵌表的顽疾。
- **零外部数据库的纯 CPU 毫秒级三模态混合检索**：无需安装 Elasticsearch 或向量数据库，全部持久化于本地 SQLite 与紧凑 NumPy/CSR 文件。入库预折叠 7 字段 `Zaragoza BM25F`（10 万块查询 P50 `1.33 ms`，较 FTS5 提速 45 倍），配合 `BGE-M3` 单次 CPU 前向同时导出 `1024d` 稠密向量与神经稀疏词权，支持 `fast`（~10ms）、`cpu_pro`（本地 8-bit 交叉精排 ~130ms）、`cascade`（默认多路共识门控级联，P50 `11.3 ms`，节省 72.7% API 调用）与 `quality` 四档切换。
- **统计严格校准的防幻觉拒答（Split Conformal Abstention）**：融合多通道共识特征执行 Platt 概率校准与分裂共形预测，对包含真实业务实体但库内无依据的诱饵不可答题在冻结评测集实现 `100%` 识别告警，同时保留最相近线索与库内文档清单防误杀。
- **多项目（`M:N`）毫秒级物理隔离**：同一份规范或可同时挂载至多个项目而无需重复解析或重算向量；每个项目拥有独立预编译的内存词频（IDF）与向量快照，检索互不串语义。
- **面向端侧 Agent 的单工具重装 MCP + Skill**：内置零第三方 SDK 依赖的标准 `stdio` MCP Server（仅暴露唯一高内聚工具 `reducio_search`），支持 `1~4` 条 `{question, keywords}` 双轨子查询轮转配额合并、沿双向指针原位无损拼回完整章节/去重表头整表、自适应字符预算（`4500~10500` 字，硬上限 `15000` 字），并对扫描件图表自动透传本机原图路径供多模态 Agent 看图复核。

---

## 系统架构图

<p align="center">
  <img src="docs/architecture.png" alt="Reducio-rag 端到端系统架构图" width="100%" />
</p>

1. **异构输入与内容寻址去重（Input Docs · 17 Formats）**：支持 PDF（文本型/扫描件）、DOCX/DOC、PPTX/PPT、XLSX/XLS/CSV、HTML/MHTML、Markdown、PNG/JPG，通过 `SHA-256` 去重与多项目（`M:N`）挂载实现相同内容跨项目零重解析共享。
2. **多通道解析与原生靶向增强（Multi-Channel Parsing & Native Enrichment）**：以 `MinerU Flash` 与原生 Markdown AST 为主干，分轨结合 `python-docx` 样式校准、`openpyxl` 双扫公式与 SQLite 落表、全量 HTML Body 保全及 `PPTX` 图表序列签名匹配 + VLM 按需补全，提取结构化标题、正文/代码、二维表格网格与图表/OCR 流。
3. **白盒文档树、零重叠切分与纯 CPU 混合索引（White-Box DocTree & Pure-CPU Hybrid Index）**：统一收敛为 `DocTree 1.2`，经 `>=95%` 独立参照完整度门控与**五栏双向血缘对照看板**审计后，由 `Chunker v2` 执行零字符重叠结构切分；底层无需外部数据库，基于本地 SQLite、7 字段预折叠 `CSR-BM25F`（`1.3 ms`）与 `BGE-M3` 8-bit ONNX（稠密子向量 + 神经稀疏）构建项目级物理隔离内存快照。
4. **双轨检索、门控级联与端侧 Agent 协同（Dual-Track Retrieval & Agent MCP）**：面向 `DSH / Codex + SKILL.md` 等同机 Agent，通过标准 `stdio` MCP 工具 `reducio_search` 接收 `1~4` 条 `{question, keywords}` 双轨子查询，并行执行 `CSR-BM25F + 表格行定位` 与 `三模态 RRF(k=12) + 树图分数传播`，经 `FastCascade` 多路共识门控（73% 查询 `11.3 ms` CPU 直出 / 27% 疑难查询精排 + 分裂共形拒答）后，在 `4.5k~15k` 自适应预算内沿双向链原位拼回完整章节与去重表头整表，输出精确到页码与表格行号的可溯源证据。

<details>
<summary><strong>展开查看仓库目录结构说明</strong></summary>

```text
.
├── start.sh / Reducio-rag.command  # macOS & Linux 一键环境引导与启动脚本
├── start.ps1 / Reducio-rag.bat     # Windows PowerShell 启动脚本与资源管理器双击入口
├── docs/architecture.png           # 系统端到端架构配图
├── backend/
│   ├── pyproject.toml              # 包定义、开发测试依赖与 reducio-mcp 命令行入口
│   ├── requirements.txt            # 跨平台核心依赖（含 PEP 508 平台互斥标记）
│   ├── requirements.lock           # uv --universal 生成的三端通用版本锁文件
│   ├── reducio/
│   │   ├── main.py                 # FastAPI HTTP 接口（/api/kb/*、/api/llm/*）与前端托管
│   │   ├── mcp_server.py           # 标准 MCP Server (stdio)：暴露 reducio_search
│   │   ├── pipeline.py             # 八阶段入库主控调度与增量复用
│   │   ├── board.py                # 五栏对照看板血缘对齐与缺口检查
│   │   ├── registry.py             # SQLite 文档版本与多项目(M:N)注册表
│   │   ├── settings.py / office.py / preview.py / llm.py
│   │   ├── core/                   # 解析适配与结构切分内核 (mineru_adapter, md_adapter, doctree, table_split, chunker)
│   │   └── retrieval/              # 混合索引与检索引擎 (tokenize, records, models, store, search, agent_search, service)
│   └── tests/                      # 71 项离线单元与集成回归测试套件
├── frontend/                       # React 19 + TypeScript + Vite 8 工作台（含预构建 dist/，免 Node 亦可直接启动）
├── skill/reducio-kb-search/        # 端侧 Agent 协同检索技能规程 (SKILL.md)
├── CITATION.cff                    # 开源致谢与学术文献引用清单（CFF 1.2.0）
├── CONTRIBUTING.md                 # Issue 规范、分支约定、编码铁律与测试要求
├── SECURITY.md                     # 安全策略与漏洞私密报告通道
└── LICENSE                         # Apache-2.0 开源许可证
```
</details>

---

## 环境要求与可复制的快速开始

### 1. 环境要求

| 项目 | 要求 | 说明 |
|---|---|---|
| **操作系统** | **macOS 14+**（Apple Silicon `arm64`）<br/>**Linux**（`x86_64` / `aarch64`，`glibc >= 2.28`，如 Ubuntu 20.04+、Debian 11+、Rocky 8+）<br/>**Windows 10 / 11**（`x64`） | 受上游预编译二进制包限制，暂不支持 Intel Mac（`macosx_x86_64`）与 Alpine Linux（`musl`）；容器部署推荐 `python:3.12-slim-bookworm` |
| **硬件与磁盘** | 纯 CPU 即可运行（无需独立显卡）；建议预留 **3 GB** 磁盘空间与 **4 GB+** 可用内存 | 首次启动自动安装独立 Python 3.12 环境及本地 8-bit ONNX 检索模型；前端 `dist/` 已预构建，无需安装 Node.js 即可运行 |
| **可选组件** | **LibreOffice**（推荐安装） | 用于 Word/PPT/Excel/HTML 原文件分页预览及旧版 `.doc/.ppt/.xls` 自动转换；未安装不影响 `.docx/.pptx/.xlsx/.pdf/.md/.csv` 解析与检索 |

### 2. 一键快速启动（直接复制执行）

#### macOS（Apple Silicon）与 Linux

```bash
# 1. 克隆仓库并进入目录
git clone https://github.com/1wps67/Reducio-rag.git
cd Reducio-rag

# 2. （可选）安装 LibreOffice 以启用 Office 原文件分页预览
# macOS:         brew install --cask libreoffice
# Ubuntu/Debian: sudo apt update && sudo apt install -y libreoffice
# Rocky/RHEL:    sudo dnf install -y libreoffice

# 3. 一键自检、安装隔离环境并启动服务（默认自动打开 http://127.0.0.1:8077）
chmod +x start.sh Reducio-rag.command
./start.sh
```

> - **无桌面 Linux 服务器启动**：`NO_BROWSER=1 ./start.sh`
> - **国内网络加速首次安装**：`PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple ./start.sh`
> - **仅检查环境不启动**：`./start.sh --check`

#### Windows 10 / 11（PowerShell）

```powershell
# 1. 克隆仓库并进入目录
git clone https://github.com/1wps67/Reducio-rag.git
cd Reducio-rag

# 2. （可选）安装 LibreOffice 以启用 Office 原文件分页预览
winget install TheDocumentFoundation.LibreOffice

# 3. 启动服务（自动引导 uv 与 Python 3.12 预编译环境，无需安装 Visual Studio C++ 编译工具）
.\start.ps1
```

> 也可直接在资源管理器中双击 **`Reducio-rag.bat`**（macOS 可双击 **`Reducio-rag.command`**）启动。国内网络慢时可在 PowerShell 执行：`$env:PIP_INDEX="https://pypi.tuna.tsinghua.edu.cn/simple"; .\start.ps1 -Reinstall`。

---

## 基本用法

### 1. 配置视觉与精排模型（可选，纯本地检索可跳过）
浏览器打开 `http://127.0.0.1:8077`，点击顶部 **「模型与 Prompt」**：填入 OpenAI 兼容接口密钥（默认适配 `deepseek-flash`，用于复杂截图表格还原与 `cascade / quality` 档疑难查询列表精排），点击「测试连接」并保存。若不配置 API Key，系统依然完整支持 17 种格式解析、五栏看板以及纯本地 CPU 的 `fast`（三模态混合）与 `cpu_pro`（本地交叉精排）检索。

### 2. 按项目导入文档与五栏血缘质检
1. 在 **「文件库」** 顶部可新建业务项目（如 `算力集群一期`、`财务制度`），勾选导入归属项目后拖拽上传文件，或输入本机文件夹路径批量扫描导入；上传后也可在表格「所属项目 → 设置」中随时多选改绑项目（毫秒级生效）。
2. 待 8 个阶段进度条全部变绿后，点击任意文件名进入 **「五栏对照看板」**：点击任意解析块、文档树节点或切片即可联动核对原文件对应位置；开启右上角 **「只看待检查」** 可快速排查未覆盖内容或对单张图片单独重跑视觉解析。

### 3. 交互式知识检索
进入顶部 **「知识检索」** 页面，选择项目范围与检索档位（推荐默认 `cascade` 档），输入自然语言问题或精确型号/指标词。结果卡片会直接展示混合通道得分、自动高亮的命中表格行号、跳转五栏看板的深链接，以及供 Agent 使用的组装上下文预览。

### 4. 接入 Cursor / Claude Code 等本地 AI Agent（MCP + Skill）

将以下配置加入客户端的 MCP 配置文件（如项目根目录 `.cursor/mcp.json`）：

**macOS / Linux 示例：**
```json
{
  "mcpServers": {
    "reducio-rag": {
      "command": "/Users/<你的用户名>/Library/Application Support/Reducio-rag/venv/bin/python",
      "args": ["-m", "reducio.mcp_server"],
      "cwd": "/绝对路径/Reducio-rag/backend",
      "env": {
        "REDUCIO_KB_ROOT": "/绝对路径/Reducio-rag/kb",
        "REDUCIO_API_URL": "http://127.0.0.1:8077"
      }
    }
  }
}
```
> Linux 默认虚拟环境 Python 路径为 `~/.local/share/reducio-rag/venv/bin/python`。

**Windows 示例：**
```json
{
  "mcpServers": {
    "reducio-rag": {
      "command": "C:\\Users\\<你的用户名>\\AppData\\Local\\Reducio-rag\\venv\\Scripts\\python.exe",
      "args": ["-m", "reducio.mcp_server"],
      "cwd": "C:\\绝对路径\\Reducio-rag\\backend",
      "env": {
        "REDUCIO_KB_ROOT": "C:\\绝对路径\\Reducio-rag\\kb",
        "REDUCIO_API_URL": "http://127.0.0.1:8077"
      }
    }
  }
}
```

**推荐搭配技能规程**：将仓库内的 [`skill/reducio-kb-search/SKILL.md`](skill/reducio-kb-search/SKILL.md) 复制到你的 Agent Skills 目录（如 `.cursor/skills/reducio-kb-search/SKILL.md`）。即使你没有打开网页端 `8077` 服务，MCP Server 也会自动回退为进程内直读本地索引库，实现零感知随问随查。

---

## 常见问题（FAQ 与故障排查）

| 现象或报错 | 原因说明与一键解决方式 |
|---|---|
| **提示不支持 Intel Mac 或 Alpine Linux** | 底层解析依赖 `docvortex` 官方仅发布 `macosx_14_0_arm64`、`manylinux_2_28`（`x86_64/aarch64`）与 `win_amd64/arm64` 预编译包。请使用 Apple Silicon Mac、Ubuntu 20.04+/Debian 11+/Rocky 8+ 或 64 位 Windows 10/11。 |
| **首次启动或首次检索时等待较久** | 首次启动需创建虚拟环境并自动从 Hugging Face 下载约 600 MB 的本地 8-bit 检索/OCR 模型（仅首次下载一次，后续秒起）。网络受限时可配置 `HF_ENDPOINT=https://hf-mirror.com` 与 `PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple` 后重跑。 |
| **页面顶部出现黄色横幅提示未找到 LibreOffice** | 这**不会影响** `.docx / .pptx / .xlsx / .pdf / .md / .csv` 的解析、切分与检索，仅影响网页端五栏看板左侧的 Office 原文件分页预览及 `.doc / .ppt / .xls` 老格式转换。按上文命令安装 LibreOffice 后重启即可消除。 |
| **提示端口 `8077` 已被占用** | 若本机已启动过实例，直接访问 `http://127.0.0.1:8077` 即可；若被其他程序占用，可指定新端口启动：`REDUCIO_PORT=8078 ./start.sh`（Windows：`$env:REDUCIO_PORT=8078; .\start.ps1`）。 |
| **macOS 双击 `Reducio-rag.command` 提示无法打开，或扫描目录无权限** | 首次下载脚本被系统隔离属性拦截时，在终端执行 `xattr -dr com.apple.quarantine .`；扫描受保护文件夹无权限时，在「系统设置 › 隐私与安全性 › 文件与文件夹」中允许终端访问。 |
| **项目放在桌面/文稿目录提示 iCloud / OneDrive 同步警告** | 知识库目录 `kb/` 会高频读写索引与缓存文件，建议通过环境变量将数据目录指向非云盘同步位置：`REDUCIO_KB_ROOT=~/Reducio-kb ./start.sh`。 |
| **依赖环境损坏或想彻底干净卸载** | 重装依赖执行 `./start.sh --reinstall`（Windows：`.\start.ps1 -Reinstall`）。彻底卸载只需删除本仓库目录、`REDUCIO_HOME` 目录（见下方说明）及 `~/.mineru` 即可，不向系统全局 Python 写入任何污染文件。 |

- 遇到本文未覆盖的 Bug 或有新格式/新特性建议？请查阅 [`CONTRIBUTING.md`](CONTRIBUTING.md) 提交 Issue 或 Pull Request。
- 发现潜在安全问题？请勿公开创建 Issue，请按 [`SECURITY.md`](SECURITY.md) 指引私下联系维护者。
- 了解本系统参考的开源项目与顶会论文理论依据，请参阅 [`CITATION.cff`](CITATION.cff)。

---

## 许可证

本仓库原创源代码基于 **[Apache License 2.0](LICENSE)** 开源发布。

- 系统运行期通过标准包管理或命令行调用的第三方开源组件（包括但不限于 `MinerU`、`DocVortex`、`FastAPI`、`ONNX Runtime`、`pypdfium2`、`BAAI/bge-m3` 及可选外部工具 `LibreOffice`）均归属各自原作者所有并遵循其对应许可证条款，完整致谢与学术引用列表见 [`CITATION.cff`](CITATION.cff)。
- 请注意：本地运行生成的 `kb/` 目录（特别是包含模型密钥的 `kb/config/llm.json` 与你的私有文档）已在 `.gitignore` 中默认排除，分发或二次开源时请勿将个人 `kb/` 数据提交至公开仓库。

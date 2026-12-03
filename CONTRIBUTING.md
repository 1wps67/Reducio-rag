# 贡献指南（Contributing to Reducio-rag）

感谢你关注并参与 **Reducio-rag** 的建设！本仓库致力于长期打造一个**白盒可溯源、纯 CPU 毫秒级响应、跨平台开箱即用**的办公文档知识库引擎。为了保持代码库整洁可靠，提交 Issue 或 Pull Request 前请阅读以下约定。

---

## 一、如何提交高质量 Issue

> **安全漏洞提醒**：如发现路径穿越、未授权读取、命令注入或密钥泄露等安全问题，**切勿提交公开 Issue**，请按照 [`SECURITY.md`](SECURITY.md) 指引私密发送邮件至 `liwanpeng1997@foxmail.com`。

### 1. 报告 Bug（缺陷反馈）
提报 Bug 时请尽量附上以下 4 项信息，以便快速复现与定位：
1. **运行环境**：操作系统版本与芯片架构（例如 `macOS 15.2 arm64`、`Ubuntu 24.04 x86_64`、`Windows 11 24H2 x64`），可直接贴出执行 `./start.sh --check`（Windows：`.\start.ps1 -Check`）或访问 `http://127.0.0.1:8077/api/kb/health` 的输出。
2. **触发阶段**：如果与文档入库相关，请指明卡在或出错于八个阶段中的哪一环（`保存原文件 / 多通道解析 / 原生库补充 / 统一文档树 / 完整度门控 / 视觉补充 / 结构切分 / 构建索引`），或在**五栏对照看板**的哪一栏观察到数据缺失。
3. **最小脱敏复现样本**：强烈建议附带一份**去除敏感商业信息**的最小复现文件（如 1 页复杂表格 `.docx` / `.xlsx` / `.pdf` / `.md`）。**请勿在公开 Issue 中上传含公司机密或个人隐私的原文件。**
4. **终端报错栈**：贴出后端控制台输出的完整异常堆栈或前端浏览器 Console 报错信息。

### 2. 提出新特性或改进建议（Feature Request）
- 请先说明**具体痛点场景**（例如：“某类财报合并单元格表头有 3 行，当前切分只识别了第 1 行”），再描述期望行为；
- 本项目的核心设计克制原则是 **“零外部重型数据库服务、纯 CPU 可流畅运行、每一步可核验”**——引入必须依赖 GPU 或外部常驻中间件（如 Redis / Elasticsearch）的改动通常不会被合入主干，但非常欢迎以可选插件或独立脚本形式讨论。

---

## 二、分支约定与提交规范

### 1. 分支命名约定
所有开发请从最新 `main` 分支拉出独立工作分支，命名格式如下：
- `feat/<模块或简述>`：新增功能（例如 `feat/epub-adapter`、`feat/sql-table-agent`）
- `fix/<问题简述或issue号>`：缺陷修复（例如 `fix/xlsx-merged-header-12`）
- `platform/<os>-<简述>`：跨平台兼容优化（例如 `platform/win-soffice-path`）
- `perf/<简述>`：索引或检索性能优化（例如 `perf/csr-bm25f-batch`）
- `docs/<简述>` / `test/<简述>`：文档修订或补充回归测试

### 2. Commit Message 规范
推荐使用简洁清晰的语义化前缀（中文或英文均可，但同一 PR 内保持一致）：
- `feat(core): 支持三行嵌套合并表头展开`
- `fix(retrieval): 修复空项目分区下 BM25F 除零边界`
- `platform(windows): 兼容 Program Files (x86) 下 LibreOffice 探测`
- `docs(readme): 补充 Linux 无桌面环境启动参数说明`

---

## 三、开发环境搭建

```bash
# 1. 先执行一次启动检查或初始化以准备 Python 3.12 虚拟环境（Windows 执行 .\start.ps1 -Check）
./start.sh --check

# 2. 安装开发与测试依赖（pytest, httpx）
# macOS 默认 VENV="$HOME/Library/Application Support/Reducio-rag/venv"
# Linux 默认 VENV="${XDG_DATA_HOME:-$HOME/.local/share}/reducio-rag/venv"
uv pip install -p "$VENV/bin/python" -e "backend[dev]"

# 3. 启动后端热重载开发服务
cd backend
REDUCIO_KB_ROOT=../kb "$VENV/bin/python" -m uvicorn reducio.main:app --reload --port 8077

# 4. 另开终端启动前端开发服务器（自动将 /api 代理至 127.0.0.1:8077）
cd frontend
npm install
npm run dev
```

---

## 四、代码风格与跨平台工程铁律

由于本系统坚持 **一套代码同时原生支持 macOS、Linux 与 Windows**，编写代码时必须遵守以下硬性工程规范（自动化测试中内置了 AST 静态扫描，违反将直接导致测试失败）：

### 1. Python 后端规范（`backend/reducio/`）
1. **显式 UTF-8 编码（强制）**：所有 `Path.read_text()`、`Path.write_text()`、文本模式 `.open()` 以及 `subprocess.run(..., text=True)` **必须显式传入 `encoding="utf-8"`**，严禁依赖系统默认 locale（中文 Windows 默认 `cp936/GBK` 会直接解码崩溃）。
2. **文件句柄与数据库连接即时释放（强制）**：严禁写裸 `open(path, "rb").read()`、`zipfile.ZipFile(z).extractall(...)` 或不调 `.close()` 的 `openpyxl.load_workbook` / `sqlite3.connect`。必须使用 `with` 上下文管理器或 `try ... finally: close()`，防止触发 Windows NTFS 排他文件锁（`PermissionError: [WinError 32]`）。
3. **跨平台路径格式**：业务逻辑一律使用 `pathlib.Path`；写入 `doctree.json`、`vlm_log.jsonl` 等持久化 JSON 的相对路径统一调用 `.as_posix()`，禁止把 Windows 反斜杠 `\` 写入元数据。
4. **纯 CPU 与零 PyTorch 强依赖**：`retrieval/models.py` 固定使用 `providers=["CPUExecutionProvider"]`；禁止在核心路径新增无保护的 `import torch`（Linux 与 Windows 环境默认不安装数 GB 的 PyTorch）。
5. **不静默吞错**：流水线任一阶段异常必须记录到 `registry` 的对应 `stage` 错误信息或 `warnings` 列表，严禁裸 `except Exception: pass` 掩盖解析遗漏。
6. **MCP 与 Skill 契约同步**：若修改了 `mcp_server.py` 或 `retrieval/agent_search.py` 的入参/返回格式，必须同步更新 [`skill/reducio-kb-search/SKILL.md`](skill/reducio-kb-search/SKILL.md)。

### 2. 前端规范（`frontend/src/`）
- 使用 TypeScript 严格类型定义（接口契约集中维护在 `frontend/src/api.ts`），保持零外部重型 UI 组件库依赖的轻量原生 CSS 架构；
- 若改动了 `frontend/src/` 源码，由于本仓库默认随仓附带开箱即用的预构建静态包 `frontend/dist/`，提交 PR 前请执行 `npm run lint && npm run build` 更新构建产物。

### 3. 严禁入库的内容
- 严禁提交任何本地运行期生成的 `kb/` 数据、`config/llm.json`、API Key、`.env`、`.DS_Store` 或含内部业务敏感词的测试样本。

---

## 五、测试要求（提交 PR 前必验证清单）

所有新增解析规则、切分逻辑、检索算子或 Bug 修复都必须在 `backend/tests/` 下补充对应的离线单元测试（测试须使用合成输入或 `FakeTriModalEmbedder`，**不依赖外网、不消耗真实 API Key、不调用本机重型外部进程**）。

提交 PR 前请确认以下两条命令全部零错误通过：

```bash
# 1. 运行后端全量单元、集成与跨平台 AST 合规测试（当前共 71 项测试）
cd backend && "$VENV/bin/python" -m pytest

# 2. 运行前端静态检查（oxlint + tsc）与生产打包校验
cd frontend && npm run lint && npm run build
```

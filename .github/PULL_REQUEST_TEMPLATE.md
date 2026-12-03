## 变更概述

<!-- 用 1~3 句话说明本 PR 解决了什么问题或新增了什么能力，关联 Issue 请写 Fixes #编号 -->

## 变更涉及模块

- [ ] `core/`（解析适配、DocTree、表格展开、结构切分）
- [ ] `retrieval/` & `mcp_server.py`（混合索引、重排、Agent 检索与 MCP）
- [ ] `pipeline.py` / `board.py` / `registry.py`（入库编排、血缘看板、多项目注册表）
- [ ] `frontend/`（Web 工作台界面与已同步更新的 `dist/`）
- [ ] 跨平台脚本或文档（`start.sh` / `start.ps1` / `README.md` / `SKILL.md`）

## 提交前自检清单

- [ ] 所有新增/修改的 Python 文本读写与 `subprocess.run(text=True)` 均已显式指定 `encoding="utf-8"`，打开的文件/数据库句柄均已显式关闭
- [ ] 已在本地通过全量后端回归测试：`cd backend && pytest`
- [ ] 若修改了前端源码，已通过静态检查并同步更新构建产物：`cd frontend && npm run lint && npm run build`
- [ ] 未包含任何本地 `kb/` 数据、真实 API Key 或敏感业务样本

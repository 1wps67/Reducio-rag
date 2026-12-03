#!/bin/bash
# 在 Finder 中双击即可启动 Reducio-rag（会打开一个“终端”窗口；关闭窗口即停止服务）
# 第一次双击如果提示“无法打开”，请右键 → 打开，或执行：xattr -d com.apple.quarantine Reducio-rag.command
cd "$(dirname "$0")" || exit 1
./start.sh "$@"
status=$?
if [ ${status} -ne 0 ]; then
  echo
  echo "启动失败（退出码 ${status}）。按回车键关闭窗口。"
  read -r _
fi

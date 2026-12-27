#!/usr/bin/env bash
# session 结束（或评完分、写完卡）时提交学习记录。规则见 AGENTS.md「Session End」。
#   bash tools/save-session.sh "B1: 检查题评分" state/mastery.md sessions/2026-12-27-xxx.md ...
# 只提交列出的文件（删除的文件也可以列），别的改动原样留在工作区。提交后直接推送到 origin/main（仓库是公开的）。
set -euo pipefail
cd "$(dirname "$0")/.."

if [ $# -lt 2 ]; then
  echo "用法：bash tools/save-session.sh \"<节点或主题>: <做了什么>\" <文件> [更多文件]" >&2
  exit 2
fi
msg="$1"; shift

for f in "$@"; do
  case "$f" in
    .|./|*/) echo "请逐个列文件，不要给目录：$f" >&2; exit 2 ;;
    .env|*/.env|*.pem|*.key|*credentials*) echo "疑似密钥文件，拒绝提交：$f" >&2; exit 2 ;;
  esac
  if [ -d "$f" ]; then echo "请逐个列文件，不要给目录：$f" >&2; exit 2; fi
done

python3 tools/sync_state.py --check || { echo "先处理上面的问题（通常运行 python3 tools/sync_state.py 即可），再提交" >&2; exit 1; }

# 先确认每个路径都有效，再动暂存区；已经 git rm / git mv 掉的旧文件只在 HEAD 里，不需要 add
for f in "$@"; do
  if [ ! -e "$f" ] && ! git cat-file -e "HEAD:$f" 2>/dev/null; then echo "找不到文件：$f" >&2; exit 2; fi
done
for f in "$@"; do
  if [ -e "$f" ] || [ -n "$(git ls-files -- "$f")" ]; then git add -- "$f"; fi
done
if git diff --cached --quiet -- "$@"; then
  echo "列出的文件没有改动，不提交"
else
  # 仓库是公开的：新增内容里有疑似 API key / 私钥就停下
  if git diff --cached -- "$@" | grep -qE '^\+.*(sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|hf_[A-Za-z0-9]{30,}|AKIA[A-Z0-9]{16}|BEGIN [A-Z ]*PRIVATE KEY)'; then
    git reset -q -- "$@"
    echo "改动里有疑似密钥，未提交" >&2
    exit 1
  fi
  git commit -q -m "$msg" -- "$@"
  echo "已提交：$(git log --oneline -1)"
fi

# 推送；云主机先推过新提交时，先 rebase 再推一次
if [ "$(git branch --show-current)" != "main" ]; then
  echo "当前不在 main 分支，未推送" >&2
  exit 1
fi
if git push -q origin main 2>/dev/null || { git pull -q --rebase --autostash origin main && git push -q origin main; }; then
  echo "已推送：$(git log --oneline -1)"
else
  # 有冲突就撤回 rebase，工作区恢复原样，提交留在本地
  if [ -d "$(git rev-parse --git-path rebase-merge)" ] || [ -d "$(git rev-parse --git-path rebase-apply)" ]; then
    git rebase --abort
    echo "推送失败：和远端有冲突，已撤回合并，提交还在本地。需要手动解决：git pull --rebase --autostash origin main" >&2
  else
    echo "推送失败（多半是网络），提交还在本地。稍后运行：git push origin main" >&2
  fi
  exit 1
fi
rest="$(git status --short)"
if [ -n "$rest" ]; then echo "未提交的其他改动（确认不是本次 session 的）："; echo "$rest"; fi

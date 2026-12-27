#!/usr/bin/env python3
"""把成绩从唯一数据源同步到各处，避免手抄不一致。规则见 AGENTS.md「单一数据源」。

数据源（手写）：
  state/mastery.md         Mastery 列
  state/answer-history.csv 每题分数
  knowledge/**/<节点>-*.md 「我曾经答错的地方」的四要素记录
生成（不手改）：
  概念卡 frontmatter 的 mastery；MOC 概念卡表的 Mastery 列；
  state/mastery.md 的 Last Tested；state/mistakes.md（错题索引）

用法：python3 tools/sync_state.py          写入
      python3 tools/sync_state.py --check  只检查，不一致时退出码 1
"""
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIMS = ["correctness", "completeness", "historical_causality", "algorithmic_mechanism",
        "evidence_discipline", "transfer", "confidence_calibration"]
NODE = r"[A-DS]\d"


def nodes_of(concept):
    """'A2 …' → [A2]；'A4/A5 …' → [A4, A5]；'B1-B3 …' → [B1, B2, B3]；没有节点编号 → []。"""
    m = re.match(rf"({NODE})(?:([/-])({NODE}))?", concept)
    if not m:
        return []
    a, sep, b = m.groups()
    if not b:
        return [a]
    if sep == "/":
        return [a, b]
    return [f"{a[0]}{i}" for i in range(int(a[1]), int(b[1]) + 1)]


def read_scores(errors):
    last = {}
    with open(ROOT / "state/answer-history.csv", encoding="utf-8", newline="") as f:
        for n, row in enumerate(csv.DictReader(f), start=2):
            if None in row or None in row.values():
                errors.append(f"answer-history.csv 第 {n} 行列数不对（文字里的逗号要加引号）")
                continue
            for d in DIMS:
                if row[d].strip() not in {"", "0", "1", "2", "3", "4"}:
                    errors.append(f"answer-history.csv 第 {n} 行 {d} = {row[d]!r}，应为 0～4 或留空")
            for node in nodes_of(row["concept"]):
                last[node] = max(last.get(node, ""), row["date"])
    return last


def cells(line):
    return line.strip().strip("|").split("|")


def sync_mastery_md(text, last, errors):
    """返回（更新 Last Tested 后的文本，{节点: mastery}）。"""
    mastery, out = {}, []
    for line in text.splitlines():
        m = re.match(rf"\| ({NODE}) ", line)
        if m:
            c, node = cells(line), m.group(1)
            if len(c) != 5 or c[2].strip() not in {"0", "1", "2", "3", "4"}:
                errors.append(f"mastery.md 的 {node} 行格式不对")
            else:
                mastery[node] = c[2].strip()
                if node in last:
                    c[3] = f" {last[node]} "
                    line = "|" + "|".join(c) + "|"
        out.append(line)
    return "\n".join(out) + "\n", mastery


def sync_card(text, value):
    head, sep, body = text[4:].partition("\n---\n")
    head = re.sub(r"(?m)^mastery:[ \t]*\d*", f"mastery: {value}", head, count=1)
    return text[:4] + head + sep + body


def sync_moc(text, mastery):
    out = []
    for line in text.splitlines():
        m = re.match(rf"\| ({NODE}) +\| *\[\[", line)
        if m and m.group(1) in mastery:
            c = cells(line)
            if len(c) == 4:
                c[3] = re.sub(r"\S+", mastery[m.group(1)], c[3], count=1)
                line = "|" + "|".join(c) + "|"
        out.append(line)
    return "\n".join(out) + "\n"


def mistakes_of(card, node):
    m = re.search(r"(?ms)^## 我曾经答错的地方\n(.*?)(?=^## |\Z)", card.read_text(encoding="utf-8"))
    rows = []
    for part in re.split(r"(?m)^### ", m.group(1))[1:] if m else []:
        title, _, body = part.partition("\n")
        date, _, name = title.partition(" · ")
        done = re.findall(r"复测 (\d{4}-\d{2}-\d{2}) 通过", body)
        rows.append((date.strip(), node, name.strip().replace("|", "\\|"), done[-1] if done else "", card.stem))
    return rows


def main():
    check, errors, new = "--check" in sys.argv[1:], [], {}
    last = read_scores(errors)
    path = ROOT / "state/mastery.md"
    new[path], mastery = sync_mastery_md(path.read_text(encoding="utf-8"), last, errors)

    rows = []
    for d in sorted((ROOT / "knowledge").iterdir()):
        if not d.is_dir():
            continue
        moc = d / f"{d.name}.md"
        if moc.exists():
            new[moc] = sync_moc(moc.read_text(encoding="utf-8"), mastery)
        for card in sorted(d.glob("*.md")):
            m = re.match(rf"({NODE})-", card.name)
            if not m:
                continue
            node = m.group(1)
            if node not in mastery:
                errors.append(f"mastery.md 没有 {node}（{card.name}）")
                continue
            new[card] = sync_card(card.read_text(encoding="utf-8"), mastery[node])
            rows += mistakes_of(card, node)

    lines = ["# 错题索引", "",
             "由 `tools/sync_state.py` 从各概念卡「我曾经答错的地方」生成，不要手改。题目、原话、根因和正确答案都在卡里。", "",
             "| 日期 | 节点 | 题目 | 复测通过 | 概念卡 |", "|---|---|---|---|---|"]
    lines += [f"| {a} | {b} | {c} | {e or '—'} | [[{s}#我曾经答错的地方]] |" for a, b, c, e, s in sorted(rows)]
    new[ROOT / "state/mistakes.md"] = "\n".join(lines) + "\n"

    if errors:
        print("数据源有错，未写入：\n  " + "\n  ".join(errors))
        return 1
    stale = [p for p, t in new.items() if not p.exists() or p.read_text(encoding="utf-8") != t]
    for p in stale:
        print(("不一致：" if check else "已更新：") + str(p.relative_to(ROOT)))
        if not check:
            p.write_text(new[p], encoding="utf-8")
    if not stale:
        print("成绩记录一致")
    return 1 if check and stale else 0


if __name__ == "__main__":
    sys.exit(main())

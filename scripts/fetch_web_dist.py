#!/usr/bin/env python3
"""从 TS 版仓库拷贝 Vue 构建产物到 tests/fixtures/web_dist/（M4/T10-1）。

dist 本体不入库（.gitignore 覆盖；B3-5）。源缺失时非零退出并提示。

用法：::

    uv run python scripts/fetch_web_dist.py
    uv run python scripts/fetch_web_dist.py --source /path/to/delta-agent/packages/web/dist
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

_ROOT = Path(__file__).parents[1]
_DEFAULT_SOURCE = Path(
    os.environ.get("DELTA_TS_WEB_DIST", "~/work/project/delta-agent/packages/web/dist")
).expanduser()
_TARGET = _ROOT / "tests" / "fixtures" / "web_dist"


def main() -> int:
    parser = argparse.ArgumentParser(description="拷贝 TS 版 Vue dist 到测试 fixture 目录")
    parser.add_argument("--source", default=str(_DEFAULT_SOURCE), help="TS 版 dist 目录")
    args = parser.parse_args()
    source = Path(args.source).expanduser()
    if not (source / "index.html").is_file():
        print(
            f"错误：未在 {source} 找到 index.html（请先在 TS 版仓库构建 packages/web）",
            file=sys.stderr,
        )
        return 1
    _TARGET.mkdir(parents=True, exist_ok=True)
    # 清空旧 fixture（保留 .gitkeep），全量拷贝（含 .gz 预压缩）
    for entry in _TARGET.iterdir():
        if entry.name == ".gitkeep":
            continue
        if entry.is_dir():
            shutil.rmtree(entry)
        else:
            entry.unlink()
    shutil.copytree(source, _TARGET, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".gitkeep"))
    copied = sum(1 for _ in _TARGET.rglob("*") if _.is_file())
    print(f"已拷贝 {copied} 个文件 → {_TARGET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

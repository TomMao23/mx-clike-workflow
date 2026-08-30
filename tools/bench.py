# -*- coding: utf-8 -*-
"""官方评测脚本 auto_bench.py 的封装：三档模式 + 结果记录。

用法:
  python tools/bench.py --task task01_engram_hash --mode quick   # 正确性为主，秒级
  python tools/bench.py --task task01_engram_hash --mode fast    # 迭代期日常用
  python tools/bench.py --task task01_engram_hash --mode full    # 官方口径 200/500，提交前必跑
  python tools/bench.py --all --mode full                        # 三题全量评测

每次评测自动追加一行到 results/results.tsv，便于追踪每次改动的收益。
"""
import argparse
import datetime
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODES = {
    "quick": {"warmup": 3, "repeat": 10},      # 只验证正确性 + 粗略量级
    "fast": {"warmup": 20, "repeat": 100},     # 日常迭代
    "full": {"warmup": 200, "repeat": 500},    # 官方评测口径
}
TASKS = ["task01_engram_hash", "task02_indexer", "task03_norm_fn"]
RESULT_FILE = ROOT / "results" / "results.tsv"


def run_one(task: str, mode: str, note: str) -> bool:
    ref = ROOT / "tasks" / task / "reference.py"
    sol = ROOT / "tasks" / task / "solution.py"
    if not ref.is_file() or not sol.is_file():
        print(f"[SKIP] {task}: 缺少 reference.py 或 solution.py")
        return False
    cfg = MODES[mode]
    cmd = [
        sys.executable, str(ROOT / "tools" / "auto_bench.py"),
        "--v0_file", str(ref), "--v1_file", str(sol),
        "--warmup", str(cfg["warmup"]), "--repeat", str(cfg["repeat"]),
        "--full-traceback",
    ]
    print(f"\n===== {task} [{mode}: warmup={cfg['warmup']}, repeat={cfg['repeat']}] =====")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = (proc.stdout or "") + (proc.stderr or "")
    print(out.strip())

    m = re.search(r"PASS accuracy; v0=([\d.]+) ms, v1=([\d.]+) ms, speedup=([\d.]+)x", out)
    passed = proc.returncode == 0 and m is not None
    v0_ms = m.group(1) if m else ""
    v1_ms = m.group(2) if m else ""
    speedup = m.group(3) if m else ""
    _record(task, mode, cfg, passed, v0_ms, v1_ms, speedup, note)
    return passed


def _record(task, mode, cfg, passed, v0_ms, v1_ms, speedup, note):
    RESULT_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not RESULT_FILE.exists():
        RESULT_FILE.write_text(
            "timestamp\ttask\tmode\twarmup\trepeat\tpassed\tv0_ms\tv1_ms\tspeedup\tnote\n",
            encoding="utf-8",
        )
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    row = f"{ts}\t{task}\t{mode}\t{cfg['warmup']}\t{cfg['repeat']}\t{int(passed)}\t{v0_ms}\t{v1_ms}\t{speedup}\t{note}\n"
    with RESULT_FILE.open("a", encoding="utf-8") as f:
        f.write(row)
    if speedup:
        print(f"[已记录] {task} speedup={speedup}x -> {RESULT_FILE}")


def show_history(task=None):
    if not RESULT_FILE.exists():
        print("暂无评测记录")
        return
    lines = RESULT_FILE.read_text(encoding="utf-8").strip().splitlines()
    header = lines[0].split("\t")
    rows = [l.split("\t") for l in lines[1:]]
    if task:
        rows = [r for r in rows if r[1] == task]
    rows = rows[-20:]
    if not rows:
        print("暂无评测记录")
        return
    idx = [header.index(k) for k in ("timestamp", "task", "mode", "passed", "v0_ms", "v1_ms", "speedup", "note")]
    print("\t".join(k for k in ("timestamp", "task", "mode", "passed", "v0_ms", "v1_ms", "speedup", "note")))
    for r in rows:
        print("\t".join(r[i] for i in idx))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=TASKS)
    ap.add_argument("--all", action="store_true", help="评测全部三题")
    ap.add_argument("--mode", choices=list(MODES), default="fast")
    ap.add_argument("--note", default="", help="本次改动的备注，写入 results.tsv")
    ap.add_argument("--history", nargs="?", const="", default=None,
                    help="查看评测历史，可选指定 task 名")
    args = ap.parse_args()

    if args.history is not None:
        show_history(args.history or None)
        return 0

    tasks = TASKS if args.all else ([args.task] if args.task else [])
    if not tasks:
        ap.error("请指定 --task 或 --all")

    ok = True
    for t in tasks:
        ok = run_one(t, args.mode, args.note) and ok
    print("\n全部通过 ✔" if ok else "\n存在失败项，请检查上方日志")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

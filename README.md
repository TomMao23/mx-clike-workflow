# 沐曦 C500 Clike 赛道 — 运行/测试/评估工作流

团队名：Icarus -【赛道二】【沐曦】Clike优化赛道-UID：972500581 
面向【2026 KernelSwift 算子创新大赛 · 赛道二 · 沐曦 C500】的完整开发工作流。

## 1. 目录结构

```
mx-clike-workflow/
├── README.md                    # 本文件
├── tools/
│   ├── auto_bench.py            # 官方评测脚本（原样 vendored，勿改）
│   ├── env_check.py             # 环境自检（含 JIT 编译实测）
│   └── bench.py                 # 评测封装：quick/fast/full 三档 + 结果记录
├── tasks/
│   ├── task01_engram_hash/      # reference.py(基准) + solution.py(自定义kernel) + 开发迭代笔记NOTES.md
│   ├── task02_indexer/          # 同上
│   └── task03_norm_fn/          # 同上
├── scripts/
│   ├── setup.sh                 # 一键：装 ninja → 自检 → 三题链路验证
│   ├── bench_all.sh             # 提交前全量官方口径评测
│   └── sync_to_gpu.sh           # rsync 同步到实例（开发过程中未启用，忽略）
└── results/results.tsv          # 每次评测自动记录
```

## 2. 快速开始（在沐曦实例上）
开发环境：模力方舟沐曦曦云 C500 - 64 GB * 1
镜像选择：**PyTorch / 2.6.0 / Python 3.10 / maca 3.2.1.3**

```bash
# 环境自检
bash scripts/setup.sh        # 环境自检 + 三题链路冒烟
```

自检全部通过后，日常迭代循环：

```bash
# 1. 改 tasks/<task>/solution.py
# 2. 快速验证正确性（秒级）
python tools/bench.py --task task01_engram_hash --mode quick
# 3. 迭代期测速
python tools/bench.py --task task01_engram_hash --mode fast --note "加了shared memory缓存"
# 4. 提交前官方口径（200 warmup / 500 repeat，与评分一致）
python tools/bench.py --task task01_engram_hash --mode full
# 5. 查看历史
python tools/bench.py --history
```

## 3. 评测：环境配置文件 + 运行脚本 + 性能测试结果
```bash
# 环境自检 + 三题链路冒烟
bash scripts/setup.sh 
# 单题评测 官方口径 200/500
python tools/bench.py --task task01_engram_hash --mode full 
# 三题全量评测
python tools/bench.py --all --mode full                  
# 三题全量评测（bash）
bash ./scripts/bench_all.sh  
```
评测结果命令行输出可见，并且写入到 results/results.tsv  

## 4. 当前版本测试结果
task01 ~ 7.2x，task02 ~ 4.72x，task03 ~ 8.1x
4 组自测数据：

| task | 4 次 speedup 分布 | 相对波动 |
|------|-------------------|----------|
| task01 | 7.12x / 7.20x / 7.30x / 7.12x | ±1.5% |
| task02 | 4.73x / 4.72x / 4.69x / 4.74x | ±0.5% |
| task03 | 8.07x / 8.18x / 8.87x / 8.08x | ±5% |


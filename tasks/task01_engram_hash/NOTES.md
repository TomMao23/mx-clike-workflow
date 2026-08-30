# Task01 engram_hash — 优化笔记

## 算子语义（必须与参考逐位一致，torch.equal）
- 对每层 l、每个 token t：`h = XOR_i( int64(token_ids[t,i]) * multipliers[l,i] )`，
  在第 i=1,2 步分别对 `vocab_sizes[l,i-1,j]`（8 个表）取模，再加 `offsets`。
- 输出 [2, 4096, 16] int32。全部整数运算，顺序不可换结合律。
- 数据量 KB 级，参考实现是 Python 双重循环 + ~20 个小 kernel，纯 launch-bound。

## 当前实现（solution.py）
- 单 kernel：每线程一个 (l,t)，寄存器内完成乘/XOR/模/加偏移。
- 编译在 `__init__`（load_inline，不计时），forward 仅一次 launch。

## 进一步压榨方向
- [ ] `__restrict__` 已加；可试 `int` 网格换算替代 `/`、`%`（l,t 分解）。
- [ ] multipliers/vocab/offsets 是每层固定小表：可试 `__constant__` 或 shared memory 缓存。
- [ ] 线程块/网格形状调参（threads=128/256/512）。
- [ ] 若 KernelSwift 平台生成的 Clike 基线更快，对比其代码结构。

## 精度红线
- int64 乘法溢出? token<1e5, multiplier<1e5 → 积<1e10，XOR 后仍 < 2^63，安全。
- 取模对象均为正数，C 的 `%` 与 torch 结果一致。

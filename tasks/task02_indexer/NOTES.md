# Task02 Indexer — 优化笔记（压轴题，唯一有真实计算量的题）

## 算子语义
q = Wq·qr（256→16头×64维）→ RoPE → 与压缩 KV [8,650,64] 打分
→ relu × 头权重 → 沿 16 头求和 → 因果掩码 → topk=128（非法置 -1）。
打分张量 [8,2600,16,650] ≈ 432MB（bf16），是最大瓶颈。

## 参考实现瓶颈
1. einsum 物化 432MB 分数矩阵再逐 kernel 处理；
2. `relu_ * weights.unsqueeze(-1)` 再 sum(dim=2) 多次全量读写；
3. torch.topk 通用排序；
4. forward 里每次现算因果掩码（torch.arange/repeat/where）。

## 分阶段策略
- v1（先求对 + 提速）：
  - 掩码是常量（seqlen=2600, ratio=4, start_pos=0），__init__ 或首次 forward 时缓存；
    只许缓存与输入数值无关的常量，绝不能缓存输出。
  - 融合 kernel A：q 打分 + relu×weights + 16头寄存器内求和 → [8,2600,650] fp32，
    消灭 432MB 中间张量。q GEMM 可先调 torch.matmul（mcBLAS），热点是打分部分。
  - topk 先用 torch.topk 垫一版，再换自定义 kernel。
- v2（冲名次）：分数+topk 全融合（每行 650 元单 pass 阈值选择/分块 top-k 归并），
  wq_b/weights_proj 两个 GEMM 也评估是否值得手写（bf16，M=20800）。

## 结构红线（评测脚本约束）
- ModelNew 的 state_dict 键必须是 wq_b.weight、weights_proj.weight（load_state_dict 对齐）。
- 输出 int64 索引，torch.equal 逐位一致：topk 同分 tie-break 顺序要与 torch.topk 对齐，
  若有偏差先对比较小 k 验证。
- forward 无副作用：计时 500 次复用同一组输入，in-place 会累积错误。

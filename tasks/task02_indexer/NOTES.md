# Task02 Indexer — 优化笔记（压轴题，唯一有真实计算量的题）

## 最终方案（solution.py v2.1，full 口径 ~4.73x；v2 为 4.63x，v1.8 为 4.42x）

混合架构：torch mcBLAS 负责两个 GEMM 与打分 bmm（**由构造保证逐位一致**），
自定义 cucc kernel 负责 RoPE 与"epilogue+topk"融合：

1. `q = F.linear(qr, wq_b.weight)`（torch，[8,2600,1024] bf16，~150µs）
2. `rope_kernel`（自定义，uint4 向量化，~57µs；start_pos 以指针偏移传入，
   免去每轮 332KB 的 fc 切片拷贝）。
3. `w = F.linear(x, weights_proj.weight)`（torch，scale 融合进下游 kernel）
4. `p = torch.bmm(q4.view(B,S*H,D), kvpadT)`（torch，N=656，~664µs；
   **kv_cache 惰性补零 650→656 行**：前 650 列与 N=650/einsum 逐位一致（已验证），
   且 bmm 反而更快（699→664µs）、p 每 h 段 16B 对齐）
5. `st6_kernel`（自定义，~594µs，warp-per-row，block=256）：
   phase1 pair-load(4B) + **__hmul2 packed bf16 乘** + 整数 relu 掩码
   （hmul2 与 cvt 链逐位一致已验证，8.4M 样本唯一分歧是 +NaN）；
   phase2 **ballot 计数二分**（16 轮 × 12 个独立 ballot；计数=Σpopc(ballot_j)）；
   phase3 ballot 压实（gt 任意单射序；**eq 必须按 t 升序**，增量 eq 前缀）；
   phase4 **纯 smem bitonic**（ld-syncwarp-st 防竞态，128 元 2 元/lane）。
6. p/out 均为复用缓冲（每轮全量重算，仅免 435MB/21MB 分配开销）。

分段（full 口径 GPU 时间）：qGEMM 150 + rope 57 + wGEMM 62 + bmm 664 + topk 594
= 1528µs；auto_bench 端到端 ~1625µs（~100µs 为 harness 固定开销：per-call sync +
kernel 间隙 + python 提交 94µs）。

## 正确性硬约束（int64 索引 torch.equal 逐位比对）

- **fp32 近似不可行**：bf16 分数网格粗，实测 94% 行 topk 顺序被翻转 → 必须逐位复刻
  参考的 bf16 数值链（GEMM/bmm 调 torch，逐元素步骤按已验证的舍入语义复刻）。
- **topk 语义**：mbtopk 路径输出 = "converted-key 降序、同 key 索引升序"。
  packed key32=(key16<<16)|(~t) 降序完全等价（多 seed 全链路验证）。
  有效候选 key16 ≥ 0x0080 恒不为 0，packed==0 可作无效标记。
- ±0.0：真实分数中 -0.0 出现率为 0（sum 链只会产生 +0.0），无需特判。
- einsum==bmm、N=656 前 650 列==N=650、M-split bmm（out= 预分配）均逐位一致（已验证）。

## 本轮（v2）实测平台事实（C500 / MACA 3.2.1.10，都留了探针脚本）

- **shfl 延迟 ~350 cycle**（吞吐探针 54M/s@2warp），ballot 快 ~1.45x 且 12 个/轮
  相互独立可流水 → 蝶形计数改 ballot 计数是 phase2 提速主因（140→84µs）。
- **标量寄存器（ST）是 occupancy 瓶颈**：占用率 ≈ min(2048/MT, 800/ST) warp/PEU。
  phase1 单独编译 46 ST（17 warp）跑 315µs；融进完整 kernel 70 ST（11 warp）跑
  395µs。`__launch_bounds__(256,N)` 的 minBlocks 提示与
  `-metaxgpu-new-streg-abi` 都压不动 ST。**消融测 phase 时注意：早退代码之后的
  死代码仍占寄存器，消融数字被污染。**
- **双流并发是负收益**：bmm+topk 分块双流 1522µs vs 串行 1262µs；rope∥wGEMM
  162→156µs（几乎为零）。C500 上两个重 kernel 并发不重叠，互相拖慢。
- **向 kernelA 写 27MB key16 竟 +189µs**（143GB/s，疑似跨行部分 cacheline 写
  RMW），使"phase1 单独成 kernel + key16 中间缓冲"的拆分方案（S1）总 860µs
  债台高筑，判死。
- 因果 N 截断的 bmm（kv[:, :tmax]）**逐位不一致**（mcBLAS 换 kernel 换累加结构）；
  M-split 一致但无收益。N=656 比 650 快且一致（tile 量化副作用）。
- 2 行/warp（32 lane/行）、uint4 phase1（16 slot）、4-ary 二分打包计数、
  u64 打包 shfl bitonic：**全部因寄存器（be[] 数组）或每轮比较数上升而变慢**，
  只有 blk512→256、ballot 计数、smem bitonic、hmul2 四项是正收益。
- 纯 smem bitonic 与 u64-shfl bitonic 打平（~77-83µs）；28 级排序网络是下限。
- torch copy 实测带宽 ~1005GB/s（r+w）；本 kernel 因果读 891GB/s（216MB/242µs）。

## v2.1（full 口径 ~4.73x，topk kernel 594→557µs）

- phase1：32-bit u32 寻址 + 深度1双缓冲预取（h+1 的 6 个 load 与 h 计算重叠）。
- phase2：位平面 ballot —— lane 本地计数 lc∈[0,12]，再按 lc 的 4 个 bit 各一次
  ballot 加权求和；每轮 12 ballot → 4 ballot（c_gt 收尾同理）。
- 结论性排雷（round20-29，探针在 scratch/）：
  - **staticMaxWarps/PEU = 8 是架构硬顶**（空 kernel 也是 8；block 64/128/256 均同）。
    v2 报告的 "ST 瓶颈 800/ST→11 warps" 是理论换算而非实测上限——**减寄存器无法
    提升占用率**，此方向判死。`-resource-usage` 编译开关可直接读 MT/ST。
  - phase 分解（早退消融，block128）：phase1=307 / phase2=107 / phase3=49 /
    phase4+写回=91µs。纯读带宽 1166GB/s（437MB 连续），phase1 因果读仅
    ~703GB/s——MLP 受限（8 warps×6 load×256B≈786KB 在飞 < 带宽×延迟所需 ~1.2MB），
    但加深预取(uint2/深2/unroll4)皆因寄存器压力反而变慢。
  - uint2 宽载需配套 quad 版 phase3：quad 内 eq 按 (lane,i) 字典序，
    **eqBelow 必须逐 ballot 求和（Σpopc(be_i&lt)），OR 后 popc 会把同 lane 多个
    eq 算一次 → 写入冲突 + 空洞槽（非确定性坏行）**。修复后逐位一致但无收益，判死。
  - 每 warp 2 行交叠（R2）：735µs 负收益，判死。
  - bmm 因果 N 分块：bit-一致性依赖 (M,N) 组合不可控，且小 N bmm 慢 3 倍
    （3-chunk 1544µs vs 全量 669µs），判死。
  - constexpr 模板化 shape 反而 +11 寄存器变慢；prefetch 深度2/unroll4 均负收益。

## 攻坚未果的方向（存档，避免重复踩坑）

- mcBLAS 累加结构盲配（wmma/FFMA 各阶）：见 v1.8 笔记，全部 ~6-8e-5 失配。
  自定义 GEMM 消灭 432MB p 张量的路（潜在 2.5x）仍被 bit-exact 封死。
- L2 驻留分块管线（bmm chunk→topk chunk 交替）：需要 ~176 次 launch，无 CUDA
  graph 时 launch 开销吞掉收益；而双流版本已实测负收益，此路优先级降低。
- GEMM（150/62µs）只能原样调用 torch（同 shape 同 kernel 才保 bits）。
- 若将来拿到 mcBLASLt epilogue 或 graph 可靠支持，可重启分块融合方向。

## 平台备忘（本题新增）

- `__reduce_add_sync` 在 64-lane warp 上结果错误，不可用；`__shfl_*_sync`/
  `__ballot_sync` 用 64-bit 掩码正常。
- `__float2bfloat162_rn(float)` 是**单参广播**（无双参版本）。
- bf16×bf16→bf16 的 `__hmul2` == RNE(fp32 积)，与 torch 逐元素 bf16 乘逐位一致。
- 整数 relu 掩码：`u &= ~(((u & 0x80008000u) >> 15) * 0xFFFFu)`。
- smem 原子加在 64 lane 集中写少数 bin 时严重串行。
- quick 模式（repeat=10）噪声 ±10%，比较用 fast/full；full 口径方差 ~±0.5%。

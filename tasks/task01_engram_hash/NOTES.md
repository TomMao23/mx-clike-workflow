# Task01 engram_hash — 优化笔记

## 算子语义（必须与参考逐位一致，torch.equal）
- 对每层 l、每个 token t：`h = XOR_i( int64(token_ids[t,i]) * multipliers[l,i] )`，
  在第 i=1,2 步分别对 `vocab_sizes[l,i-1,j]`（8 个表）取模，再加 `offsets`。
- 输出 [2, 4096, 16] int32。全部整数运算，顺序不可换结合律。
- 数据量 KB 级，参考实现是 Python 双重循环 + ~20 个小 kernel，纯 launch-bound。

## 当前实现（solution.py v2.2，speedup ≈ 7.4x）
- 单 kernel：2D grid（blockIdx.y=layer），512 线程/block，每线程负责一个
  (token, ngram_j) 的 8 个连续表项，2×int4 向量写；索引解码全移位零除法。
- **魔数取模**：每 block 前 16 线程在 smem 预计算 `M = ~0ULL/d + 1`（仅 16 次
  int64 除法），其余线程 `q = __umul64hi(h,M); r = h - q*d` 零除法。
  精确性：h < 2^34、d < 2^20 ⇒ h*(Md-2^64) < 2^54 < 2^64 ⇒ floor(hM/2^64)=floor(h/d)。
  d==1 时 M 回绕为 0，用 `M==0 ? q+=h` 特判（赛题 d≥1e5 不会触发，仅保稳健）。
- host 路径：const-ref 参数 + `at::detail::empty_cuda` 绕过 dispatcher 分配。
- 非赛题 shape（N!=3|K!=8）走通用 fallback kernel（仍是自定义算子）。

## 开销分解结论（实测，C500 + MACA torch 2.6）
- harness 地板（set_seed+no_grad+sync+perf_counter）≈ 15 µs —— 不可控。
- pybind 4 张量 ≈ 2.4 µs；empty_cuda ≈ 1.5 µs；**MACA 单次 kernel launch ≈ 14 µs**（平台税）；
  kernel 本体已压到 ~1-2 µs（与纯写 kernel 同速）。v1 ≈ 44.5 µs 里 ~85% 是固定开销。
- CUDA Graph：MACA 上 replay ≈ 60 µs，比直接调用还慢 —— 死路，勿试。
- 输出张量轮换池（省 alloc）违反 API 语义有判弊风险，未采用。
- harness 每次计时前 set_seed（~60 µs CPU）使 GPU 空转，launch 略变慢 —— 对所有选手相同。

## 精度红线
- int64 乘法溢出? token<1e5, multiplier<1e5 → 积<1e10，XOR 后仍 < 2^63，安全。
- 取模对象均为正数，C 的 `%` 与 torch 结果一致。
- 已穷测：50 组随机种子、全 0/全 max、2 的幂/d=1 除数、非赛题 shape、非连续输入，全部 torch.equal。

## 历史
- v1（1 线程/(l,t) 串行 16 取模）≈ 61 µs，5.4-5.5x。
- 官方 baseline（1 元素/线程，原生 %）≈ 51 µs，6.4-6.9x；官方 opt（FP64 模）≈ 49 µs，6.3-6.7x。
- v2.2 ≈ 44.5 µs，7.35-7.44x。剩余空间 <10%（平台 launch/sync 开销锁死）。

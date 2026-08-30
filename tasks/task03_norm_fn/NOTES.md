# Task03 norm_fn — 优化笔记

## 算子语义（按实际输入形状）
- residual [1,13,4,1280] bf16 → flatten → [1,13,5120] fp32
- mhc_fn [24,5120] fp32（评测时 norm_weight=None）
- mixes[i,j] = dot(residual[i,:], mhc_fn[j,:])  (13×24 个点积，k=5120)
- scale[i] = rsqrt( sum(residual[i,:]^2)/5120 + eps )
- out[1,13,24] = mixes * scale（再沿 b=1 维求和，恒等）
- 总计算量 ~3.2 MFLOP，KB 级数据 → 纯 launch-bound，单 kernel 通吃。

## 参考实现瓶颈
flatten/.float() 物化 + einsum(bmm 路径) + square/sum/rsqrt 多个小 kernel + TF32 开关切换。

## 目标实现
单 kernel：grid = 13（或 13×24），块内加载 residual 行（5120 fp32 = 20KB，
可驻 shared memory），24 个 fn 行点积 + sqrsum 用 warp 归约，一次写出。
- residual 是 bf16 输入：kernel 内直接读 bf16 转 fp32，省掉 .float() 物化
  （MACA C++ 用 maca_bfloat16 或按 uint16 读入后位移转换）。
- 容差 atol/rtol=1e-2，允许重排归约顺序。
- 注意保持 forward 无副作用、模块级无运行时语句。

## 反作弊提醒
不能把 einsum 换成 torch.matmul 就算完事——热点必须是自定义 kernel。

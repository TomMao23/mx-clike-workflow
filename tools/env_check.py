# -*- coding: utf-8 -*-
"""沐曦 C500 实例环境自检。

用法:  python tools/env_check.py

检查项:
  1. Python / torch / triton 版本（torch 必须带 +metax 后缀，否则 GPU 不可用）
  2. torch.cuda 可用性与设备信息（MXMACA 兼容 CUDA 命名空间）
  3. mxcc 编译器、mx-smi、ninja 是否就绪
  4. 实战编译一个微型 torch 扩展（load_inline）并跑通向量加法，
     验证 "Python -> 自定义 kernel" 全链路（比赛提交的核心机制）
"""
import os
import shutil
import subprocess
import sys

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, ok, detail))
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] {name}" + (f"  -- {detail}" if detail else ""))
    return ok


def main():
    print("=" * 60)
    print("沐曦 C500 算子开发环境自检")
    print("=" * 60)

    # 1. Python 版本（官方推荐 3.10）
    v = sys.version_info
    check("Python 版本", (v.major, v.minor) == (3, 10),
          f"当前 {v.major}.{v.minor}.{v.micro}，官方推荐 3.10")

    # 2. torch 版本与适配标识
    try:
        import torch
        ver = torch.__version__
        check("torch 可导入", True, ver)
        check("torch 为沐曦适配版", ("metax" in ver) or ("maca" in ver),
              f"{ver}（缺少 +metax/+maca 后缀说明被公版覆盖了，需重装官方镜像环境）")
    except Exception as exc:
        check("torch 可导入", False, str(exc))
        _summary()
        return 1

    # 3. CUDA 命名空间（MXMACA 下 torch.cuda 直接可用）
    ok = torch.cuda.is_available()
    check("torch.cuda.is_available()", ok)
    if ok:
        name = torch.cuda.get_device_name(0)
        check("设备识别", True, f"{torch.cuda.device_count()} x {name}")

    # 4. triton
    try:
        import triton
        check("triton 可导入", True, triton.__version__)
    except Exception as exc:
        check("triton 可导入", False, str(exc))

    # 5. 工具链
    mxcc = shutil.which("mxcc")
    check("mxcc 编译器", mxcc is not None, mxcc or "未找到（检查 /opt/maca/bin 是否在 PATH）")
    if mxcc:
        try:
            out = subprocess.run(["mxcc", "--version"], capture_output=True, text=True, timeout=30)
            first = (out.stdout or out.stderr).strip().splitlines()
            print("       mxcc 版本:", first[0] if first else "?")
        except Exception as exc:
            print("       mxcc --version 执行失败:", exc)
    check("mx-smi 监控工具", shutil.which("mx-smi") is not None)
    check("ninja（JIT 编译需要）", shutil.which("ninja") is not None,
          "缺失时: pip install ninja（不要动 torch）")
    check("MACA_PATH / /opt/maca",
          bool(os.environ.get("MACA_PATH")) or os.path.isdir("/opt/maca"),
          os.environ.get("MACA_PATH", "/opt/maca"))

    # 6. JIT 编译实战：微型向量加法扩展
    if ok:
        print("-" * 60)
        print("实战编译微型自定义算子（首次编译约 1-3 分钟，请耐心等待）...")
        try:
            from torch.utils.cpp_extension import load_inline
            ext = load_inline(
                name="mx_env_check_ext",
                cpp_sources="torch::Tensor vadd(torch::Tensor a, torch::Tensor b);",
                cuda_sources=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void vadd_kernel(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
torch::Tensor vadd(torch::Tensor a, torch::Tensor b) {
    auto c = torch::empty_like(a);
    int n = a.numel();
    vadd_kernel<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), n);
    return c;
}
""",
                functions=["vadd"],
                verbose=False,
            )
            a = torch.randn(100000, device="cuda")
            b = torch.randn(100000, device="cuda")
            c = ext.vadd(a, b)
            good = torch.allclose(c, a + b, atol=1e-5)
            check("自定义 kernel 编译+运行+精度", good)
        except Exception as exc:
            check("自定义 kernel 编译+运行", False, f"{type(exc).__name__}: {exc}")

    return _summary()


def _summary():
    print("=" * 60)
    failed = [r for r in RESULTS if not r[1]]
    if failed:
        print(f"自检完成：{len(failed)} 项未通过，请先解决再进入开发。")
        for name, _, detail in failed:
            print(f"  - {name}: {detail}")
        return 1
    print("自检全部通过，可以开始算子开发。运行: python tools/bench.py --task task01_engram_hash --mode quick")
    return 0


if __name__ == "__main__":
    sys.exit(main())

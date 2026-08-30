# -*- coding: utf-8 -*-
# Task01 engram_hash —— solution.py（v1，自定义算子实现）
#
# 实现方式：MXMACA C++（CUDA 语法，由沐曦 mxcc 编译）单 kernel 全融合，
# 通过 torch.utils.cpp_extension.load_inline 在 ModelNew.__init__ 中 JIT 编译
# （编译发生在初始化阶段，不计入 forward 计时；第二次起命中编译缓存）。
#
# 每个线程负责一个 (layer, token)：寄存器内完成 int64 乘、XOR 累积、
# 逐表取模与偏移加法，直接写出 [L, T, (N-1)*K] 的 int32 索引。
# 整数输出要求与参考实现逐位一致（torch.equal），因此严格保持
# int64 乘 -> XOR -> 取模 的运算顺序，不换结合律。
import torch
import torch.nn as nn

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

__global__ void engram_hash_kernel(
    const int* __restrict__ token_ids,        // [T, N]        int32
    const long long* __restrict__ multipliers,// [L, N]        int64
    const int* __restrict__ vocab_sizes,      // [L, N-1, K]   int32
    const int* __restrict__ offsets,          // [L, (N-1)*K]  int32
    int* __restrict__ out,                    // [L, T, (N-1)*K] int32
    int T, int N, int L, int K)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L * T) return;
    int l = idx / T;
    int t = idx - l * T;
    int out_cols = (N - 1) * K;

    long long h = 0;
    const int* tok_row = token_ids + (long long)t * N;
    const long long* mul_row = multipliers + (long long)l * N;

    for (int i = 0; i < N; ++i) {
        long long p = (long long)tok_row[i] * mul_row[i];
        h ^= p;
        if (i >= 1) {
            const int* v_base = vocab_sizes + ((long long)l * (N - 1) + (i - 1)) * K;
            const int* o_base = offsets + (long long)l * out_cols + (i - 1) * K;
            int* o_row = out + ((long long)l * T + t) * out_cols + (i - 1) * K;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j < K) {
                    long long v = (long long)v_base[j];
                    o_row[j] = (int)(h % v) + o_base[j];
                }
            }
        }
    }
}

torch::Tensor engram_hash(
    torch::Tensor ngram_token_ids,
    torch::Tensor multipliers,
    torch::Tensor vocab_sizes,
    torch::Tensor offsets)
{
    TORCH_CHECK(ngram_token_ids.is_cuda(), "ngram_token_ids must be on GPU");
    TORCH_CHECK(ngram_token_ids.scalar_type() == torch::kInt32, "token ids must be int32");
    TORCH_CHECK(multipliers.scalar_type() == torch::kInt64, "multipliers must be int64");

    const at::cuda::OptionalCUDAGuard device_guard(at::device_of(ngram_token_ids));

    auto ids = ngram_token_ids.contiguous();
    auto mul = multipliers.contiguous();
    auto voc = vocab_sizes.contiguous();
    auto off = offsets.contiguous();

    const int T = ids.size(0);
    const int N = ids.size(1);
    const int L = mul.size(0);
    const int K = voc.size(2);
    const int out_cols = (N - 1) * K;

    auto out = torch::empty({L, T, out_cols}, ids.options());

    const int total = L * T;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    engram_hash_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        ids.data_ptr<int>(),
        reinterpret_cast<long long*>(mul.data_ptr<int64_t>()),
        voc.data_ptr<int>(),
        off.data_ptr<int>(),
        out.data_ptr<int>(),
        T, N, L, K);
    return out;
}
"""

_CPP_SRC = (
    "torch::Tensor engram_hash(torch::Tensor ngram_token_ids, "
    "torch::Tensor multipliers, torch::Tensor vocab_sizes, torch::Tensor offsets);"
)


def _build_ext():
    from torch.utils.cpp_extension import load_inline
    return load_inline(
        name="engram_hash_maca_ext",
        cpp_sources=_CPP_SRC,
        cuda_sources=_CUDA_SRC,
        functions=["engram_hash"],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self._ext = _build_ext()

    def forward(
        self,
        ngram_token_ids: torch.Tensor,
        multipliers: torch.Tensor,
        vocab_sizes: torch.Tensor,
        offsets: torch.Tensor,
    ) -> torch.Tensor:
        return self._ext.engram_hash(ngram_token_ids, multipliers, vocab_sizes, offsets)


def make_offsets(vocab_sizes: torch.Tensor) -> torch.Tensor:
    num_ngram_layers = vocab_sizes.shape[0]
    offsets_list = []
    for layer_idx in range(num_ngram_layers):
        flat = vocab_sizes[layer_idx].view(-1)
        prefix = torch.cat([torch.zeros(1, dtype=torch.int32, device=flat.device), flat[:-1].cumsum(0, dtype=torch.int32)])
        offsets_list.append(prefix)
    return torch.stack(offsets_list, dim=0)


def get_inputs():
    num_tokens = 4096
    max_ngram_size = 3
    num_ngram_layers = 2
    num_embed_table_per_ngram = 8
    ngram_token_ids = torch.randint(0, 100000, (num_tokens, max_ngram_size), dtype=torch.int32)
    multipliers = torch.randint(0, 100000, (num_ngram_layers, max_ngram_size), dtype=torch.int64)
    vocab_sizes = torch.randint(100000, 1000000, (num_ngram_layers, max_ngram_size - 1, num_embed_table_per_ngram), dtype=torch.int32)
    offsets = make_offsets(vocab_sizes)
    return [ngram_token_ids, multipliers, vocab_sizes, offsets]


def get_init_inputs():
    return []

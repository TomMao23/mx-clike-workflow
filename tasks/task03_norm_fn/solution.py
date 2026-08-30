# -*- coding: utf-8 -*-
# Task03 norm_fn —— solution.py（v1）
#
# ⚠ 当前为【流水线验证占位版】：forward 仍是纯 PyTorch 逻辑，
#    仅用于验证评测链路（预期 speedup ≈ 1.0），不能直接提交
#    （纯 torch 内置算子违反反作弊规则）。
#    下一步：把整个计算压进一个 MXMACA C++ kernel，见本目录 NOTES.md。
import torch
import torch.nn as nn


class ModelNew(nn.Module):

    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(
        self,
        residual: torch.Tensor,
        mhc_fn: torch.Tensor,
        mhc_norm_weight: torch.Tensor | None,
        mhc_norm_eps: float,
    ) -> torch.Tensor:
        torch.backends.cuda.matmul.allow_tf32 = True
        if mhc_norm_weight is not None:
            mhc_fn = mhc_fn * mhc_norm_weight
        residual = residual.flatten(2, 3).float()
        assert mhc_fn.dtype == residual.dtype == torch.float
        mhc_mult = mhc_fn.shape[0]
        rms_group_size = mhc_fn.shape[-1]
        mixes = torch.einsum(
            'mbk,nbk->mbn',
            residual.view(-1, 1, rms_group_size),
            mhc_fn.view(mhc_mult, 1, rms_group_size),
        )
        sqrsum = residual.view(-1, 1, rms_group_size).square().sum(-1)
        mixes = (mixes * (sqrsum.unsqueeze(-1) / rms_group_size + mhc_norm_eps).rsqrt()).sum(-2)
        torch.backends.cuda.matmul.allow_tf32 = False
        return mixes.view(*residual.shape[:2], -1)


n1 = 13
mhc_mult = 4
hidden_size = 1280
generate_normw = False


def get_inputs():
    n0 = 1
    mhc_mult3 = mhc_mult * (2 + mhc_mult)
    residual = (
        torch.randn((n0, n1, mhc_mult, hidden_size), dtype=torch.float)
        .mul(1 + torch.arange(mhc_mult).mul(0.01).view(1, 1, -1, 1))
        .bfloat16()
    )
    fn = (
        torch.randn((mhc_mult3, mhc_mult, hidden_size), dtype=torch.float)
        * 1e-4
        * (1 + torch.arange(mhc_mult).mul(0.01).view(1, -1, 1))
    ).flatten(1, 2)
    return [residual, fn, None, 1e-6]


def get_init_inputs():
    return []

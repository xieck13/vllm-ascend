# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import torch
import torch.nn.functional as F
import torch_npu
from torch import nn
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)

from vllm_ascend.quantization.methods.wna16.w4a16_mxfp4 import unpack_uint8_to_fp4_return_float32
from vllm_ascend.quantization.nz import bf16_nz


class RoutedExperts(nn.Module):
    """Shard complete experts across TP ranks; routing inputs are replicated."""

    def __init__(self, config, layer):
        super().__init__()
        size = get_tensor_model_parallel_world_size()
        if config.n_routed_experts % size:
            raise ValueError("Expert count must be divisible by tensor parallel size")
        self.count = config.n_routed_experts // size
        self.first = get_tensor_model_parallel_rank() * self.count
        self.top_k = config.num_experts_per_tok
        self.factor = config.routed_scaling_factor
        self.limit = config.swiglu_limits[layer]
        hidden, width = config.hidden_size, config.moe_intermediate_size
        self.gate = nn.Linear(hidden, config.n_routed_experts, bias=False, dtype=torch.float32)
        self.router_bias = nn.Parameter(torch.empty(config.n_routed_experts, dtype=torch.float32))
        for name, n, k in (("gate_up", width * 2, hidden), ("down", hidden, width)):
            for suffix, divisor in (("weight", 2), ("weight_scale", 32)):
                storage = torch.empty(self.count, n, k // divisor, dtype=torch.uint8)
                self.register_parameter(name + "_" + suffix, nn.Parameter(storage, requires_grad=False))
        self.register_buffer("expert_ends", torch.arange(1, self.count + 1, dtype=torch.int32), persistent=False)

    def load_expert(self, proj, suffix, tensor):
        if tensor.dtype != torch.uint8:
            raise ValueError(f"Expected packed U8 {proj}.{suffix}, got {tensor.dtype}")
        name = ("down" if proj == "down_proj" else "gate_up") + "_" + suffix
        target = getattr(self, name).data
        if proj != "down_proj":
            target = target.chunk(2, dim=1)[proj == "up_proj"]
        source = tensor.narrow(0, self.first, self.count)
        if source.shape != target.shape:
            raise ValueError(f"{proj}.{suffix}: expected {target.shape}, got {source.shape}")
        target.copy_(source)
        return name

    def prepare(self):
        for name in ("gate_up", "down"):
            weight = getattr(self, name + "_weight")
            scale = getattr(self, name + "_weight_scale")
            # Use the image's W4A16 layout. CANN packs eight E2M1 values in
            # each storage word and keeps the E8M0 group scales separate.
            values = unpack_uint8_to_fp4_return_float32(weight.data).transpose(1, 2)
            weight.data = torch_npu.npu_convert_weight_to_int4pack(bf16_nz().cast(values)).contiguous()
            scale.data = scale.data.transpose(1, 2).contiguous()

    @staticmethod
    def grouped_mm(x, weight, scales, counts):
        return torch_npu.npu_grouped_matmul(
            x=[x],
            weight=[weight],
            antiquant_scale=[scales],
            group_list=counts,
            group_list_type=1,
            group_type=0,
            split_item=3,
            output_dtype=torch.bfloat16,
        )[0]

    def forward(self, x):
        scores = F.linear(x.float(), self.gate.weight).sigmoid()
        indices = (scores + self.router_bias).topk(self.top_k).indices
        weights = scores.gather(1, indices)
        weights = weights / weights.sum(1, keepdim=True) * self.factor
        flat = indices.flatten() - self.first
        slots = torch.where((flat >= 0) & (flat < self.count))[0]
        accum = torch.zeros_like(x, dtype=torch.float32)
        if slots.numel():
            local, order = flat[slots].int().sort()
            slots = slots[order]
            token_ids = slots // self.top_k
            ends = torch.searchsorted(local, self.expert_ends)
            counts = torch.diff(ends, prepend=ends.new_zeros(1)).long()
            gate, up = self.grouped_mm(x[token_ids], self.gate_up_weight, self.gate_up_weight_scale, counts).chunk(
                2, dim=-1
            )
            hidden = F.silu(gate.clamp(max=self.limit)) * up.clamp(-self.limit, self.limit)
            y = self.grouped_mm(hidden, self.down_weight, self.down_weight_scale, counts)
            accum.index_add_(0, token_ids, y.float() * weights.flatten()[slots, None])
        return tensor_model_parallel_all_reduce(accum).to(x.dtype)

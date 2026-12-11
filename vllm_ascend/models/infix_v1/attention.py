# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import math

import torch
import torch_npu
from vllm.config import get_current_vllm_config

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionBackendImpl
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import DEVICE_BUFFER_ALIGNMENT
from vllm_ascend.worker.v2.attn_utils import _allocate_int8_cache_tensor, _get_layer_kv_cache_specs


def allocate_infix_cache(kv_cache_config, device, kernel_block_sizes):
    # Ascend budgets per-layer buffers. Allocate each on its own so the full
    # and sliding layers can use their native widths and contiguous FIA views.
    # The scheduler's padded byte size does not change its block IDs.
    specs = _get_layer_kv_cache_specs(kv_cache_config)
    result = {}
    for group, block_size in zip(kv_cache_config.kv_cache_groups, kernel_block_sizes, strict=True):
        for name in group.layer_names:
            spec = specs[name]
            if spec.is_draft:
                # CANN FlashAttn requires FP32 sinks. Convert only after
                # the BF16 draft checkpoint has populated its parameters.
                impl = get_current_vllm_config().compilation_config.static_forward_context[name].impl
                if impl.sinks is not None:
                    impl.sinks = impl.sinks.float()
            count, remainder = divmod(spec.num_states, block_size)
            if remainder:
                raise ValueError(f"Cannot divide {spec.num_states} KV rows into blocks of {block_size}")
            shape = (kv_cache_config.num_blocks * count, block_size, spec.num_kv_heads)
            components = []
            for width in (spec.head_size, spec.head_size_v):
                num_bytes = math.prod(shape) * width * spec.dtype.itemsize
                # Ascend aligns the registration address when KV transfer is enabled.
                raw = _allocate_int8_cache_tensor(num_bytes, DEVICE_BUFFER_ALIGNMENT, device)
                components.append(raw.view(spec.dtype).view(*shape, width))
            result[name] = tuple(components)
    return result


def configure_draft_rope(vllm_config):
    if vllm_config.speculative_config is None:
        return
    from vllm_ascend.ops import rotary_embedding as rope

    # InfiX computes its partial RoPE locally. The shared buffers belong to the drafter.
    draft = vllm_config.speculative_config.draft_model_config.hf_config
    rotary_dim = int(draft.head_dim * getattr(draft, "partial_rotary_factor", 1))
    shape = (1, vllm_config.scheduler_config.max_num_batched_tokens, 1, rotary_dim)
    rope._cos = torch.ones(shape, dtype=vllm_config.model_config.dtype, device="npu")
    rope._sin = torch.zeros_like(rope._cos)


class InfixAttentionImpl(AscendAttentionBackendImpl):
    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output=None, **kwargs):
        if attn_metadata is None or not attn_metadata.num_actual_tokens:
            return output.zero_()
        n = attn_metadata.num_actual_tokens
        kc, vc = kv_cache
        if self.use_bnsd_kv_cache:
            raise ValueError("InfiX paged attention requires block/token/head/dimension KV layout")
        # Slot zero belongs to vLLM's reserved null block. Padding and skipped
        # sliding-window positions can have negative slot IDs.
        slots = attn_metadata.slot_mapping[:n].clamp_min(0).long()
        kc.flatten(0, 1).index_copy_(0, slots, key[:n])
        vc.flatten(0, 1).index_copy_(0, slots, value[:n])
        q_lens = attn_metadata.actual_seq_lengths_q
        out, _ = torch_npu.npu_fused_infer_attention_score_v2(
            query[:n],
            kc.flatten(2),
            vc.flatten(2),
            input_layout="TND",
            num_query_heads=self.num_heads,
            num_key_value_heads=self.num_kv_heads,
            softmax_scale=self.scale,
            learnable_sink=self.sinks,
            atten_mask=attn_metadata.attn_mask,
            sparse_mode=3 if self.sliding_window is None else 4,
            pre_tokens=2147483647 if self.sliding_window is None else self.sliding_window - 1,
            next_tokens=0,
            block_table=attn_metadata.block_tables[: len(q_lens)],
            block_size=kc.shape[1],
            actual_seq_qlen=q_lens,
            actual_seq_kvlen=attn_metadata.seq_lens_list,
        )
        output[:n].copy_(out)
        return output


class InfixAttentionBackend(AscendAttentionBackend):
    forward_includes_kv_cache_update = True

    @staticmethod
    def get_impl_cls():
        return InfixAttentionImpl

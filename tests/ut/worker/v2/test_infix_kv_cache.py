# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, SlidingWindowSpec

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import DEVICE_BUFFER_ALIGNMENT
from vllm_ascend.worker.v2 import attn_utils


def test_infix_memcache_buffers_preserve_full_and_sliding_widths(monkeypatch):
    model = SimpleNamespace(hf_text_config=SimpleNamespace(model_type="infix_v1"))
    config = SimpleNamespace(model_config=model, kv_transfer_config=object())
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    full = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    sliding = SlidingWindowSpec(
        block_size=128, num_kv_heads=2, head_size=192, head_size_v=128, dtype=torch.bfloat16, sliding_window=512
    )
    groups = [KVCacheGroupSpec(["full"], full), KVCacheGroupSpec(["sliding"], sliding)]
    cache = KVCacheConfig(num_blocks=3, kv_cache_tensors=[], kv_cache_groups=groups)

    buffers = attn_utils.allocate_kv_cache_main(cache, torch.device("cpu"), None, [128, 64])
    for name, key_shape, value_shape in (
        ("full", (3, 128, 1, 128), (3, 128, 1, 128)),
        ("sliding", (6, 64, 2, 192), (6, 64, 2, 128)),
    ):
        key, value = buffers[name]
        assert key.shape == key_shape
        assert value.shape == value_shape
        for tensor in (key, value):
            assert tensor.dtype == torch.bfloat16
            assert tensor.is_contiguous()
            assert tensor.data_ptr() % DEVICE_BUFFER_ALIGNMENT == 0

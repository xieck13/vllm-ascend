# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from copy import copy
from dataclasses import replace

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import (
    AscendStoreConnector as VendorStoreConnector,
)


class AscendStoreConnector(VendorStoreConnector):
    def __init__(self, vllm_config, role, kv_cache_config=None):
        # AscendStore uses a single head count to identify replicated TP ranks.
        # InfiX has 4 full-attention KV heads, but 8 sliding and 8 draft KV
        # heads. Separate keys by TP rank even for the replicated full heads.
        config = copy(vllm_config)
        config.model_config = copy(vllm_config.model_config)
        arch = config.model_config.model_arch_config
        config.model_config.model_arch_config = replace(
            arch, total_num_kv_heads=max(arch.total_num_kv_heads, config.parallel_config.tensor_parallel_size)
        )
        super().__init__(config, role, kv_cache_config)

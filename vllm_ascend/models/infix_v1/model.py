# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""InfiX-V1 MXFP4-g32 inference for vLLM 0.34 on Ascend 950DT."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from vllm.model_executor.model_loader.weight_utils import default_weight_loader, make_attention_sink
from vllm.model_executor.models.interfaces import EagleModelMixin, SupportsEagle3
from vllm.model_executor.models.utils import maybe_prefix

from .attention import InfixAttentionBackend, configure_draft_rope
from .experts import RoutedExperts


def swiglu(gate_up, limit):
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)


class DenseMLP(nn.Module):
    def __init__(self, hidden, width, limit, prefix):
        super().__init__()
        self.limit = limit
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden, [width, width], bias=False, prefix=prefix + ".gate_up_proj"
        )
        self.down_proj = RowParallelLinear(width, hidden, bias=False, prefix=prefix + ".down_proj")

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        out, _ = self.down_proj(swiglu(gate_up, self.limit))
        return out


class InfixAttention(nn.Module):
    def __init__(self, config, layer, cache_config, prefix):
        super().__init__()
        sliding = config.layer_types[layer] == "sliding_attention"
        head = config.swa_head_dim if sliding else config.head_dim
        heads = config.swa_num_attention_heads if sliding else config.num_attention_heads
        kv_heads = config.swa_num_key_value_heads if sliding else config.num_key_value_heads
        self.v_dim = config.swa_v_head_dim if sliding else config.v_head_dim
        tp = get_tensor_model_parallel_world_size()
        self.head, self.nq, self.nk = head, heads // tp, max(1, kv_heads // tp)
        # The Ascend 0.34 QKV layer allocates V with the K head width. InfiX
        # sliding layers have 192-wide K and 128-wide V with no KV replication.
        self.asymmetric = head != self.v_dim
        if self.asymmetric:
            if kv_heads % tp:
                raise ValueError("Asymmetric InfiX attention requires evenly sharded KV heads")
            self.qkv_proj = MergedColumnParallelLinear(
                config.hidden_size,
                [heads * head, kv_heads * head, kv_heads * self.v_dim],
                bias=False,
                prefix=prefix + ".qkv_proj",
            )
        else:
            self.qkv_proj = QKVParallelLinear(
                config.hidden_size,
                head,
                heads,
                kv_heads,
                bias=False,
                prefix=prefix + ".qkv_proj",
            )
        self.o_proj = RowParallelLinear(heads * self.v_dim, config.hidden_size, bias=False, prefix=prefix + ".o_proj")
        self.q_norm = RMSNorm(head, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(head, eps=config.rms_norm_eps)
        theta = config.swa_rope_theta if sliding else config.rope_theta
        fraction = config.swa_partial_rotary_factor if sliding else config.partial_rotary_factor
        self.rotary = int(head * fraction)
        self.register_buffer(
            "inv_freq", theta ** (-torch.arange(0, self.rotary, 2, dtype=torch.float32) / self.rotary), persistent=False
        )
        self.softmax_offset = make_attention_sink(self.nq, torch.bfloat16)
        self.attn = Attention(
            self.nq,
            head,
            head**-0.5,
            num_kv_heads=self.nk,
            head_size_v=self.v_dim,
            attn_backend=InfixAttentionBackend,
            cache_config=cache_config,
            sinks=self.softmax_offset,
            prefix=prefix + ".attn",
            per_layer_sliding_window=config.sliding_window if sliding else None,
        )

    def rotate(self, x, cos, sin):
        u, v = x[..., : self.rotary].float().chunk(2, dim=-1)
        return torch.cat(
            ((u * cos - v * sin).to(x.dtype), (v * cos + u * sin).to(x.dtype), x[..., self.rotary :]), dim=-1
        )

    def forward(self, positions, x):
        qkv, _ = self.qkv_proj(x)
        q, k, v = qkv.split([self.nq * self.head, self.nk * self.head, self.nk * self.v_dim], dim=-1)
        q = self.q_norm(q.reshape(-1, self.nq, self.head))
        k = self.k_norm(k.reshape(-1, self.nk, self.head))
        phase = positions.reshape(-1, 1, 1).float() * self.inv_freq
        cos, sin = phase.cos(), phase.sin()
        q = self.rotate(q, cos, sin)
        k = self.rotate(k, cos, sin)
        out = self.attn(q.flatten(1), k.flatten(1), v.contiguous())
        return self.o_proj(out)[0]


class DecoderLayer(nn.Module):
    def __init__(self, config, layer, cache_config, prefix):
        super().__init__()
        hidden = config.hidden_size
        self.input_layernorm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.self_attn = InfixAttention(config, layer, cache_config, prefix + ".self_attn")
        limit = config.swiglu_limits_shared[layer]
        self.is_moe = layer >= config.first_k_dense_replace
        if self.is_moe:
            self.share_expert = DenseMLP(
                hidden, config.shared_expert_intermediate_size, limit, prefix + ".share_expert"
            )
            self.moe = RoutedExperts(config, layer)
        else:
            self.mlp = DenseMLP(hidden, config.intermediate_size, limit, prefix + ".mlp")

    def forward(self, positions, x):
        x = x + self.self_attn(positions, self.input_layernorm(x))
        h = self.post_attention_layernorm(x)
        if self.is_moe:
            return x + (self.share_expert(h) + self.moe(h))
        return x + self.mlp(h)


class InfixBackbone(nn.Module, EagleModelMixin):
    start_layer = 0


class InfixV1ForCausalLM(nn.Module, SupportsEagle3):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.index_dir = Path(vllm_config.model_config.model)
        original = json.loads((self.index_dir / "config.json").read_text())
        quant = original.get("quantization_config", {})
        if (quant.get("quant_method"), quant.get("group_size")) != ("mxfp4", 32):
            raise ValueError("Expected an expert-only MXFP4-g32 InfiX checkpoint")
        self.config = config
        configure_draft_rope(vllm_config)
        self.model = InfixBackbone()
        self.model.config = config
        prefix = maybe_prefix(prefix, "model")
        hidden = config.hidden_size
        self.model.embed_tokens = VocabParallelEmbedding(config.vocab_size, hidden, prefix=prefix + ".embed_tokens")
        # vLLM treats a global sliding_window as the fallback for every layer.
        # Each InfiX layer supplies its own window above.
        vllm_config.cache_config.sliding_window = None
        self.model.layers = nn.ModuleList(
            DecoderLayer(config, i, vllm_config.cache_config, f"{prefix}.layers.{i}")
            for i in range(config.num_hidden_layers)
        )
        self.model.norm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.lm_head = ParallelLMHead(config.vocab_size, hidden, prefix="lm_head")
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def embed_input_ids(self, input_ids):
        return self.model.embed_tokens(input_ids)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        x = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        aux = []
        self.model._maybe_add_hidden_state(aux, 0, x, None)
        for layer_id, layer in enumerate(self.model.layers, 1):
            x = layer(positions, x)
            self.model._maybe_add_hidden_state(aux, layer_id, x, None)
        x = self.model.norm(x)
        return (x, aux) if aux else x

    def compute_logits(self, hidden_states):
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights):
        params = dict(self.named_parameters())
        loaded = set()
        seen = set()
        for name, tensor in weights:
            if name in seen:
                raise ValueError(f"Duplicate checkpoint tensor: {name}")
            seen.add(name)
            target = name
            shard = None
            suffix = name.split(".")[-2]
            if ".moe." in name and suffix in {"gate_proj", "up_proj", "down_proj"}:
                layer = self.model.layers[int(name.split(".")[2])].moe
                parameter = layer.load_expert(suffix, name.rsplit(".", 1)[1], tensor)
                loaded.add(name.split(".moe.")[0] + ".moe." + parameter)
                continue
            if suffix in {"q_proj", "k_proj", "v_proj"}:
                target = name.replace("." + suffix + ".", ".qkv_proj.")
                attention = self.model.layers[int(name.split(".")[2])].self_attn
                shard = "qkv".index(suffix[0]) if attention.asymmetric else suffix[0]
            elif suffix in {"gate_proj", "up_proj"}:
                target = name.replace("." + suffix + ".", ".gate_up_proj.")
                shard = 0 if suffix == "gate_proj" else 1
            param = params[target]
            loader = getattr(param, "weight_loader", default_weight_loader)
            if shard is None:
                loader(param, tensor)
            else:
                loader(param, tensor, shard)
            loaded.add(target)
        expected = set(json.loads((self.index_dir / "model.safetensors.index.json").read_text())["weight_map"])
        if seen != expected or loaded != set(params):
            raise ValueError(
                f"Incomplete InfiX load: missing tensors={expected - seen}, missing parameters={set(params) - loaded}"
            )
        for layer in self.model.layers:
            if layer.is_moe:
                layer.moe.prepare()
        return loaded

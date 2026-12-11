#!/usr/bin/env bash
# Run inside quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 on the 950DT host.
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /tmp
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GLOO_SOCKET_IFNAME=lo TP_SOCKET_IFNAME=lo VLLM_HOST_IP=127.0.0.1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export HCCL_CONNECT_TIMEOUT=180 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=600
tp=${TP_SIZE:-4}
export ASCEND_RT_VISIBLE_DEVICES=$(seq -s, 0 "$((tp - 1))")
memory_utilization=0.65
if [[ "$tp" == 4 ]]; then
    memory_utilization=0.85
fi
export VLLM_USE_V2_MODEL_RUNNER=1
spec=()
pool=()
if [[ "${MEMCACHE:-0}" == 1 ]]; then
    export PYTHONHASHSEED=0
    MMC_LOCAL_CONFIG_PATH=$(mktemp)
    export MMC_LOCAL_CONFIG_PATH
    sed "s/^ock\.mmc\.local_service\.world_size = .*/ock.mmc.local_service.world_size = $tp/" \
        /adapt/infix/memcache/local.conf > "$MMC_LOCAL_CONFIG_PATH"
    export LD_LIBRARY_PATH="/usr/local/python3.12.13/lib/python3.12/site-packages/memcache_hybrid/lib:$LD_LIBRARY_PATH"
    pool=(--no-disable-hybrid-kv-cache-manager --kv-transfer-config
        '{"kv_connector":"AscendStoreConnector","kv_connector_module_path":"vllm_ascend.models.infix_v1.memcache","kv_role":"kv_both","kv_load_failure_policy":"fail","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"18760","use_layerwise":false}}')
fi
if [[ "${DFLASH:-0}" == 1 ]]; then
    spec=(--no-enable-prefix-caching --speculative-config
        '{"method":"dflash","model":"/model/dflash","num_speculative_tokens":7,"draft_tensor_parallel_size":'"$tp"',"enforce_eager":true}')
fi
exec vllm serve /model --served-model-name infix-v1-preview \
    --host "${API_BIND_HOST:-127.0.0.1}" --port "${PORT:-18760}" --trust-remote-code \
    --tensor-parallel-size "$tp" --dtype bfloat16 --enforce-eager \
    --hf-overrides '{"quantization_config":null}' \
    --max-model-len "${MAX_MODEL_LEN:-262144}" --max-num-seqs 4 \
    --max-num-batched-tokens 1024 --gpu-memory-utilization "$memory_utilization" \
    --reasoning-parser deepseek_v4 --enable-auto-tool-choice --tool-call-parser deepseek_v4 \
    --default-chat-template-kwargs '{"enable_thinking":false}' \
    "${spec[@]}" "${pool[@]}"

#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
model=${MODEL_PATH:-/data/models/InfiX-V1-preview}
image=quay.io/ascend/vllm-ascend:v0.34.0rc1-a5
tp=${TP_SIZE:-4}
case "$tp" in
    4|8) ;;
    *) echo "TP_SIZE must be 4 or 8" >&2; exit 2 ;;
esac
devices=()
for ((i=0; i<tp; i++)); do
    devices+=(--device "/dev/davinci$i")
done
for device in /dev/davinci_manager /dev/hisi_hdc /dev/ummu /dev/uburma; do
    devices+=(--device "$device")
done
# Overlay the two fork checkouts on the pinned image, retaining its compiled extensions.
ascend_src=$(cd "$src/../.." && pwd)
vllm_src=${VLLM_SRC:-"$(dirname "$ascend_src")/vllm"}
overlays=()
for path in vllm_ascend/models/infix_v1 vllm_ascend/models/__init__.py vllm_ascend/platform.py vllm_ascend/worker/v2/attn_utils.py; do
    overlays+=(--mount "type=bind,src=$ascend_src/$path,dst=/vllm-workspace/vllm-ascend/$path,readonly")
done
for path in vllm/entrypoints/anthropic/serving.py vllm/entrypoints/serve/middleware/authenticate.py; do
    overlays+=(--mount "type=bind,src=$vllm_src/$path,dst=/vllm-workspace/vllm/$path,readonly")
done
cache=()
if [[ "${DFLASH:-0}" == 1 ]]; then
    cache=(--mount type=volume,src=infix-950dt-v034rc1-a5-extensions,dst=/root/.cache/torch_extensions)
fi
mode=()
shm_size=32g
if [[ "${MEMCACHE:-0}" == 1 ]]; then
    # Each worker contributes 125 GiB in the same IPC namespace.
    shm_size="$((125 * tp + 32))g"
fi
if [[ "${DETACH:-0}" == 1 ]]; then
    mode=(--detach)
fi
exec docker run --rm "${mode[@]}" --name "${CONTAINER_NAME:-infix-v1-950dt}" --network host \
    --shm-size "$shm_size" --pids-limit 8192 --ulimit memlock=-1:-1 "${devices[@]}" "${cache[@]}" \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
    -v "$model:/model:ro" -v "$src:/adapt/infix:ro" "${overlays[@]}" \
    -e API_BIND_HOST="${API_BIND_HOST:-127.0.0.1}" -e VLLM_API_KEY \
    -e PORT="${PORT:-18760}" -e MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}" \
    -e TP_SIZE="$tp" -e DFLASH="${DFLASH:-0}" -e MEMCACHE="${MEMCACHE:-0}" "$image" bash /adapt/infix/serve.sh

#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
exec docker run -d --rm --name infix-memcache-meta --network host --pids-limit 8192 \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v "$src/meta.conf:/etc/infix-meta.conf:ro" -e MMC_META_CONFIG_PATH=/etc/infix-meta.conf \
    quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
    python -u -c 'from memcache_hybrid import MetaService; MetaService.main()'

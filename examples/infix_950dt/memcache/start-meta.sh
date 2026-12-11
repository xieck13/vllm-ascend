#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
image=$(<"$src/../image.lock")
exec docker run -d --rm --name infix-memcache-meta --network host --pids-limit 8192 \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v "$src/meta.conf:/etc/infix-meta.conf:ro" -e MMC_META_CONFIG_PATH=/etc/infix-meta.conf \
    "$image" \
    python -u -c 'from memcache_hybrid import MetaService; MetaService.main()'

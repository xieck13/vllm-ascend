# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Verify process-external DRAM reuse with two authenticated chat requests."""

import json
import os
import re
import time
import uuid
from http.client import HTTPConnection
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

client = build_opener(ProxyHandler({}))
api = "http://127.0.0.1:18760"
meta = "http://127.0.0.1:18763"
headers = {"Authorization": "Bearer " + os.environ["VLLM_API_KEY"]}


def metrics(base):
    address = urlsplit(base)
    conn = HTTPConnection(address.hostname, address.port, timeout=10)
    try:
        conn.request("GET", "/metrics", headers=headers if base == api else {})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{base}/metrics returned HTTP {response.status}")
        return response.read().decode()
    finally:
        conn.close()


def counter(body, name):
    lines = re.findall(r"^" + re.escape(name) + r"(?:\{[^}]*\})?\s+([\d.eE+-]+)$", body, re.MULTILINE)
    return sum(float(value) for value in lines)


def snapshot():
    engine, pool = metrics(api), metrics(meta)
    return {
        "external_query_tokens": counter(engine, "vllm:external_prefix_cache_queries_total"),
        "external_hit_tokens": counter(engine, "vllm:external_prefix_cache_hits_total"),
        "dram_get_hits": counter(pool, "memcache_get_hits_dram_total"),
        "dram_bytes": counter(pool, 'memcache_total_capacity_bytes{medium="dram"}'),
        "allocated_dram_bytes": counter(pool, 'memcache_allocated_bytes{medium="dram"}'),
    }


def chat(prefix, name):
    data = {
        "model": "infix-v1-preview",
        "messages": [{"role": "user", "content": prefix + f"What is the {name} code? Reply with its number alone."}],
        "temperature": 0,
        "max_tokens": 12,
        "chat_template_kwargs": {"thinking": False},
    }
    req = Request(
        api + "/v1/chat/completions",
        data=json.dumps(data).encode(),
        headers={**headers, "Content-Type": "application/json"},
    )
    with client.open(req, timeout=180) as response:
        obj = json.load(response)
    return obj["choices"][0]["message"]["content"].strip(), obj["usage"]


prefix = f"Test run {uuid.uuid4().hex}. The amber code is 37 and the violet code is 82.\n"
prefix += "".join(f"Station {i} reported normal readings; no changes were made.\n" for i in range(500))
before = snapshot()
first, usage = chat(prefix, "amber")
print("cold", first, usage, flush=True)
assert first == "37", first
deadline = time.monotonic() + 30
while True:
    warm = snapshot()
    if warm["allocated_dram_bytes"] > before["allocated_dram_bytes"] or time.monotonic() >= deadline:
        break
    time.sleep(0.5)
second, usage = chat(prefix, "violet")
print("repeat", second, usage, flush=True)
assert second == "82", second
deadline = time.monotonic() + 30
while True:
    after = snapshot()
    if (
        after["dram_get_hits"] > warm["dram_get_hits"]
        and after["external_hit_tokens"] > warm["external_hit_tokens"]
        or time.monotonic() >= deadline
    ):
        break
    time.sleep(0.5)
print(json.dumps({"before": before, "after_cold": warm, "after_repeat": after}, indent=2))
assert after["dram_bytes"] > 0 and after["dram_get_hits"] > warm["dram_get_hits"]
assert after["external_hit_tokens"] > warm["external_hit_tokens"]

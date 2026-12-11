# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Exercise real prefill, decode, chat parsing and optional DFlash verification."""

import argparse
import json
import os
import re
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18760)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dflash", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    base = f"http://127.0.0.1:{args.port}"
    opener = build_opener(ProxyHandler({}))
    if key := os.environ.get("VLLM_API_KEY"):
        opener.addheaders.append(("Authorization", f"Bearer {key}"))

    def counters():
        with opener.open(base + "/metrics", timeout=30) as response:
            metrics = response.read().decode()
        return {
            name: sum(
                float(m) for m in re.findall(rf"^vllm:{name}(?:\{{[^\n]*\}})?\s+([\d.eE+-]+)$", metrics, flags=re.M)
            )
            for name in ("spec_decode_num_drafts_total", "spec_decode_num_accepted_tokens_total")
        }

    def chat(name, prompt, *, thinking=False, history=(), **extra):
        payload = dict(
            model="infix-v1-preview",
            messages=[*history, {"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=160,
            chat_template_kwargs={"thinking": thinking},
            **extra,
        )
        req = Request(
            base + "/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with opener.open(req, timeout=300) as response:
            data = json.load(response)
        (args.output / (name + ".json")).write_text(json.dumps(data, ensure_ascii=False, indent=2))
        msg = data["choices"][0]["message"]
        print(name, msg.get("content"), msg.get("tool_calls") or "", data["usage"], flush=True)
        return msg

    before = counters() if args.dflash else {}
    direct = chat("direct", "What is 7 + 5? Reply with just the number.")
    assert direct["content"].strip().rstrip(".") == "12", direct
    assert not (direct.get("reasoning") or direct.get("reasoning_content")), direct
    thought = chat("thinking", "What is 7 + 5? Reply with the number.", thinking=True)
    assert "12" in thought["content"] and (thought.get("reasoning") or thought.get("reasoning_content")), thought
    zh = chat("zh", "中国的首都是哪座城市？只回答城市名。")
    assert "北京" in zh["content"], zh
    tool = chat(
        "tool",
        "Use get_temperature to look up Paris. Call the function.",
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_temperature",
                    "description": "Look up a city's temperature.",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                },
            }
        ],
    )
    call = tool["tool_calls"][0]["function"]
    assert call["name"] == "get_temperature" and json.loads(call["arguments"])["city"] == "Paris", call
    long = chat(
        "long",
        "Read the following paragraph. "
        + "This word is repeated. " * 160
        + "The final passphrase is copper-27. Reply only with the final passphrase.",
    )
    assert "copper-27" in long["content"], long
    multi = chat(
        "multi",
        "Repeat the code I gave you earlier. Reply only with the code.",
        history=[
            {"role": "user", "content": "Remember this code for later: maple-83."},
            {"role": "assistant", "content": "I will remember the code."},
        ],
    )
    assert "maple-83" in multi["content"], multi
    count = chat("count", "Write the integers from 1 through 40, separated by commas. Return only the list.")
    assert [int(x) for x in re.findall(r"\d+", count["content"])] == list(range(1, 41)), count
    if args.dflash:
        after = counters()
        delta = {key: value - before[key] for key, value in after.items()}
        (args.output / "speculation.json").write_text(json.dumps(delta, indent=2))
        print("DFlash counter changes", delta, flush=True)
        assert all(x > 0 for x in delta.values()), delta


if __name__ == "__main__":
    main()

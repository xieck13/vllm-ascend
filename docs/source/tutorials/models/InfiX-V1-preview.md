# InfiX-V1-preview on Ascend 950DT

本示例使用 `quay.io/ascend/vllm-ascend:v0.34.0rc1-a5`。需要路由专家为 MXFP4、分组大小为 32 的本地 InfiX-V1-preview 检查点。激活为 BF16。启用 DFlash2 时，草稿模型和配置放在主模型的 `dflash/` 子目录。单机 TP4 使用 0–3 号 NPU，上下文上限为 262,144 个 token，包含输入和输出。

## 固定版本

推理与 MemCache MetaService 共用 `examples/infix_950dt/image.lock`。该文件固定了 950DT 上实际使用的 linux/arm64 镜像引用：

```text
quay.io/ascend/vllm-ascend@sha256:187461118469daefffdd569c251b55d4730594ecf71ffc809e65ff99c373aa68
```

| 仓库 | 镜像内包版本 | 镜像内 Git 提交 | InfiX 适配代码提交 |
| --- | --- | --- | --- |
| vLLM | `0.34.0+empty` | `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` | `c27a0cef60ecbae9b00ab2b95652162ce528eab6` |
| vLLM-Ascend | `0.34.0rc1` | `f76408ca5744871adfe43a15a31a458d973b45fd` | `67c983cfc4b7cf767897499e96d2f062423c0721` |

两个 fork 的 `infix-v1-950dt-v0.34.0rc1-a5-base` 标签分别指向镜像内的源码提交。下面的 `infix-v1-950dt-v0.34.0rc1-a5.1` 标签包含适配代码和固定镜像的部署说明。

## 启动

在 950DT 主机上将两个仓库克隆到同一父目录。启动脚本将两个发布标签中的 Python 实现只读挂载到镜像，并使用镜像内编译好的扩展。

```bash
git clone --branch infix-v1-950dt-v0.34.0rc1-a5.1 --depth 1 https://github.com/xieck13/vllm.git
git clone --branch infix-v1-950dt-v0.34.0rc1-a5.1 --depth 1 https://github.com/xieck13/vllm-ascend.git
cd vllm-ascend/examples/infix_950dt
bash memcache/start-meta.sh
read -rsp 'API key: ' VLLM_API_KEY && echo
export VLLM_API_KEY
MODEL_PATH=/data/models/InfiX-V1-preview TP_SIZE=4 API_BIND_HOST=0.0.0.0 \
  PORT=18760 DETACH=1 DFLASH=1 MEMCACHE=1 bash run.sh
docker logs -f infix-v1-950dt
```

主模型与草稿模型使用相同的 TP，每轮最多提出 7 个草稿 token。MemCache 通过 `host_shm` 在主机 DRAM 中保存可复用的前缀 KV 块，每个 worker 提供 125 GiB，TP4 合计 500 GiB。MetaService、配置存储、指标使用回环端口 18761、18762、18763。使用 TP8 时设置 `TP_SIZE=8`，并为池预留 1,000 GiB DRAM。单独运行主模型时可以省略 MetaService、`MEMCACHE=1` 和 `DFLASH=1`。

## 请求与验证

模型名为 `infix-v1-preview`，reasoning parser 和 tool-call parser 都是 `deepseek_v4`。OpenAI Chat Completions 与 Responses 使用 Bearer 鉴权。Anthropic Messages 和 token counting 也接受 `x-api-key`。

```bash
curl -fsS http://127.0.0.1:18760/v1/messages \
  -H "x-api-key: $VLLM_API_KEY" -H 'anthropic-version: 2023-06-01' \
  -H 'Content-Type: application/json' \
  -d '{"model":"infix-v1-preview","messages":[{"role":"user","content":"What is 7 + 5?"}],"max_tokens":64}'
python3 smoke.py --dflash --output /tmp/infix-smoke
docker exec infix-v1-950dt python /adapt/infix/memcache/check_pool.py
```

冒烟测试检查中英文回答、思考、工具调用和草稿接受计数。池测试发送具有相同前缀的两个不同问题，核对答案，并检查 vLLM 外部命中 token 数与 MemCache DRAM 读取命中数是否增加。

```bash
docker stop infix-v1-950dt
docker stop infix-memcache-meta
```

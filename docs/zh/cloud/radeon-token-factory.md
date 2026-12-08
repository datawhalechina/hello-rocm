---
title: Token Factory：在线模型与 API 用量
description: AMD Radeon Cloud Token Factory 在线模型列表、OpenAI/Anthropic 调用方法与每日配额说明
---

# Token Factory：在线模型与 API 用量

**[Token Factory（Beta）](https://developer.amd.com.cn/radeon/tokenfactory?source=91kadjjnI)** 是 Radeon Cloud 中国区提供的在线模型 API 服务。**不用开 GPU 容器**，拿到 `rc-` 开头的密钥就能直接按 OpenAI 或 Anthropic 格式调平台托管好的 16 款模型。

---

## 一、拿 API Key 与理解「两档额度」

点顶部导航栏进 **[TOKEN FACTORY](https://developer.amd.com.cn/radeon/tokenfactory?source=91kadjjnI)**，页面上半部分是 **Token Factory 积分兑换** 面板（今天的档位、今天已用积分、积分余额、今天已用额度），下面是 **您的 API 密钥** 卡片：

- **接口地址（Base URL）**：`https://developer.amd.com.cn/radeon/api/v1`
- **API 密钥**：以 `rc-` 开头，默认隐藏，点 **显示密钥** 查看、点 **复制** 拿走，一把 Key 通用下面所有模型。密钥泄露了可以去右上角 **设置 → API 密钥 → 重新生成密钥** 换新（旧 Key 立即失效）。
- **新账号先兑一次积分**：第一次创建 API 密钥前，需要先在 [积分与用量](https://developer.amd.com.cn/radeon/activity?source=91kadjjnI) 成功兑换过一次积分（数量不限），否则卡片会提示「先兑换任意额度的积分，再创建 API 密钥」。已有密钥的账号不受影响。
- **免费基础档 vs 1 积分翻倍档**：
  - **默认不打开「积分兑换」开关（基础档）**：**完全免费，不扣云平台积分**。每个账号每天有免费的基础点数额度（目前常规账号为 **1.0 pts / 天**，账户限速约 **20 次/分钟**，人多时可能动态微调）。
  - **打开「积分兑换」开关**：打开开关本身不扣分；**只有当天真正发出第一笔 API 请求时，才会从你的云平台积分余额里扣 1 积分**（和开 GPU 实例用的是同一个积分池）。扣这 1 分之后，当天额度变成 **基础档的 2 倍**，请求速率上限提到 **30 次/分钟**；当天后续再调不再扣分，哪天没调就不扣分。
  - **刷新时间**：每天 **北京时间 00:00** 重置当天计数。

<div align="center">
  <img src="../../public/images/cloud/radeon/17-token-factory-top.png" alt="Token Factory 顶部积分开关与 API 密钥面板" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

---

## 二、能调哪些模型？每次扣多少 pts？

平台用 **pts（点数）** 来算你每天用了多少免费配额——它只是一个配额计数器，不涉及充钱。页面左侧可以按 **用途**（`VLM (Vision)`、`LLM (Text)`、`Decision (Classifier)`）、**推理提供方** 或 **发布方** 筛选，也能直接搜模型名；每张卡片底部还会实时标出模型当前的繁忙程度（`Idle` / `Busy` / `At capacity`）和负载百分比。

<div align="center">
  <img src="../../public/images/cloud/radeon/18-token-factory-models.png" alt="Token Factory 模型卡片与实时负载状态" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

### 1. 对话与视觉多模态模型（13 款）

> **看准 `model` 名字再发请求**：个别模型的卡片大标题带日期后缀（比如卡片上写 `DeepSeek-V4.1-Flash-1017`），但代码里传的 `model` 参数必须填下表第一列的 **Model ID**（`DeepSeek-V4.1-Flash`）。不确定时点开模型卡片，复制弹窗里的 `Model` 字段最保险。

| 代码里传的 `model` ID | 发布方 | 类型 | 上下文 | 支持传图 | 默认带思考 | 输入<br>(pts / 1M tokens) | 输出<br>(pts / 1M tokens) | 缓存命中<br>(pts / 1M tokens) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen4-35B-A3B` | Qwen | VLM | 1M | ✅ | — | `0.035` | `0.07` | `0.0007` |
| `Qwen3.8-Flash-Next` *(Fast)* | Qwen | LLM | 256K | ❌ | ✅ | `0.03666` | `0.07333` | `0.00073` |
| `Qwen3.8-27B` | Qwen | VLM | 256K | ✅ | ✅ | `0.035` | `0.07` | `0.0007` |
| `DeepSeek-V4.1-Flash` | DeepSeek | VLM | 1M | ✅ | ❌ | `0.28` | `0.56` | `0.0056` |
| `DeepSeek-V4-Flash` | DeepSeek | LLM | 1M | ❌ | ❌ | `0.14` | `0.28` | `0.0028` |
| `Gemma-4-31B-IT` | Google | VLM | 256K | ✅ | ❌ | `0.035` | `0.07` | `0.0007` |
| `MiniCPM-V-4.7-35B-A3B` | OpenBMB | VLM | 256K | ✅ | ❌ | `0.035` | `0.07` | `0.0007` |
| `MiniCPM-V-4.7-1B` | OpenBMB | VLM | ~200K | ✅ | ❌ | `0.035` | `0.07` | `0.0007` |
| `MiniCPM5-2B` | OpenBMB | LLM | 128K | ❌ | ❌ | `0.035` | `0.07` | `0.0007` |
| `GLM-5.3-Flash` | Z.ai | VLM | 256K | ✅ | ✅ | `0.14` | `0.28` | `0.0028` |
| `MiMo-V2.6-Flash` | Xiaomi | VLM | 1M | ✅ | ✅ | `0.14` | `0.28` | `0.0028` |
| `Hy4-flash` | Tencent | VLM | ~1M | ✅ | — | `0.14` | `0.28` | `0.0028` |
| `Inkling-2-Mini` *(Vision)* | Thinking Machines | VLM | 128K | ✅ | ✅ | `0.035` | `0.07` | `0.0007` |

算一笔账就有体感了：`Qwen4-35B-A3B`、`Gemma-4-31B-IT`、`MiniCPM-V-4.7` 输出一百万 Token 才扣 `0.07 pts`。也就是说**每天免费的 1.0 pts 大概够生成 1,400 万输出 Token（或 2,800 万输入 Token）**；即便是单价最高的 `DeepSeek-V4.1-Flash`，每天免费档也够跑近 180 万输出 Token。平时写代码、测 Agent 完全够花。

### 2. 概率决策与分类模型（3 款，走 `/v1/systemone`）

这三款不是聊天模型，不能往 `/v1/chat/completions` 发，而是专门往 `POST /v1/systemone` 传一段状态描述（支持带图或视频）和一组带类型的选择题/打分题，模型直接返回每个选项的概率：

| 代码里传的 `model` ID | 发布方 | 说明 | 接口路径 | 输入费率 |
| :--- | :--- | :--- | :--- | :--- |
| `d3` | vLLM-SR | 27B 多模态分类决策模型（支持文本/图/视频，最长 32K 输入） | `POST /v1/systemone` | `0.035` pts / 1M tokens |
| `d3-flash` | vLLM-SR | 9B 轻量版决策模型，响应更快 | `POST /v1/systemone` | `0.035` pts / 1M tokens |
| `Clef` | Cloudflare | 27B 态势判断与概率决策模型 | `POST /v1/systemone` | `0.035` pts / 1M tokens |

*(平台上线模型会不定期增减，写脚本时调一次 `GET /v1/models` 就能拿到最新列表。)*

<div align="center">
  <img src="../../public/images/cloud/radeon/19-token-factory-drawer.png" alt="点开模型卡片查看费率、Model ID 与 OpenAI / Anthropic curl 示例" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

---

## 三、怎么调用

### 1. 命令行 cURL

```bash
export RADEON_API_KEY="rc-你的密钥"

# 拉取当前在线的模型列表
curl https://developer.amd.com.cn/radeon/api/v1/models \
  -H "Authorization: Bearer $RADEON_API_KEY"

# 发一条对话请求
curl https://developer.amd.com.cn/radeon/api/v1/chat/completions \
  -H "Authorization: Bearer $RADEON_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B",
    "messages": [
      {"role": "system", "content": "回答尽量简短直接。"},
      {"role": "user", "content": "ROCm 里看显卡状态用什么命令？"}
    ]
  }'
```

### 2. Python `openai` SDK

把 `base_url` 指过去就行。如果调的是默认开启思考的模型（比如 `Qwen3.8-Flash-Next`、`GLM-5.3-Flash`），思考过程在 `message.reasoning` 字段里：

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://developer.amd.com.cn/radeon/api/v1",
    api_key=os.environ["RADEON_API_KEY"],  # rc-...
)

resp = client.chat.completions.create(
    model="Gemma-4-31B-IT",
    messages=[
        {"role": "system", "content": "简短回答技术问题。"},
        {"role": "user", "content": "PyTorch ROCm 怎么查当前进程占了多少显存？"},
    ],
    temperature=0.2,
    max_tokens=1024,
)

msg = resp.choices[0].message
if getattr(msg, "reasoning", None):
    print("思考过程：", msg.reasoning)
print("回答：", msg.content)
```

### 3. 传图片调多模态模型（VLM）

上面表里标了「支持传图 ✅」的模型（例如 `Inkling-2-Mini`、`DeepSeek-V4.1-Flash`、`Qwen4-35B-A3B`、`MiniCPM-V-4.7-35B-A3B`），按 OpenAI 的 `image_url` 格式传 Base64 或图片 URL：

```python
resp = client.chat.completions.create(
    model="Inkling-2-Mini",
    messages=[{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64_IMAGE>"}},
            {"type": "text", "text": "把这张截图里的表格转成 Markdown。"},
        ],
    }],
)
print(resp.choices[0].message.content)
```

### 4. 接进 Claude Code、Cherry Studio 等客户端

- **Cherry Studio / OpenWebUI / LangChain / 本仓 `toy-cli`**：选 OpenAI 兼容格式，填 `https://developer.amd.com.cn/radeon/api/v1` 和 `rc-` Key。
- **Claude Code 等 Anthropic 客户端**：Token Factory 网关同时实现了 Anthropic 的 `POST /v1/messages` 接口。直接配环境变量 `ANTHROPIC_BASE_URL=https://developer.amd.com.cn/radeon/api`、`ANTHROPIC_API_KEY=rc-你的密钥` 就能用。

---

## 四、查余量、限流与常见报错

### 1. 怎么查今天还剩多少额度

去控制台右上角 **[积分与用量](https://developer.amd.com.cn/radeon/activity?source=91kadjjnI)** 页面能看到按模型拆分的请求数和 `pts` 明细；写批量脚本时也可以直接调 `/v1/usage` 接口：

```bash
curl "https://developer.amd.com.cn/radeon/api/v1/usage?include_recent=true" \
  -H "Authorization: Bearer $RADEON_API_KEY"
```

返回 JSON 里的 `daily_cost_limit_usd`、`daily_cost_used_usd`、`daily_cost_remaining_usd` 虽然字段名带着 `_usd` 后缀，**实际数值就是控制台上的 `pts` 点数**，不是美金。另外每次对话响应的 HTTP Header 里也会直接带上 `X-RateLimit-Remaining-User-RPM` 和 `X-RateLimit-Remaining-User-Daily-USD`，不用专门轮询。

### 2. 限流阈值

- **每分钟请求数（RPM）**：免费基础档约 **20 RPM**，开了每日 1 积分兑换档是 **30 RPM**（单 IP 上限 120 RPM）。超了会返 HTTP `429` 和 `Retry-After` 头，按 `Retry-After` 给的秒数等一等再重试。
- **并发数**：单个 Key 最多同时跑 **8 个** 请求（跑超长输入时例外：`Qwen3.8-Flash-Next` 输入 ≥128K 或 `Inkling-2-Mini` 文本输入 ≥64K 时，单账号同时只能跑 **1 个**）。自己写多线程批处理时加个 `Semaphore(8)` 比硬撞 429 快得多。
- **超时时间**：非流式请求最长约 **10 分钟**，流式（`stream: true`）最长 **30 分钟**。长文或重度思考请求记得开流式。

### 3. 换模型时容易撞上的三个参数坑

- **别发 `developer` 角色，也别把 `system` 放中间**：新版 OpenAI SDK 有时会把 `system` 悄悄改成 `developer`，而 `Qwen3.8-27B`、`GLM-5.3-Flash`、`MiniCPM5-2B` 不认 `developer` 会直接报 400/422；同时 `Qwen3.8-27B` 和 `MiniCPM-V-4.7` 要求 `system` 只能出现在 `messages[0]`。固定写成首条 `{"role": "system", ...}` 所有模型都通。
- **`reasoning_effort` 各家名字不统一**：`Qwen3.8-27B` 最高档叫 `"xhigh"`，传 `"high"` 会报 400；反过来 `GLM-5.3-Flash` 只认 `"low" / "medium" / "high"`，传 `"xhigh"` 会报 422。需要一套代码通跑多个模型时，只传 `"low"`、`"medium"` 或者干脆不传。另外 `Gemma-4-31B-IT` 和 `MiniCPM-V-4.7` 开思考要用 `extra_body={"chat_template_kwargs": {"enable_thinking": True}}`。
- **`max_tokens` 别抠太紧，非白名单参数会被丢弃**：默认开思考的模型（如 `Qwen3.8-27B`）会把思考 Token 和正文一起算进 `max_tokens` 里，`max_tokens` 设太小会导致思考完正文变空字符串。另外网关只放行 `temperature`、`max_tokens`、`top_p`、`stream`、`response_format`、`tools`、`tool_choice`、`reasoning_effort` 和 `chat_template_kwargs`，像 `top_k`、`seed`、`stop`、`repetition_penalty` 发过去会被静默剥掉——非用不可的话，去首页开一台 [独占模型 API 实例](./radeon-containers.md#五、附：不开-notebook，直接挂独占「模型-api」)。

---

上一页：[← 作品集：Datawhale × AMD 合作项目](./radeon-templates.md) ｜ 返回：[AMD Radeon Cloud 使用指南](./amd-radeon-cloud.md)

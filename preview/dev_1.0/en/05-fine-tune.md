---
title: "第 5 章｜亲手做第一次中文模型微调"
description: "能力不够？LoRA 实战与自建测试集客观评测"
slug: "05-fine-tune"
sidebar:
  label: "5.1 微调决策树与纯中文技术栈"
  order: 0
---

> **本章使命**：全流程基于国内免翻墙的 **魔搭社区（ModelScope）+ `LLaMA-Factory` + `SwanLab`** 纯中文生态，在单张消费级 AMD 显卡（或免费云算力）上跑通人生第一次 **中文大模型 LoRA 微调**——从 **5 分钟弱智吧破冰实验**，到 **中文群通知 JSON 精准提取主线微调与客观评测**，再到趣味十足的 **`WeClone` 个人微信聊天分身 / 小红书爆款种草体**！

很多零基础同学一听到“训练/微调大模型”，脑海里立刻浮现出上百张昂贵服务器轰鸣的画面，觉得那只有大厂研究院才玩得起。

但今天你将在自己的电脑上亲眼打破这个迷思：**借助精巧的 LoRA（低秩自适应）技术，哪怕是一张 8G～16G 显存的家用 AMD Radeon 显卡，也能在十几分钟内把一颗通用开源模型“调教”成懂你内部格式规矩、甚至说话语气跟你本人如出一辙的专属定制模型！**

---

## 5.1 工程边界判断：何时才需要做有监督微调（SFT）？

在机器学习工程实践中，有一条核心准则：**“不要通过参数微调向模型注入高频变化的事实知识，而应通过微调使模型内化稳定的结构化契约、领域任务模式与特定表达风格。”**

从模型机理上看，有监督微调（Supervised Fine-Tuning, SFT）修改的是模型权重所决定的条件概率分布：若将动态业务规则（如每周更新的报销限额或 Wi-Fi 密码）硬编码进权重，不仅每次变更都需重新训练，还容易因权重记忆模糊引发事实幻觉；此类动态事实查询应交由第 3 章的 **Obsidian RAG 知识库** 处理（更新 Markdown 文件即刻生效）。

:::tip{title="通俗类比：查动态信息靠“翻笔记本”，练固定规矩和说话口吻才靠“岗前特训”"}
如果公司下周要换门禁密码或报销标准，你只需要改一下笔记（RAG），1 秒钟就生效了，没必要送员工去脱产培训（微调）；只有当员工怎么教都记不住你们特有的 JSON 填表规矩，或者你希望他彻底学会你本人的微信聊天口吻时，才值得花十几分钟做一次 LoRA 专项微调！
:::

决策逻辑如下：

```mermaid
flowchart TD
    START["🤔 本地模型在某个任务上表现不满意"] --> Q1{"是因为它不知道你私有的<br/>最新文档/事实数据吗？"}
    Q1 -->|"是（缺外部知识）"| RAG["✅ 用第 3～4 章：RAG + 知识管理 MCP<br/>（随时增删文档，零训练成本，出处可溯源）"]
    Q1 -->|"否（资料已经给它了，还是干不好）"| Q2{"加上第 3.1 节的 2-Shot 示例<br/>和严格提示词后能稳定达标吗？"}
    Q2 -->|"能达标！" | PROMPT["✅ 固化成第 4.3 节的 SKILL.md<br/>（最省事，无需改权重）"]
    Q2 -->|"还是偶发漏括号 / 口语理解歪 /<br/>客服腔太重改不掉！"| SFT["🔥 上本章大招：LoRA 指令微调！<br/>① 驯服高难度中文口语 -> 严格 JSON 契约<br/>② 注入独特网感人设（WeClone / 小红书种草体）<br/>③ 把几百字提示词内化成肌肉记忆，省显存提速！"]
```

---

## 🛠️ 本章纯中文零门槛技术栈与硬件对号入座

为了让国内每一位同学都能一口气跑通、绝不卡在海外网络报错上，本章 100% 锁定全中文友好工具链：
1. **模型与中文数据集源**：**魔搭社区（ModelScope）**（设置 `USE_MODELSCOPE_HUB=1` 自动国内满速拉取）；
2. **微调瑞士军刀**：**[`hiyouga/LLaMA-Factory`](https://github.com/hiyouga/LLaMA-Factory)**（同时支持零代码网页点选 `WebUI` 与可复现的一键 YAML 命令行）；
3. **训练曲线可视化看板**：**[`SwanLab`](https://swanlab.cn/)**（国产开源训练监控神器，实时绘出漂亮的 Loss 下降曲线，直接截图放进第 7 章简历作品集！）。

### 你的硬件该选哪颗模型微调？

| 你的算力环境 | 推荐微调底座模型 | 精度与显存占用预估 | 通关建议 |
|:---|:---|:---|:---|
| **🟢 8G～12G 独显** | **`Gemma 4 E4B`**（或超轻量练手 `Qwen3-0.6B` / `1.7B`） | 开启梯度检查点 `BF16` LoRA 约 **6.5 GB ～ 10.5 GB** | 把 `cutoff_len` 设为 `1024`、`batch_size=1`，单卡丝滑跑完！ |
| **🔵 16G～24G 甜点独显** | **`Qwen3.5-9B`** 或 **`Gemma 4 E4B`** | `BF16` LoRA 约 **13 GB ～ 21 GB** | **中文微调主力甜点**！注意在 ROCm 上优先直接用原生稳健的 **`BF16` LoRA**，比第三方 `bitsandbytes` 4bit 更稳更快！ |
| **🟣 64G+ AI PC / ☁️ 云算力** | **`Qwen3.5-9B`** / **`Gemma 4 12B`** | 显存宽裕，可调大 `batch_size` 与 `cutoff_len=2048` | 在 [AMD Radeon Cloud](/hello-rocm/preview/dev_1.0/en/cloud/amd-radeon-cloud) 大显存实例上几分钟即可训完 3 个 Epoch！ |

---

## 🗺️ 本章 4 节循序渐进实操导航

1. 🧪 **[5.2 LoRA 低秩微调原理与「弱智吧（`COIG-CQIA`）」中文破冰实验](/hello-rocm/preview/dev_1.0/en/05-fine-tune/02-lora-and-ruozhiba)**  
   *理解参数高效微调的显存节省原理，并通过 WebUI 观察 Loss 收敛曲线，验证微调对中文双关语义理解的提升。*
2. 📋 **[5.3 主线实战：中文办公群通知 JSON 精准提取微调（含隐私脱敏铁律）](/hello-rocm/preview/dev_1.0/en/05-fine-tune/03-office-json-sft)**  
   *反哺我们的个人办公助手！清洗构造 200 条口语化中文群通知训练集，训出 100% 严守 JSON 契约的办公专精适配器并合并导出。*
3. 📊 **[5.4 微调前后客观评测实战：基于自建中文测试集的量化对比](/hello-rocm/preview/dev_1.0/en/05-fine-tune/04-eval-before-after)**  
   *运行本仓库单元测试护航的 [`eval_before_after_zh.py`](https://github.com/datawhalechina/hello-rocm/blob/dev_1.0/src/main-assistant/eval/eval_before_after_zh.py)，在严格隔离的测试集上跑出微调前 vs 微调后的客观对比数据。*
4. 🎭 **[5.5 趣味进阶专场（网感与分身）：`WeClone` 微信聊天数字分身 / 小红书爆款种草体](/hello-rocm/preview/dev_1.0/en/05-fine-tune/05-weclone-and-xhs)**  
   *全书人气最高选修实战！彻底消灭“作为一个人工智能”机械客服腔，打造说话神态和你一模一样的本地赛博分身，并无缝导流 Datawhale 王牌课 [`happy-llm`](https://github.com/datawhalechina/happy-llm)！*

---

:::tip{title="🧪 本章开箱即跑实验箱"}
[`src/labs/ch05_chinese_finetune/`](https://github.com/datawhalechina/hello-rocm/tree/dev_1.0/src/labs/ch05_chinese_finetune) 已内置中文隐私脱敏与 `WeClone` 连发消息聚合脚本 `prepare_office_sft.py`、**20 题独立中文群通知评测集 `data/office_json_test.jsonl`** 以及 `Gemma 4 E4B` / `Qwen3.5-9B` 标准 LoRA YAML 配方！
:::

👉 先从 5 分钟的入门实验开始，掌握 LoRA 原理并跑出第一条收敛曲线：**[5.2 LoRA 低秩微调原理与「弱智吧（`COIG-CQIA`）」中文破冰实验](/hello-rocm/preview/dev_1.0/en/05-fine-tune/02-lora-and-ruozhiba)**！


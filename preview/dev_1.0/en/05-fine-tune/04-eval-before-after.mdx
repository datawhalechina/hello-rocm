---
title: "5.4 微调前后客观评测实战"
description: "基于自建中文测试集的量化对比"
slug: "05-fine-tune/04-eval-before-after"
sidebar:
  label: "5.4 自建中文测试集微调前后客观评测"
  order: 3
---

> **本节目标**：掌握大模型微调工程中的规范评估方法 —— **基于严格隔离的独立测试集（Hold-out Test Set）进行控制变量对比评测**。运行本仓库内置的 **[`src/main-assistant/eval/eval_before_after_zh.py`](https://github.com/datawhalechina/hello-rocm/blob/dev_1.0/src/main-assistant/eval/eval_before_after_zh.py)**，定量计算 **JSON 格式合法率**、**关键字段精确匹配率** 与 **AI 模板化腔调触发率**，形成具备工程说服力的量化对比报告。

---

## 一、为什么微调必须依赖隔离测试集与客观指标？

在技术面试或工程评审中，仅凭“人工试了几条样例觉得效果更好”的主观感受，无法证明模型是否真正获得了泛化能力，也无法排除训练集过拟合或记忆泄露的可能。

具备可信度的微调评估方案必须包含以下三项工程约束：
1. **数据集严格物理隔离（Hold-out Split）**：在数据预处理阶段即切分并隔离 30～50 条训练阶段完全不可见的样本作为独立测试集，确保评测结果反映真实泛化性能；
2. **多维自动化硬指标**：编写确定性评测程序，同步统计 **JSON 语法合法率（Valid JSON Rate）** 与 **字段级精确匹配率（Exact Field Accuracy，含缺失字段 `待确认` 召回）**；
3. **控制变量同台对比（A/B Testing）**：在完全一致的采样温度（如 `temperature=0.1`）与相同提示词模板下测试微调前后模型——例如基座模型字段准确率为 `74.4%`，经 3 Epoch LoRA 微调后提升至 `96.7%`（且无需再堆砌冗长示例，提示词长度同步缩减 `65%`）。

:::tip{title="通俗类比：拒绝“拿着原题背答案”，必须用独立考卷同台评分"}
如果只拿训练过的数据或者自己随口问两句来夸模型变聪明，就像学生背会了昨天的课后习题就宣称自己考了满分；严格切分一份从未见过的新考卷（Hold-out 测试集），让微调前后的模型用同一把程序尺子打分，涨了多少分一目了然。
:::

---

## 二、逐块读懂本仓库评测神器：`eval_before_after_zh.py`

打开本仓库配套源码 **[`src/main-assistant/eval/eval_before_after_zh.py`](https://github.com/datawhalechina/hello-rocm/blob/dev_1.0/src/main-assistant/eval/eval_before_after_zh.py)**，它只用 Python 标准库就实现了稳健的三大核心打分器：

### 1. 宽容提取 + 严格验法的 JSON 解析器（`extract_json_object`）
有些未微调的模型喜欢把 JSON 包在 ```` ```json ... ``` ```` 代码块里，甚至前面带一句废话；而如果大括号写漏了则会触发 `json.JSONDecodeError`。脚本先做代码块剥离，再验证能否合法反序列化为 Python `dict`：

```python
def evaluate_json_sample(pred_text: str, gold: dict[str, Any]) -> dict[str, Any]:
    """评估单条中文通知抽取样本的 JSON 合法性与字段准确率"""
    parsed = extract_json_object(pred_text)
    if parsed is None:
        return {"json_valid": False, "field_accuracy": 0.0}
    if not gold:
        return {"json_valid": True, "field_accuracy": 1.0}
    matched = sum(1 for k, v in gold.items() if str(parsed.get(k, "")).strip() == str(v).strip())
    return {
        "json_valid": True,
        "field_accuracy": matched / len(gold),
    }
```

### 2. 专为下一节「网感分身」准备的“AI 客服腔破功词雷达”（`has_ai_cliche`）
当你在 `5.5` 节训练 `WeClone` 微信分身或小红书种草文案时，最扫兴的就是模型突然蹦出一句 *“作为一个人工智能语言模型，我没有个人情感”* 或 *“希望以上建议对您有所帮助”*。脚本内置了高频机械客服词库一键扫雷！

---

## 三、三步跑出你的《微调前 vs 微调后客观评测对比表》

### Step 1：先跑通评测器自身的单元测试（确保尺子本身是准的！）

```bash
cd ~/ai_workspace/hello-rocm
PYTHONPATH=. python tests/test_course_v2.py TestChineseFineTuneEval -v
```

看到 `test_json_extraction_and_persona_metrics ... ok`，说明正常代码块解析、残损括号降级为 0 分以及客服腔雷达全部校准无误！

### Step 2：测出「微调前（原版基座模型）」的基准分（Baseline）

确保你在第 1 章启动的原版基座模型服务（例如 `:8080` 上的 `qwen3.5-9b` 或 `gemma-4-e4b`）在线，传入我们在 `5.3` 节留出的独立测试集 `office_json_test.jsonl`（若暂未生成文件，不加 `--testset` 参数也会自动运行内置演示测试题！）：

```bash
python src/main-assistant/eval/eval_before_after_zh.py \
  --base-url http://127.0.0.1:8080/v1 \
  --model qwen3.5-9b \
  --testset ~/ai_workspace/fine_tune_lab/data/office_json_test.jsonl
```

记下终端打印的两行基准成绩（例如 `JSON 格式合法率: 86.7%`，`关键字段准确率: 73.3%`）。

### Step 3：换上「微调后合并模型」再跑同一套考卷，见证涨分时刻！

将服务端切换为你刚刚在 `5.3` 节合并导出的微调模型（如 `qwen3.5-office`），**一行字不改**再次运行同一条评测命令：

```bash
python src/main-assistant/eval/eval_before_after_zh.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model qwen3.5-office \
  --testset ~/ai_workspace/fine_tune_lab/data/office_json_test.jsonl
```

---

## 🏆 填写你的《作品集素材 #4：中文微调前后客观评测报告卡》

将你亲手测出的两组数字填入下面这张对比表（连同 `5.2 / 5.3` 节的 `SwanLab` Loss 曲线截图一起保存，第 7 章直接嵌进你的个人作品集主页！）：

| 评测维度（独立测试集 $N = 30$ 条） | 微调前基座（Base） | LoRA 微调后（SFT） | 核心收益变化 |
|:---|:---:|:---:|:---|
| **底座模型与训练耗时** | `Qwen3.5-9B` / `Gemma 4 E4B` | `+ 中文办公抽取 LoRA (r=16)` | 单卡训练仅耗时 **___ 分钟** |
| **JSON 语法一次合法率** | `_____%`（如 `86.7%`） | **`_____%`（目标 `100.0%`）** | 彻底消灭多余寒暄与漏括号报错 |
| **三要素字段精确匹配率** | `_____%`（如 `73.3%`） | **`_____%`（如 `96.7%`）** | 口语省略与 `待确认` 兜底显著跃升 |
| **单次调用所需提示词长度** | ~320 Tokens（需带长示例） | **~65 Tokens（零示例直出）** | 每次调用节省 **~80%** 输入开销 |

---

## 👉 下一节：最受全网欢迎的趣味微调 —— 打造你的微信数字分身与小红书种草机！

严肃的办公 JSON 抽取让你拿到了硬核的工程涨分指标；而在本章压轴的 **5.5 节**，我们将把微调玩出最具社交分享欲的花样：**用你自己的聊天习惯训一个说话一模一样的 `WeClone` 数字分身，或者训一台彻底告别机械客服腔的小红书爆款种草机**！

➡️ **[5.5 趣味进阶专场（网感与分身）：`WeClone` 微信聊天数字分身 / 小红书爆款种草体（导流 `happy-llm`）](/hello-rocm/preview/dev_1.0/en/05-fine-tune/05-weclone-and-xhs)**


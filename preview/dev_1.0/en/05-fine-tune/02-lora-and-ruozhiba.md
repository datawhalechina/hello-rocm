---
title: "5.2 LoRA 低秩自适应原理"
description: "显存模型与中文微调破冰实验"
slug: "05-fine-tune/02-lora-and-ruozhiba"
sidebar:
  label: "5.2 LoRA 低秩微调原理与中文破冰实验"
  order: 1
---

> **本节目标**：掌握 **LoRA（Low-Rank Adaptation，低秩自适应）** 降低大模型训练显存占用的核心数学与系统原理，并在 `LLaMA-Factory WebUI` + `SwanLab` 上使用中文「弱智吧（`COIG-CQIA`）」数据集完成 5 分钟轻量微调实验。

---

## 一、全参数微调显存瓶颈与 LoRA 低秩自适应原理

在第 1.1 节中，9B 模型在量化推理阶段仅需数 GB 显存；但若在训练阶段对全部 90 亿参数进行 **全参数微调（Full Fine-Tuning）**，显卡除了存放模型权重外，还必须同时在显存中维护：
- **参数梯度（Gradients）**：与参数量等规模，`BF16` 下约 `18 GB`；
- **优化器状态（Optimizer States，如 AdamW 的 FP32 权重副本、一阶动量与二阶方差）**：通常达权重规模的 4 倍以上，约 `72 GB`；
- **前向传播中间激活值（Activations）**：随批次大小与序列长度增长，通常需十几 GB。

综合开销轻松突破 **110 GB**，远超消费级单卡物理显存上限。

**LoRA（Low-Rank Adaptation）** 基于“大模型权重更新矩阵具有内在低秩特性（Low Intrinsic Rank）”的假设，冻结预训练原始权重矩阵 $$W_{0} \in \mathbb{R}^{d \times k}$$，仅在旁路引入两个低秩可训练矩阵 $$B \in \mathbb{R}^{d \times r}$$ 与 $$A \in \mathbb{R}^{r \times k}$$（其中秩 $$r \ll \min(d, k)$$）：

$$h = W_{0} x + \Delta W x = W_{0} x + \frac{\alpha}{r} B A x$$

这一架构带来两项关键工程收益：
1. **训练显存大幅下降（降幅 80% 以上）**：由于 99% 以上的原始权重被冻结（`requires_grad=False`），系统仅需为占比 `0.1% ～ 0.8%` 的旁路参数 $A, B$ 计算梯度与维护优化器状态，使得 `8G～12G` 显卡可微调 `Gemma 4 E4B`，`16G～24G` 显卡可微调 `Qwen3.5-9B`；
2. **适配器轻量解耦、可插拔合并**：训练产出的 LoRA 适配器权重通常仅数十 MB，既可按任务动态挂载切换，也可通过线性相加 $$W = W_{0} + \frac{\alpha}{r} B A$$ 无损合并（Merge）回原模型导出部署。

:::tip{title="通俗类比：“冰冻原版新华字典 + 贴两张透明修正便利贴”"}
你可以把原本 90 亿参数的模型想象成一本厚重的《新华字典》（$$W_{0}$$）。全量微调相当于把整本字典擦掉重写一遍，工程量极大；而 LoRA 的做法是**把原版字典完全冰冻锁死、一字不改，只在旁边贴上两张极薄的“透明便利贴”（低秩矩阵 $A$ 和 $B$）**，专门记下你的新规则或说话语气！训完之后只需保存这几十 MB 的便利贴，周一贴上《办公 JSON 抽取便利贴》，周五换贴《小红书文案便利贴》，极其灵活。
:::

---

## 二、核心训练超参数解析与推荐配置

无论使用 WebUI 还是 YAML 配置文件，LoRA 训练效果均高度依赖于以下 5 项核心超参数：

| 超参数名称 | 推荐基准值 | 参数物理含义与工程调优建议 |
|:---|:---:|:---|
| **`lora_rank` (`r`)** | **`8` 或 `16`** | 低秩分解矩阵的中间维度（秩），决定可训练参数容量。结构化格式抽取或风格迁移任务设为 `8` 或 `16` 即可；过大易在中小数据集上引发过拟合。 |
| **`lora_alpha`** | **`16` 或 `32`** | 低秩旁路输出的缩放系数（实际缩放因子为 $$\alpha / r$$）。常规工程实践建议设为 `lora_rank` 的 **2 倍**（如 `r=16, alpha=32`）。 |
| **`learning_rate`（学习率）** | **`1.0e-4`** (`0.0001`) | 参数更新步长。因 LoRA 仅更新少量旁路参数，其典型学习率（`1e-4`）比全量微调（`1e-5`）高约一个数量级；过大易引发梯度震荡，过小则收敛缓慢。 |
| **`per_device_train_batch_size` + `gradient_accumulation_steps`** | **`1` + `8`（或 `2` + `4`）** | 梯度累积策略。每次仅前向/反向传播 1 条样本以控制瞬时激活显存，累计 8 步梯度后再执行一次权重更新，等效于 `Global Batch Size = 8`。 |
| **`gradient_checkpointing`** | **`True`（必开）** | 梯度检查点技术。前向传播时不保存全部中间激活张量，而在反向传播时局部重算，以约 15% 的时间开销换取 40% 以上的激活显存节省。 |

:::tip{title="面试加分细节：为什么指令微调中 instruction 段的损失掩码（Label Mask）要设为 -100？"}
在监督微调（SFT）中，我们只希望模型学习如何生成标准回答（Output），而不希望浪费容量去背诵用户输入的问题（Instruction）。PyTorch 的 `CrossEntropyLoss` 默认将 `ignore_index = -100` 的位置排除在损失计算之外，`LLaMA-Factory` 已在底层自动对提问部分完成掩码处理。
:::

---

## 三、🧪 5 分钟中文破冰实验：用「弱智吧（`COIG-CQIA`）」开光你的第一炉丹！

为什么中外大模型圈子里有一句玩笑话叫 **“弱智吧出题，大模型试金石”**？  
因为中文「弱智吧」段子里充满了精妙的**谐音双关、字面陷阱与反常识逻辑**——未经高质量中文逻辑微调的小模型，一遇到下面这种问题就会一本正经地掉进坑里：
- 🙋 **提问**：*“蓝牙耳机坏了，去医院应该挂牙科还是耳科？”*
- 🤖 **微调前迷糊小模型**：*“建议您挂耳鼻喉科进行检查，因为耳机主要佩戴在耳道部位……”*（全场爆笑！）
- 🧠 **微调后清醒模型**：*“去医院挂哪科都没用！‘蓝牙’是一种短距离无线通信技术，不是真的长了蓝色的牙齿，耳机坏了应该找数码维修店或售后！”*

中科院与魔搭开源的高质量中文指令集 **`m-a-p/COIG-CQIA`** 专门收录了经过人工精校的 `ruozhiba`（弱智吧逻辑解析）子集。现在我们只抽其中 **240 条**，花 5 分钟亲眼看着你的 AMD 显卡把它学会！

### Step 1：在 ROCm 10 虚拟环境中安装 `LLaMA-Factory` 与 `SwanLab`

确保你已激活 [第 1.2 节](/hello-rocm/preview/dev_1.0/en/01-first-model/02-rocm-env-setup) 装好 ROCm PyTorch 的 `.venv` 环境：

```bash
source ~/ai_workspace/.venv/bin/activate  # Windows 为 D:\ai_workspace\.venv\Scripts\Activate.ps1

# 使用清华镜像安装 LLaMA-Factory 与 SwanLab 可视化套件（注意加 --no-deps 或锁定已有 ROCm torch 不被覆盖！）
uv pip install -i https://pypi.tuna.tsinghua.edu.cn/simple "llamafactory[metrics]" swanlab datasets peft accelerate
# 再次一行确认你的 ROCm PyTorch 依然稳稳在线：
python -c "import torch; print('ROCm GPU Ready:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### Step 2：从魔搭拉取 240 条「弱智吧」精选中文样本到本地

```bash
mkdir -p ~/ai_workspace/fine_tune_lab/data && cd ~/ai_workspace/fine_tune_lab

python -c "
import json
from modelscope.msdatasets import MsDataset

ds = MsDataset.load('m-a-p/COIG-CQIA', subset_name='ruozhiba', split='train')
samples = []
for i, row in enumerate(ds):
    if i >= 240:
        break
    samples.append({
        'instruction': row.get('instruction', ''),
        'input': row.get('input', ''),
        'output': row.get('output', ''),
    })
with open('data/ruozhiba_240.json', 'w', encoding='utf-8') as f:
    json.dump(samples, f, ensure_ascii=False, indent=2)
with open('data/dataset_info.json', 'w', encoding='utf-8') as f:
    json.dump({'ruozhiba_240': {'file_name': 'ruozhiba_240.json'}}, f, ensure_ascii=False, indent=2)
print(f'✅ 已准备就绪 {len(samples)} 条弱智吧中文破冰数据！')
"
```

### Step 3：零代码启动 `LLaMA-Factory WebUI` 点火开训！

```bash
export USE_MODELSCOPE_HUB=1
llamafactory-cli webui
```

在浏览器打开 `http://127.0.0.1:7860`（首次可点击左上角语言切为 **简体中文 `zh`**）：
1. **模型名称与路径**：8G～12G 卡填入 `google/gemma-4-E4B-it`（16G～24G 卡可填 `Qwen/Qwen3.5-9B`）；
2. **微调方法**：`lora` ｜ **计算类型**：`bf16`；
3. **数据路径**：`./data` ｜ **数据集**：勾选 `ruozhiba_240`（可点「预览数据集」看一眼搞笑真题！）；
4. **参数设置**：学习率 `1e-4`，训练轮数 `3.0`，截断长度 `1024`，设备批大小 `1`，梯度累积 `8`；
5. **SwanLab 可视化**：展开底部「SwanLab 配置」勾选启用（可选离线模式 `local` 免注册直接看本地看板！）；
6. 点击最下方橙色大按钮 **「开始（Start）」**！

---

## 四、训练监控与 Loss 收敛诊断标准

训练启动后，观察 SwanLab 或 WebUI 右侧的训练损失曲线（同时可另开终端运行 `amd-smi monitor` 查看显卡利用率）：
- **✅ 健康收敛趋势**：初始 Loss 通常位于 `2.2 ~ 2.8` 区间，随训练步数稳步下降至 `0.7 ~ 1.1` 并趋于平缓，表明模型正在有效吸收中文语义歧义消解模式；
- **⚠️ 典型异常信号诊断**：
  - **Loss 骤变为 `0.0000` 或 `NaN`**：通常由学习率过大或半精度数值溢出引起（需确认计算精度选择 `bf16` 而非动态范围较窄的 `fp16`）；
  - **Loss 过低（如训练 10 个 Epoch 后降至 `0.05` 以下）**：存在严重的**过拟合（Overfitting）**风险，模型会退化为机械背诵训练样本而丧失泛化能力。常规小数据集建议控制在 **`2 ~ 3` 个 Epoch**。

训练结束后切到 WebUI 顶部的 **「Chat（对话测试）」** 标签页：先不加载适配器问一遍“蓝牙耳机挂哪科”或“生鱼片是死鱼片吗”，再点击 **「加载适配器」** 问同一题——亲眼见证 5 分钟带来的通透蜕变！

---

## 👉 下一节：把这股神奇的微调力量用回我们的核心办公主线！

破冰热身大获成功！接下来我们动真格的——针对第 2、4 章日常办公中最高频也最考验稳定性的 **「口语化中文微信群/邮件通知 → 100% 严守契约的 JSON 结构化提取」** 任务，带你走完从**隐私脱敏洗数据 → YAML 可复现训练 → 模型合并导出**的工业级标准全流程：

➡️ **[5.3 主线实战：中文办公群通知 JSON 精准提取微调（含隐私脱敏铁律）](/hello-rocm/preview/dev_1.0/en/05-fine-tune/03-office-json-sft)**


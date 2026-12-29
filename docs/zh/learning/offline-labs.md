---
title: 40 分钟离线实验图解
description: 用 20 个可运行的 Notebook 单元格体验第 0～9 章。每一步都有代码、运行截图、验收方法和排错提示。
---

# 40 分钟离线实验图解

一张 8 GB 的显卡够不够？报销单少填了一项，还能不能算合计？知识库没写的事情，怎么避免助手瞎猜？这份练习用课程自带的样例，带你从第 0 章走到第 9 章，最后留下**实验记录、报销表、会议原文**三份可以互相核对的文件。

**适用条件**　能打开 Jupyter Notebook 的电脑、Python 3.12 内核、完整的 `dev_1.0` 课程目录。预计用时不含安装和下载。开始后无需下载模型、填写密钥或占用云端算力。每个任务都附有原章链接，方便继续做真机实验。

## 开始前

在 [第 0.4 节](../00-guide/04-roadmap-and-skill.md) 取得课程仓库后，在 JupyterLab 或支持 Notebook 的编辑器中打开 `docs/public/files/hello-rocm-labs.ipynb`。也可以[单独获取练习本](../../public/files/hello-rocm-labs.ipynb)，把它放到仓库根目录，与 `src`、`docs` 同级。只下载练习本无法导入教材代码。

已安装 JupyterLab 的同学可以在仓库根目录执行 `jupyter lab`，再从左侧文件栏进入 `docs/public/files/`。请确保内核的工作目录在仓库内，仓库根目录可写。

选好 Python 内核，读完每格代码后按 **Shift + Enter**，从上到下依次运行。截图取自同一轮 Python 3.12.14 的 Jupyter 执行结果，左边的 `In [n]` 是运行序号，浅绿色部分是输出。配色和运行序号因环境而异。网页中的代码也可以逐段复制到同一份空白 Notebook 里运行。

| 进度 | 任务 | 完成后能看到什么 |
| --- | --- | --- |
| 第 0～1 章 | 目录检查与显存预算 | 两次估算之间的差额 |
| 第 2～4 章 | 整理报销单、切分笔记、检索和核对配置 | 两笔待确认记录、一次命中和一次空结果 |
| 第 5～6 章 | 去重与延迟对照 | 不同输入的数量和一组变慢的反例 |
| 第 7～9 章 | 留存证据、会议记录与硬件查表 | 可交给同学复核的三个文件 |

> **练习范围**　以下代码调用仓库中的 Python 函数。显存来自估算，缓存时间为演示输入。客户端接入、GPU 部署、模型微调和推理测速需要另行验证。每次从头开始请使用新建的练习目录，避免覆盖个人资料。

## 任务一　找到课程代码，建一个空白练习目录（约 3 分钟）

[对应第 0 章](../00-guide/04-roadmap-and-skill.md)　先回答一个容易忽略的问题。运行这个单元格的 Python，能找到刚下载的课程吗？

### 第一步　确认 Python 能找到实验箱

运行第一个代码格。它从当前目录往上找课程根目录，直到看见显存计算器。

```python
import sys
from pathlib import Path
here = Path.cwd()
target = 'src/labs/ch01_env_and_engines/vram_calculator.py'
root = next((p for p in [here, *here.parents] if (p / target).is_file()), None)
if root is None:
    raise FileNotFoundError('请在 hello-rocm 的 dev_1.0 课程目录内打开本笔记本')
sys.path.insert(0, str(root))
print('Python', sys.version.split()[0], '· 已找到', target)
```

![第 1 格运行截图，确认 Python 能找到实验箱](../../public/images/learning/lab-01.jpg)

**成功标志**　看见 Python 版本和 `vram_calculator.py` 就找对了。图中的版本号可以和你不同。

### 第二步　隔离这次练习

运行下一格。记下输出中的文件夹名，后面产生的 CSV、笔记和学习记录都会保存在这里。

```python
from tempfile import mkdtemp
work = Path(mkdtemp(prefix='practice-', dir=root))
labs = sorted(p for p in (root / 'src/labs').glob('ch0*') if p.is_dir())
print('实验目录数', len(labs))
print('本次练习目录', work.name)
```

![第 2 格运行截图，隔离这次练习](../../public/images/learning/lab-02.jpg)

**成功标志**　实验目录有 8 个，对应第 1～8 章。`practice-` 后面的随机字符每次都不同，重复运行会另建文件夹。

> **科普卡片**　Notebook 里的每个代码格都能保留变量。第一个格子里设好的 `root`，后面九个任务都会用到。重启内核后，要从头运行。第一次运行只需要 Python 和课程文件。

**如果结果不对**　如果提示找不到 `src/labs`，检查是不是下载了默认分支，或把笔记本单独放在了下载目录。把它放回含有 `src` 和 `docs` 的课程文件夹内，再重新打开。

## 任务二　算出 32K 对话需要多少显存（约 4 分钟）

[对应第 1 章](../01-first-model/01-model-intuition.md)　假设手边有一张 8 GB 显卡，想试 Qwen3.5-9B。先算一遍，再看只改一个参数能省多少。

### 第一步　把显存预算拆成三项

使用计算器的单模型接口。保持默认的 Q4_K_M 权重精度和 1.4 GB 开销预留。

```python
from src.labs.ch01_env_and_engines.vram_calculator import estimate_vram_budget
model = 'qwen3.5-9b'
base = estimate_vram_budget(model, ctx_tokens=32768)
for key in ['weights_gb', 'kv_cache_gb', 'overhead_gb', 'total_vram_gb']:
    print(key, base[key], 'GB')
```

![第 3 格运行截图，把显存预算拆成三项](../../public/images/learning/lab-03.jpg)

**成功标志**　权重 5.60、缓存 1.05、预留 1.40，合计 8.05 GB，已经超过假设的 8 GB。

### 第二步　只改 KV 缓存精度

保留上一步（第 3 格）生成的 `base`，打开 KV 量化。先猜哪一项会变化，再看结果。

```python
small = estimate_vram_budget(model, ctx_tokens=32768, kv_q8=True)
for key in ['weights_gb', 'kv_cache_gb', 'total_vram_gb']:
    print(key, base[key], '→', small[key])
print('节省约 %.2f GB' % (base['total_vram_gb'] - small['total_vram_gb']))
```

![第 4 格运行截图，只改 KV 缓存精度](../../public/images/learning/lab-04.jpg)

**成功标志**　权重不变，缓存降至 0.58 GB，总量降至 7.58 GB。估算余量只有 0.42 GB，实际部署时仍应缩短上下文并观察占用。

> **科普卡片**　权重用来保存模型参数。KV 缓存保存前面文字的部分计算结果，对话越长，通常占用越大。这里的 GB 数值来自课程计算器的估算，显卡驱动和其他应用也会占用空间。

**如果结果不对**　如果两行总数一样，检查第二次是否真的传入 `kv_q8=True`。两次都要用同一个模型、权重精度和上下文长度。

## 任务三　把四张模拟报销单整理成一张表（约 5 分钟）

[对应第 2 章](../02-connect-tools/04-workbuddy-excel-and-cron.md)　有张单据少了发票号码，另一张少了日期。怎样保留已知的金额，又提醒审核人补资料？

### 第一步　预览四份文件的去向

在新练习目录中创建样例。观察箭头两端的原文件名和预计归档位置。

```python
from src.labs.ch02_office_and_agents.init_office_sandbox import init_office_sandbox
from src.labs.ch02_office_and_agents import auto_excel_extractor as bills
office = work / 'office'
init_office_sandbox(office)
inbox = office / 'inbox_docs'
for item in bills.plan_messy_archive(inbox):
    print(item['original_name'], '→', item['proposed_path'])
```

![第 5 格运行截图，预览四份文件的去向](../../public/images/learning/lab-05.jpg)

**成功标志**　应看到四条计划。原文件仍在收件箱里，这一步没有移动它们。

### 第二步　导出 CSV，核对缺了什么

逐份读取、提取、写表，只打印需要人工补录的项目和合计。

```python
rows = [bills.extract_receipt_heuristic(f.read_text(encoding='utf-8'), f.name)
        for f in sorted(inbox.iterdir())]
csv_file = work / 'receipts.csv'
total = bills.export_receipts_csv(rows, csv_file)
for row in rows:
    if '待确认' in row['审核状态备注']:
        print(row['来源文件名'], row['审核状态备注'])
print(csv_file.name, len(rows), '笔，合计 %.2f 元' % total)
```

![第 6 格运行截图，导出 CSV，核对缺了什么](../../public/images/learning/lab-06.jpg)

**成功标志**　李四缺发票号码，赵六缺发生日期。四笔金额都已给出，合计 2833.50 元。`receipts.csv` 保存在本次练习目录。

> **科普卡片**　归档预览只列出准备移动的文件。这里用课程自带的规则提取器处理样例，你可以逐笔核对，整个过程不调用模型。

**如果结果不对**　如果没有出现两条待确认提示，请检查输入是不是 `office/inbox_docs` 内的四份样例。打开 CSV 时选 UTF-8 编码。

## 任务四　分开两道菜，准备一份能检索的笔记库（约 4 分钟）

[对应第 3 章](../03-prompt-and-rag/02-chunking-intuition.md)　为什么问西红柿炒蛋，却搜到了排骨用的冰糖？先看一次错误切分，再准备下一个任务要用的资料。

### 第一步　比较第一块包含的菜名

同一份菜谱，一次每 115 个字符切开，一次按二级标题切开。这里只打印第一块的标题。

```python
from src.labs.ch03_prompt_and_rag import recipe_chunking_lab as recipe
text = recipe.SAMPLE_RECIPES_MD
fixed = recipe.fixed_length_chunk(text, 115)
sections = recipe.markdown_heading_chunk(text)
for name, parts in [('固定长度', fixed), ('按标题', sections)]:
    print(name, [s for s in parts[0].splitlines() if s.startswith('## ')])
```

![第 7 格运行截图，比较第一块包含的菜名](../../public/images/learning/lab-07.jpg)

**成功标志**　固定长度的第一块出现两个标题。按标题切分后第一块只有西红柿炒鸡蛋。

### 第二步　创建四篇练习笔记和自测卷

换一组资料，用课程提供的四篇笔记做检索练习。测试题单独保存在 JSONL 文件中。

```python
from src.labs.ch03_prompt_and_rag.init_obsidian_vault import init_obsidian_vault
vault = work / 'vault'
seed = init_obsidian_vault(vault)
quiz = Path(seed['quiz_path']).read_text(encoding='utf-8').splitlines()
print('笔记', len(seed['notes']), '篇，题目', len(quiz), '道')
print(*sorted(p.stem for p in vault.rglob('*.md')), sep='\n')
```

![第 8 格运行截图，创建四篇练习笔记和自测卷](../../public/images/learning/lab-08.jpg)

**成功标志**　应有 4 篇笔记、10 道题，并能找到《三大标准推理引擎端口速查》。

> **科普卡片**　检索增强生成（RAG）先找资料，再让模型依据资料回答。切片会决定检索能取回多大一段原文。标题分割适合这个示例，长篇笔记还要控制每块的长度。

**如果结果不对**　看到两种切法都没有串菜时，确认使用了课程的完整示例和 115 字符的块长。不要把练习指向自己的私人笔记目录。

## 任务五　验证知识库有答案时能找到，没答案时敢留空（约 4 分钟）

[对应第 4 章](../04-mcp-and-skills/02-knowledge-mcp-server.md)　沿用上一章的资料。先查一个确定存在的词，再查一个完全不相关的词。

### 第一步　做一组命中和未命中对照

调用课程知识库的本地搜索函数。用课程中的服务名和一个无关词分别检索。

```python
from src.main_assistant_pkg import load_knowledge_mcp
kb = load_knowledge_mcp(vault)
hits = kb.search_notes('lemonade-server')
print('找到', [r['title'] for r in hits])
print('找到端口 13305', any('13305' in r['snippet'] for r in hits))
print('月球基地', kb.search_notes('月球基地'))
```

![第 9 格运行截图，做一组命中和未命中对照](../../public/images/learning/lab-09.jpg)

**成功标志**　第一条返回端口速查笔记，第二行是 `True`。最后的 `[]` 表示没找到证据，回答时应标明资料不足。

### 第二步　检查配置是否指回这份笔记

生成本地 stdio 配置，仅检查脚本与资料目录，不输出含有用户名的完整路径。

```python
from src.labs.ch04_mcp_and_skills.generate_mcp_config import build_client_mcp_json
config = build_client_mcp_json(vault)
server = config['mcpServers']['my-knowledge-vault']
entry = Path(server['args'][0])
print('入口', entry.name, entry.is_file())
print('笔记目录一致', Path(server['env']['OBSIDIAN_VAULT_PATH']) == vault.resolve())
```

![第 10 格运行截图，检查配置是否指回这份笔记](../../public/images/learning/lab-10.jpg)

**成功标志**　入口文件为 `server.py`，两次检查均为 `True`。这还没有运行 MCP 服务。

> **科普卡片**　MCP 让客户端按约定调用工具。我们先单独测试搜索函数和配置文件，确认它们指向同一份资料。连接 WorkBuddy、启动服务还要按原章操作。

**如果结果不对**　如果两个查询都返回空列表，请先回到上一步核对笔记数量。若重启过内核，先恢复 `vault` 变量。

## 任务六　核对微调数据的隐私和重复度（约 4 分钟）

[对应第 5 章](../05-fine-tune/03-office-json-sft.md)　把通知转成结构化数据前，先判断哪些信息不该进入训练集，再核对有多少种不同的练习题。

### 第一步　用虚构的通知检查脱敏

先用保留给示例的邮箱域名做实验。不要复制真实工牌、聊天记录或联系方式。

```python
from src.labs.ch05_chinese_finetune import prepare_office_sft as sft
notice = '周五前把测试报告交给实验组，联系 lab@example.org'
clean = sft.desensitize_cn_text(notice)
print(clean)
print('原邮箱仍然可见', 'lab@example.org' in clean)
```

![第 11 格运行截图，用虚构的通知检查脱敏](../../public/images/learning/lab-11.jpg)

**成功标志**　邮箱变成脱敏标记，检查结果为 `False`。周五、测试报告和实验组仍然可读。

### 第二步　比较总行数和不同输入数

生成练习数据，再把每一行的 input 放进集合去重。同时检查参考答案的三个字段。

```python
import json
train = sft.build_sft_train_file(work / 'sft')
samples = json.loads(train.read_text(encoding='utf-8'))
unique = {r['input'] for r in samples}
print('记录数', len(samples), '不同输入数', len(unique))
print('答案字段', list(json.loads(samples[0]['output'])))
```

![第 12 格运行截图，比较总行数和不同输入数](../../public/images/learning/lab-12.jpg)

**成功标志**　共 200 条记录、5 种不同输入。答案包含事项、截止时间和负责人。本步只准备了数据，没有启动微调。

> **科普卡片**　监督微调（SFT）让模型从输入和参考答案中学习。把同一题重复 40 次会增加行数，不能增加题目的多样性。用原章的独立题集做评测，才能检查模型能否迁移到新通知。

**如果结果不对**　若看到 200 行却只有 5 种输入，这是课程刻意重复种子样本的结果。换成自己的数据前还要人工复查姓名、地址、上下文和答案中的隐私。

## 任务七　读懂首字等待时间，识别一次变慢的对照（约 3 分钟）

[对应第 6 章](../06-optimize-speed/04-agent-prefix-caching.md)　同一段长资料问两次，第二次更快吗？把两组示例时间交给同一个公式，观察结果方向。

### 第一步　复算课程给的示例数据

用课程演示内置的 6420 ms 和 355 ms 计算。输出中特意保留了“示例”字样。

```python
from src.labs.ch06_quant_and_speed import prefix_cache_ttft_bench as cache
gain = cache.summarize_prefix_cache_gain(6420, 355)
print('示例数据 · 首轮 / 次轮', gain['speedup_x'], '倍')
print('示例数据 · 等待缩短', gain['reduction_pct'], '%')
```

![第 13 格运行截图，复算课程给的示例数据](../../public/images/learning/lab-13.jpg)

**成功标志**　可复算出 18.08 倍、94.5%。这是内置数字的计算结果，不代表当前电脑或 AMD 硬件的实测速度。

### 第二步　让第二轮故意慢一些

把时间换成 400 ms 和 500 ms，预判缩短比例会是什么符号。

```python
slower = cache.summarize_prefix_cache_gain(400, 500)
print('对照数据 · 倍数', slower['speedup_x'])
print('对照数据 · 缩短比例', slower['reduction_pct'], '%')
```

![第 14 格运行截图，让第二轮故意慢一些](../../public/images/learning/lab-14.jpg)

**成功标志**　倍数为 0.8，缩短比例为 −25%。也就是多等了 100 ms，比第一轮慢 25%。

> **科普卡片**　TTFT 是从发起请求到收到首个输出 token 的等待时间。首轮用时除以次轮用时得到倍数。这个指标不能替代完整回答的耗时，也不能单凭一次对比确认缓存命中。

**如果结果不对**　若输入 0 或负值会触发参数检查。实测时要保持模型、输入前缀和服务设置一致，重复多次并留存原始记录。

## 任务八　只把做过的实验写进作品集（约 4 分钟）

[对应第 7 章](../07-portfolio-resume/02-portfolio-5-pieces.md)　给报销实验和检索实验各留一条证据。一份可以复核的简短记录，比没有依据的满分指标更有用。

### 第一步　打开作品集骨架，找出预填结果

只在本次新建的练习目录生成模板。查看报告里是否已有百分数，判断这些数字来自哪里。

```python
from src.labs.ch07_portfolio_scaffold.scaffold_portfolio import create_portfolio_scaffold
template = work / 'template'
files = create_portfolio_scaffold(template, author_gpu='离线练习，硬件待测')
report = template / '04_eval_and_benchmarks/BENCHMARK_REPORT.md'
print('生成文件数', len(files))
print('报告包含预填的 100%', '100%' in report.read_text(encoding='utf-8'))
```

![第 15 格运行截图，打开作品集骨架，找出预填结果](../../public/images/learning/lab-15.jpg)

**成功标志**　这一版模板生成 6 个文件。即使从未运行模型，也能查到预填的百分数。出现 `True` 时切勿把它当成绩。

### 第二步　另存一份有证据的记录

从前几格取已算出的金额和命中数，再把生成的 CSV 放在记录旁边。每次重跑本格会刷新这两份练习输出。

```python
from shutil import copyfile
evidence = work / 'evidence'
evidence.mkdir(exist_ok=True)
copyfile(csv_file, evidence / csv_file.name)
summary = (f'模拟单据 {len(rows)} 笔，共 {total:.2f} 元。\n'
           f'检索 lemonade-server 命中 {len(hits)} 篇。\n'
           'GPU 推理、训练与性能均未实测。')
(evidence / 'README.md').write_text(summary, encoding='utf-8')
print(summary)
```

![第 16 格运行截图，另存一份有证据的记录](../../public/images/learning/lab-16.jpg)

**成功标志**　README 中应有四笔合计、一篇命中和验证范围。`evidence` 内还应保留可以逐笔核对的 CSV。

> **科普卡片**　模板中的预填数字只能示范版式。作品集要说明输入、方法、输出和验证范围。等你真正完成推理、微调或压测后，再添加设备型号、模型版本和日志。

**如果结果不对**　模板和记录放在不同的文件夹。交作业时只取 `evidence` 里的结果，避免把模板中的示例成绩或敏感路径一起发出去。

## 任务九　用会议记录练习引用证据（约 4 分钟）

[对应第 8 章](../08-fun-cases/case-09-offline-meeting-minutes.md)　从案例 09 选两句话。找出一件责任明确的任务，以及一件需要继续追问的任务。

### 第一步　让每一句话带上时间戳

用两段示例文字生成带时间的转写稿，核对哪一行出现了负责人和截止时间。

```python
from src.labs.ch08_fun_cases_kit import case09_offline_minutes as meeting
segments = [
    dict(start=0, end=4.2, text='本周五 17 点前请小张完成评测表。'),
    dict(start=4.5, end=8.8, text='再借一间教室，谁去办等会儿定。'),
]
transcript = meeting.format_whisper_segments(segments)
print(transcript)
```

![第 17 格运行截图，让每一句话带上时间戳](../../public/images/learning/lab-17.jpg)

**成功标志**　第一行同时有小张和本周五 17 点。第二行只说要借教室，没有确定负责人和截止时间。

### 第二步　检查提示词，把原话保存下来

找到处理缺项的规则。再把带时间的原话保存到第 7 章的证据目录。

```python
prompt = meeting.build_minutes_prompt(transcript, glossary=['ROCm', 'LoRA'])
print(next(line for line in prompt.splitlines() if '待确认' in line))
note = evidence / 'transcript.txt'
note.write_text(transcript, encoding='utf-8')
print('原文已保留', note.read_text(encoding='utf-8') == transcript)
```

![第 18 格运行截图，检查提示词，把原话保存下来](../../public/images/learning/lab-18.jpg)

**成功标志**　提示词应要求缺项填“待确认”，原文核对结果为 `True`。如果让你手填第二行，负责人和截止节点都应写“待确认”。

> **科普卡片**　时间戳能帮助人回听原句。这里的输入是手写片段，只运行转写格式化和提示词构建。需要模型总结时再接原章的本地服务。

**如果结果不对**　如果看不到“待确认”，先确认传给 `build_minutes_prompt` 的是完整转写稿。把“下周开会”直接填成“下周前完成”，会改变原意。

## 任务十　查硬件代号，检查最后的三个文件（约 3 分钟）

[对应第 9 章](../09-amd-ecosystem/03-hardware-dictionary-and-cloud.md)　以 RX 7800 XT 为例，从课程字典里找到架构代号。再检查练习的三个输出能否交给同学复核。

### 第一步　读出示例卡所在行的 gfx 代号

用型号在第 9 章的 Markdown 表格中查找。查询使用课程文件，不会扫描本机硬件。

```python
import re
book = root / 'docs/zh/09-amd-ecosystem/03-hardware-dictionary-and-cloud.md'
lines = book.read_text(encoding='utf-8').splitlines()
card = 'RX 7800 XT'
match = next(line for line in lines if card in line and 'gfx' in line)
print('课程字典', card, re.findall(r'gfx[0-9a-z]+', match)[0])
```

![第 19 格运行截图，读出示例卡所在行的 gfx 代号](../../public/images/learning/lab-19.jpg)

**成功标志**　这一版课程字典里对应 `gfx1101`。查表只能说明示例型号的映射关系。

### 第二步　核对交付文件

检查三份文件是否存在且非空。截图前留意输出里是否有个人信息。

```python
for name in ['README.md', 'receipts.csv', 'transcript.txt']:
    item = evidence / name
    print(name, '已写入' if item.is_file() and item.stat().st_size else '待补')
print('交付目录', evidence.relative_to(root).as_posix())
```

![第 20 格运行截图，核对交付文件](../../public/images/learning/lab-20.jpg)

**成功标志**　三行都显示“已写入”。在课程目录找到最后一行所示位置，对照原始单据和会议片段再核对一次。

> **科普卡片**　`gfx` 是 AMD GPU 的架构标识。同一条架构记录可能列出多张卡，安装时还要查对应操作系统和 ROCm 版本的官方兼容列表。

**如果结果不对**　如果查不到这张卡，检查型号的空格与大小写，再打开原章查表。如果证据不足三份，请在同一内核中从第 1 格开始依次执行，检查中间是否有报错。

## 交给同学复核

把 `evidence` 文件夹交给同伴，先不透露答案。请对方检查三件事。

- 从 `receipts.csv` 重算四笔金额，指出哪两笔缺了哪些字段。
- 读 `README.md`，分清哪些结论来自文件检索，哪些性能指标仍待验证。
- 根据 `transcript.txt` 里第二句话，解释为什么教室申请的负责人和截止时间都要填“待确认”。

如果想继续验证显存估算，可以从[环境检查](../01-first-model/02-rocm-env-setup.md)和 [llama-server](../01-first-model/03-llama-server.md) 开始。若关注微调，请接着看[如何在独立测试集上做前后对比](../05-fine-tune/04-eval-before-after.md)。

## 可选任务 · 从离线实验转到 AMD 云端

已有 AUP 账号且计划做 GPU 实验的同学可以继续。离线练习不需要启动云服务。配图来自课程的 [AUP 指南](../cloud/aup-learning-cloud.md)，这里沿用原指南的界面示例，设备和积分消耗以控制台为准。

### 第一步　选 GPU 环境

登录后，在 **Development** 下点 **Code Server GPU Environment**，确认右侧出现 **GPU Node**。

![红框内右侧是 GPU 环境，左侧是 CPU 环境](../../public/images/cloud/aup/08-code-server-select.png)

### 第二步　启动编辑器

选好 GPU 和时长，核对预计积分后点 **Launch Server**，看到网页版 VS Code 和倒计时就启动成功了。

![右栏显示所选 GPU、运行时长、预计积分和启动按钮](../../public/images/cloud/aup/09-code-server-launch.png)

### 第三步　保存并返回主页

把成果存到 `/home/jovyan`，点左下角的 **JupyterHub**，回到主页后找到 **My Server**。

![红箭头指向编辑器左下角的 JupyterHub 入口](../../public/images/cloud/aup/16-code-server-back-home.png)

### 第四步　停止服务器

点 **Stop My Server**，等绿色的 **Running** 消失后再关标签页。

![图中服务器仍在运行，红框标出停止按钮](../../public/images/cloud/aup/15-stop-my-server.png)

返回[组队学习](./index.md) · 继续[20 天云端课程](./20-day-learning-plan.md)

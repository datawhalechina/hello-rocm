---
title: 容器启动：实例配置、Notebook 与 SSH
description: AMD Radeon Cloud 实例配置、JupyterLab 网页开发、SSH 连接与模型 API 部署说明
---

# 容器启动：实例配置、Notebook 与 SSH

打开 **[Radeon Cloud 首页](https://developer.amd.com.cn/radeon/?source=91kadjjnI)** 就能直接起 GPU 容器（未注册账号请先从 [中文站登录入口](https://developer.amd.com.cn/login?source=91kadjjnI) 进入）。每个账号同一时间只能跑 **1 个** 实例；想换镜像或改磁盘配置，得先把当前实例销毁再重开。

---

## 一、启动表单怎么配

### 1. 先勾上右上角的「自定义」

首页默认把进阶选项收起来了。如果不勾 **自定义**，开出来的机器固定是 **临时工作区**——实例一销毁，里面写的代码和跑出来的权重全清零。

默认表单只剩 **部署类型 / 规格 / 镜像 / 自动销毁** 四项；只要不是随手试两行命令，建议 **先勾上右上角的「自定义」**，把下面几个关键项看清楚再点启动：

<div align="center">
  <img src="../../public/images/cloud/radeon/08-launch-default.png" alt="Radeon Cloud 默认启动界面" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

<div align="center">
  <img src="../../public/images/cloud/radeon/09-launch-customize.png" alt="勾选自定义后展开存储、资源池与模型挂载选项" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

- **部署类型**：日常写代码、跑训练选 **Notebook**（带 JupyterLab 和 SSH）；只想用 vLLM 挂一个对外接口选 **模型 API**。
- **规格与资源池状态**：常规单卡是 **1 GPU · 16 核 · 55GB**，每小时 **1 积分**。规格右上角会实时标出资源池状态（`有空闲` / `余量紧张` / `已满`，以及几秒前更新）；显示 **已满** 时现在点启动大概率失败，过一会儿再试。
- **工作区存储（开机后不能改）**：
  - **临时工作区（本地高速存储）**：节点本地盘，读写快，适合塞大数据集，但 **删机即焚**。
  - **持久化 `/workspace`**：默认 **25 GB**（部分账号还能选 100 GB，两块是独立的盘，互不相通）。**只有放在 `/workspace` 目录下的文件才会跨实例保留**；装在系统环境里的 `pip` 包和 `/root` 下的配置删机后都会重置，建议把额外依赖写进 `/workspace/requirements.txt`，每次开机重装一下。
- **资源池**：普通账号默认使用 `One-click`；若参加线下工作坊、训练营或专项比赛，系统会为账号额外开通活动指定的专属资源池，届时按实际活动指导手册切换对应的资源池即可。
- **挂载模型**：可以把平台提前准备好的公共权重只读挂到 `/models`，省得自己花时间拉权重；不需要就保持 **不挂载**。
- **自动销毁（默认就显示）**：从实例变成 **就绪** 那一刻开始硬性倒计时，不管你有没有在操作，到点直接删机。可选时长取决于资源池：`One-click` 是 **2 小时 / 8 小时 / 1 天 / 2 天**，活动资源池通常更短（例如最多 4 小时）。选项下方会直接算出「一直运行到销毁最多消耗多少积分」，跑短实验选 `2 小时` 或 `8 小时`，能防止忘关机器把积分漏光。

### 2. 镜像怎么选

平台在 2026 年底精简过一轮镜像列表，现在维护下面这几款稳定镜像（版本会随平台小幅滚动升级）：

| 镜像名 | 预装环境（以首页说明为准） | 什么时候选它 |
| :--- | :--- | :--- |
| **PyTorch · Stable** | ROCm 7.14.1 · Python 3.12 · PyTorch 2.12 | **大多数情况选这个**，跑训练、LoRA 微调、常规推理最稳 |
| **PyTorch · Latest** | ROCm 10.1.0 · Python 3.12 · PyTorch 2.14 | 需要测 ROCm 10 或新版 PyTorch 特性时用 |
| **Base** | ROCm 7.2.4 · Python 3.12 · PyTorch 2.10 | 首页默认项，做基础环境验证够用 |
| **vLLM · Stable / Latest** | ROCm 7.2.3 / 10.0.0 · PyTorch 2.13 · vLLM 0.33 | 自己手动在容器里起 `vllm serve`（可额外 `pip install -U hk-dsl` 换上 Radeon 定制加速算子） |
| **SGLang** | ROCm 7.2.4 · PyTorch 2.10 · SGLang 0.5.19 | 用 SGLang 跑推理服务 |
| **Unsloth · Fine-tuning** | ROCm 7.2.4 · PyTorch 2.10 · Unsloth Studio | 用 Unsloth 做低显存微调 |
| **llama.cpp** | ROCm 7.2.4 · llama.cpp b9766 + Unsloth | 跑 GGUF 量化模型 |
| **ComfyUI** | ROCm 7.14.1 · PyTorch 2.12 · ComfyUI 0.45 | 跑生图/生视频节点工作流 |

> **别手滑重装 `torch`**：镜像里的 PyTorch 是专门编译的 ROCm 版本。装其他库时千万别跑 `pip install torch`，也别在非 vLLM 镜像里直接 `pip install vllm`，否则默认源会把 CUDA 版 PyTorch 拉下来覆盖掉原环境，`torch.cuda.is_available()` 立马变成 `False`。

---

## 二、开机后的实例卡片

点完 **启动实例**，弹窗会走完 `Requested → Scheduling → Preparing → Starting → Ready`。池子有空卡且节点缓存过该镜像时，不到一分钟就能进；第一次拉大镜像会慢一点。

就绪后回到首页，启动表单的位置会换成当前实例的控制卡片（顶栏的状态胶囊也会同步显示实例状态和剩余时间）：

- **状态行**：实例 ID、镜像、已运行时长、已消耗积分和剩余积分，下面一行是「将于 X 自动销毁 · 剩 N 小时 N 分」。
- **延长**：快到点了还想继续跑，点倒计时旁的 **延长**。**每台实例只能延长一次**，最多再延长启动时设定的时长，也不能超过资源池上限；下拉里会写清延长到几点、最多多扣多少积分。
- **打开 JUPYTERLAB**：新开标签页进 JupyterLab（默认目录就是 `/workspace`）。
- **查看日志**：看容器调度和标准输出日志，排查启动报错全靠它。
- **SSH 命令**：等卡片显示 **SSH 已就绪** 后，点 **复制** 拿走 `ssh root@<host> -p <port>`（**注意：一定要在启动实例前先配置好 SSH 公钥**，否则卡片上不会开启 SSH，详见下方 [四、从本地终端连 SSH](#四、从本地终端连-ssh)）。
- **销毁实例**：二次确认后销毁，停止扣费。

<div align="center">
  <img src="../../public/images/cloud/radeon/20-instance-card.png" alt="实例就绪后的首页控制卡片" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

---

## 三、用浏览器 Notebook（JupyterLab）

点 **打开 JUPYTERLAB** 进到网页版 JupyterLab。页面最上方有一条 Radeon Cloud 自己的状态栏，实时显示 `Workspace` 用量、GPU / 显存 / 内存 / CPU 占用、开机时长（Runtime）和已扣积分（Consumed Credits），右上角是 **Help** 和红色的 **Delete instance** 销毁按钮。

<div align="center">
  <img src="../../public/images/cloud/radeon/21-jupyterlab-ui.png" alt="JupyterLab 界面与顶部资源状态栏" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

进去之后建议先开个终端（**File → New → Terminal**）敲两行命令验一下卡：

```bash
# 看显卡型号、温度和显存大小
rocm-smi
rocm-smi --showmeminfo vram

# 确认 PyTorch 能调到 ROCm（接口名依然叫 torch.cuda，打出 True 就对了）
python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available())"
```

用 JupyterLab 有两个容易踩的小坑：

- **长任务别直接挂在单元格里**：网页关掉或者断网重连后，单元格输出可能断掉。跑几个小时的微调时，去 Terminal 里用 `nohup python train.py > /workspace/train.log 2>&1 &` 挂后台，再用 `tail -f /workspace/train.log` 看进度。
- **别拿 `nproc` 设线程数**：容器里敲 `nproc` 看到的是整台物理宿主机的核数，不是分给你的核数。设 DataLoader `num_workers` 或编译 `-j` 参数时，按你选的规格（比如 **16**）来填，填太大反而卡死。

---

## 四、从本地终端连 SSH

> **顺序不能反**：必须在**启动实例之前**先把 SSH 公钥加进控制台设置里。没配公钥就开出来的实例不会装 SSH，后补公钥也没用，只能删了重开。

### 1. 填好公钥

本地如果还没有密钥，打开终端（Windows PowerShell / macOS / Linux 都一样）生成一对：

```bash
ssh-keygen -t ed25519 -C "radeon-cloud"
cat ~/.ssh/id_ed25519.pub
```

复制打出来的那一行 `ssh-ed25519 AAAA...`（注意是 `.pub` 公钥，别粘私钥，也别多粘换行），打开右上角个人菜单 → **[设置](https://developer.amd.com.cn/radeon/settings?source=91kadjjnI)** → **SSH 密钥** → **新建 SSH 密钥** 保存。最多能存 10 把公钥，配好一次以后每次开机都会自动注入。

<div align="center">
  <img src="../../public/images/cloud/radeon/11-settings-ssh.png" alt="在设置页面添加 SSH 公钥" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

### 2. 登录与传文件

开机后等卡片上「正在配置 SSH — 请稍后再连接」变成 **SSH 已就绪**，复制命令直连（默认用户是 `root`）。这段时间 JupyterLab 已经能用，不用干等：

```bash
# 终端登录
ssh root@<host> -p <port>

# 往容器 /workspace 传文件（scp 指定端口是大写 -P）
scp -P <port> ./data.tar.gz root@<host>:/workspace/
```

每个新实例都会生成新的主机密钥，而平台分配的端口会复用。重开实例后如果碰上 `REMOTE HOST IDENTIFICATION HAS CHANGED` 报错，按卡片提示清掉旧指纹再连就行：

```bash
ssh-keygen -R "[<host>]:<port>"
```

如果卡片显示 **SSH 配置失败**，Notebook 不受影响：可以按卡片里链接的 SSH 指南在 JupyterLab 终端里自己装 `openssh-server`，或者直接换 Base、PyTorch、vLLM、SGLang、ComfyUI 这类自带 SSH 服务的镜像重开。

嫌每次复制主机和端口麻烦的话，也可以在本地装官方命令行工具 `amd-oneclick-sdk`：

```bash
python3 -m pip install amd-oneclick-sdk
rcc auth login
rcc instance add-key
rcc instance create
rcc instance ssh
```

### 3. 关于 VS Code Remote-SSH 的限制

目前平台出于安全限制，**默认关掉了 SSH 端口转发与隧道（`AllowTcpForwarding no`）**。`ssh -L / -R / -D` 打不通，所以像 VS Code Remote-SSH、Cursor、JetBrains Gateway 这类靠 SSH 隧道在后台转发端口的远程 IDE 默认连不上（会一直卡在初始化 Server）。日常建议直接用本地终端 `ssh` 配合 `scp` / `rsync` / Git 同步代码，或者在网页端 JupyterLab 里改代码。

---

## 五、附：不开 Notebook，直接挂独占「模型 API」

如果 Token Factory 里没有你要的模型，或者你想自己改 vLLM 启动参数、独占整张卡的吞吐，可以把首页的 **部署类型** 切成 **模型 API**：

- **选公共模板**：如果 **模型** 下拉里有平台配好的模板，选中后命令和规格都替你填好了；目前公共模板为空时，页面会提示「暂无公共模板，请使用自定义模型」。
- **跑自定义模型**：点 **自定义模型**，在 **模型来源** 里选 `Hugging Face（镜像）` 或 `ModelScope`（选 ModelScope 时平台会先装客户端），再在 **vLLM 启动命令** 里写一行监听在 **8000 端口** 的命令（平台网关固定把流量转给容器内的 `8000` 端口，改别的端口外部访问不到）：

```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct --host 0.0.0.0 --port 8000 --served-model-name Qwen2.5-0.5B-Instruct
```

实例就绪后，卡片上会直接给出专属的 `Base URL` 和 `sk-` 开头的临时密钥（跟 Token Factory 的 `rc-` 密钥不是一回事）。请求直接打进你的 vLLM 进程，没有每分钟请求次数限制。注意模型 API 的 **自动销毁** 默认是 **不自动销毁**，只要开着就按每小时 1 积分计费，测完一定手动销毁。

<div align="center">
  <img src="../../public/images/cloud/radeon/10-launch-model-api.png" alt="切换部署类型为模型 API" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

<div align="center">
  <img src="../../public/images/cloud/radeon/22-modelapi-endpoint.png" alt="模型 API 就绪后展示的专属接口地址与临时密钥" width="760" style="max-width: 760px; width: 100%; height: auto;" />
</div>

---

## 六、附：参加活动，用口令免积分开机

参加 AMD 线下工作坊、训练营等活动时，主办方会给一个口令。打开顶部导航 **社区 → [活动](https://developer.amd.com.cn/radeon/community/event?source=91kadjjnI)**，找到你参加的场次，输入口令点 **启动**，就会按活动预设的镜像和规格开机。

- **不消耗积分**：活动实例不从你的积分余额里扣。
- **时长固定**：每个场次会写明自动删除时间（例如启动 2 小时后），到点直接删机，重要结果及时下载。
- **同样占用实例名额**：账号下已有实例在跑时，要先销毁再用口令启动。

<div align="center">
  <img src="../../public/images/cloud/radeon/24-community-event.png" alt="社区活动页面：选择场次并输入口令启动" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

---

上一页：[← 算力获取：注册、登录与积分兑换](./radeon-compute-credits.md) ｜ 下一页：[作品集：Datawhale × AMD 合作项目 →](./radeon-templates.md)

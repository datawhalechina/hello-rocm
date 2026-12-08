---
title: AMD Radeon Cloud 使用指南
description: AMD Radeon Cloud（开发者云）模块导航与上手入口
---

# AMD Radeon Cloud（开发者云）

登录与注册入口：<https://developer.amd.com.cn/login?source=91kadjjnI> ｜ 控制台直达：<https://developer.amd.com.cn/radeon/?source=91kadjjnI>

手头没有 AMD 显卡，或者不想折腾本地 Linux 驱动时，可以直接用这台云端环境跑 ROCm。底层显卡主要是 **AMD Radeon PRO W7900D**，国内网络直连，既能开带 GPU 的 JupyterLab / SSH 容器，也能不开容器直接调在线模型 API。

<div align="center">

<a href="https://developer.amd.com.cn/login?source=91kadjjnI"><img src="https://img.shields.io/badge/%F0%9F%9A%80_AMD_Radeon_Cloud-立即登录-ed1941?logo=amd&logoColor=white&labelColor=1a1a1a&style=for-the-badge" height="44" alt="立即登录 AMD Radeon Cloud" /></a>
&nbsp;&nbsp;
<a href="https://developer.amd.com.cn/radeon/?source=91kadjjnI"><img src="https://img.shields.io/badge/Radeon_Cloud-进入控制台-00a3e0?logo=amd&logoColor=white&labelColor=1a1a1a&style=for-the-badge" height="44" alt="进入 Radeon Cloud 控制台" /></a>

<br />

<img src="../../public/images/qr-radeon-cloud.png" alt="扫码登录 AMD Radeon Cloud" width="200" style="max-width: 200px; width: 100%; height: auto;" />

**微信 / 浏览器扫码直达**

<https://developer.amd.com.cn/login?source=91kadjjnI>

</div>

---

## 模块导航

控制台分上下两栏：顶栏右侧是 **实例状态胶囊**（显示是否有实例在跑、离自动销毁还剩多久）、**站内信**、深浅色与中英文切换，以及个人菜单（**积分与用量 / 设置 / 新手指引**）；下方导航栏是 **首页**（开实例）、**作品集**（原模板库）、**TOKEN FACTORY**、**社区 → 活动**。文档按实际操作顺序拆成四篇：

| 章节 | 解决什么问题 |
| :--- | :--- |
| **[1. 算力获取：注册、登录与积分兑换](./radeon-compute-credits.md)** | 怎么领初始 100 开发者积分、活动 `DP-` 券码在哪兑、怎么按 **1 积分 = 1 小时** 换成云平台算力，以及在哪看实例记录 |
| **[2. 容器启动：实例配置、Notebook 与 SSH](./radeon-containers.md)** | 镜像怎么选、自动销毁与「延长」怎么用、怎么挂 **持久化 `/workspace`**、浏览器 JupyterLab 和本地 SSH 怎么连、活动口令怎么免积分开机 |
| **[3. 作品集：Datawhale × AMD 合作项目](./radeon-templates.md)** | 免配环境直接启动 **Hello ROCm**、**Hello GPU**、**Every Embodied（ROCm 具身策略复刻）**、**How-Agentic（从零开始设计智能体）** 等合作项目 |
| **[4. Token Factory：在线模型与 API 用量](./radeon-token-factory.md)** | 不开容器，拿 `rc-` 密钥免费调 16 款模型（Qwen4、DeepSeek-V4.1、Gemma 4、MiniCPM 等），以及每日 `pts` 配额与限流规则 |

<div align="center">
  <img src="../../public/images/cloud/radeon/08-launch-default.png" alt="AMD Radeon Cloud 控制台首页" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

---

## 第一次用怎么选？

先去 [算力获取与积分兑换](./radeon-compute-credits.md) 把中文站的开发者积分换成云平台积分（单卡 `1 GPU · 16 核 · 55GB` 每小时扣 1 积分），然后看你要干什么：

- **跟着 Datawhale 教程做实验**：别自己在首页选空镜像。直接进 [作品集](./radeon-templates.md) 搜 `Datawhale` 或 `How-Agentic`，点 **一键启动**，代码仓库、分支和依赖都已经配好了。
- **跑自己的训练或微调代码**：在首页勾选右上角 **自定义**，把工作区改成 **持久化 `/workspace`** 再启动，详见 [容器启动与连接](./radeon-containers.md)。默认是临时盘，实例一删文件就没了。
- **只想调大模型写代码或跑 Agent**：不用开 GPU 实例，直接去 [Token Factory](./radeon-token-factory.md) 复制 API Key，每天有免费额度。

> **随手删实例**：实例只要处于运行状态就会按小时扣积分，哪怕 Jupyter 里什么都没跑。用完记得回首页点 **销毁实例**；启动时选好的 **自动销毁** 时长是最后一道保险。

---

## 文档与问题反馈

- **Radeon Cloud 官方文档（英文）**：<https://amd-aim.github.io/radeon-cloud-docs/>
- **问题反馈表单**：控制台底部点击 [去提问](https://developer.amd.com.cn/feedbackform?source=91kadjjnI)
- **支持邮箱**：`member-service@mail.developer.amd.com.cn`
- **端侧 APU 环境（内测）**：如果想测 Ryzen AI Max+ 395 的核显与 XDNA 2 NPU，见另一篇 [AUP Learning Cloud 使用指南](./aup-learning-cloud.md)

---
title: 算力获取：注册、登录与积分兑换
description: AMD AI 开发者计划中文站注册登录、开发者积分获取与 Radeon Cloud 算力充值流程
---

# 算力获取：注册、登录与积分兑换

Radeon Cloud 中国区的账号和 **[AMD AI 开发者计划中文站](https://developer.amd.com.cn/?source=91kadjjnI)** 绑定，但两边的积分不自动划转。实际流程分两步：先在中文站拿「开发者积分」换出一串卡券字符，再去 Radeon Cloud 控制台把这串字符充成「云平台积分」。

---

## 一、先分清页面上的三种数字

刚进平台很容易把中文站积分、云平台积分和模型点数混为一谈：

| 页面上显示的名字 | 在哪看 | 怎么来 | 有什么用 |
| :--- | :--- | :--- | :--- |
| **开发者积分** | [中文站首页](https://developer.amd.com.cn/?source=91kadjjnI) | 新注册默认送 **100 分**；上 AI 学院课程、参加活动或填 `DP-` 券码 | **不会过期**；按 **1 分 = 1 小时** 兑换算力卡券 |
| **积分（Credits）** | 云控制台右上角 → `积分与用量` | 粘贴上面兑出的算力卡券入账 | **到账后 90 天内有效**；开单卡 GPU 实例每小时扣 1 分，开 Token Factory 双倍档每天扣 1 分 |
| **用量（pts）** | `TOKEN FACTORY` / `积分与用量` | 每天北京时间 **00:00** 自动刷新免费额度 | **不扣上面的云平台积分**；只用来记当天免费 API 调了多少量 |

---

## 二、注册与登录

打开 <https://developer.amd.com.cn/login?source=91kadjjnI>（或扫描下方二维码）注册登录。加入计划免费，也不要求本地有 AMD 硬件，但平台查重较严，限制**一人一号**。

<div align="center">
  <img src="../../public/images/qr-radeon-cloud.png" alt="扫码登录 AMD Radeon Cloud" width="200" style="max-width: 200px; width: 100%; height: auto;" />
</div>

- **手机号 / 邮箱验证码登录**：最省事，国内 `+86` 手机号收短信即可登录。
- **第三方与扫码登录**：支持页面下方的**微信扫码**，也能直接绑定 **魔搭社区（ModelScope）、GitHub、CSDN** 账号。
- **进入云控制台**：中文站登录成功后，点顶部导航栏 **开发空间 → Radeon开发者云**，或直接打开 <https://developer.amd.com.cn/radeon/?source=91kadjjnI>。登录态会自动带过去，右上角出现你的用户名就算成功了。

<div align="center">
  <img src="../../public/images/cloud/radeon/01-login.png" alt="AMD AI 开发者计划登录页" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

<div align="center">
  <img src="../../public/images/cloud/radeon/02-portal-home.png" alt="AMD AI 开发者计划中文站首页与个人积分" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

---

## 三、初始 100 分用完了去哪攒？

新号注册完默认有 **100 开发者积分**（够单卡跑 100 小时）。后续不够用了有三个来源：

- **做站内任务升级**：在中文站首页个人卡片点 **查看资料** 补全信息，或者点 **升级规则** 看 AI 学院课程对应的加分项。
- **开发者积分补给站**（<https://developer.amd.com.cn/points/devpoints?source=91kadjjnI>）：参加了 AMD AI DevDay、高校工作坊或比赛（比如具身挑战赛、GOSIM）之后，可以在这里提交参与记录等审核加分；如果现场拿到了 `DP-XXXX-XXXX-XXXX` 券码，也在同一个页面填进去直接兑成开发者积分。
- **魔搭社区活动**：AMD 和魔搭不定期有联合任务，绑定中文站账号后按活动页要求提交即可拿额外算力。

<div align="center">
  <img src="../../public/images/cloud/radeon/03-portal-points-entry.png" alt="中文站首页兑取算力与积分补给站入口" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

<div align="center">
  <img src="../../public/images/cloud/radeon/05-points-supply.png" alt="开发者积分补给站页面" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

---

## 四、把积分充进 Radeon Cloud（两步操作）

### 第 1 步：去中文站换出卡券字符串

1. 打开中文站的 **[兑取算力页面](https://developer.amd.com.cn/points/redeem?source=91kadjjnI)**（首页点 **兑取算力 →** 也能进）。
2. 点 **立即兑换**，填想换的小时数，确认兑换。
3. 在弹窗或页面底部的 **兑换历史 → 查看云算力券** 里，把生成的那一长串字符**完整复制**下来。

这里有几条硬限制要注意：

- **每天最多换 20 分**：**1 开发者积分 = 1 小时算力**，单账号每天上限 20 分（20 小时）。如果要跑几天的长实验，记得提前几天分批换好。
- **卡券 30 天过期**：换出来的字符串不记名、丢了不补，**30 天内不充进云平台就会作废**（看下图底部的历史记录，超时会直接变成「该兑换已过期」）。换完顺手充掉最稳妥。

<div align="center">
  <img src="../../public/images/cloud/radeon/04-points-redeem.png" alt="中文站开发者积分兑换算力卡券页面" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

### 第 2 步：回云控制台充值

1. 打开云控制台右上角个人菜单，进 **[积分与用量](https://developer.amd.com.cn/radeon/activity?source=91kadjjnI)**。
2. 点 **兑换积分** 按钮。
3. 输入框里写着 `RDN-XXXX-XXXX-XXXX` 的浅色示例，**不用管那个格式**，直接把刚才复制的一整串长字符粘进去，点 **兑换**。
4. 一般几秒钟余额就会刷新（官方说明最慢 5 分钟内），充进去的算力积分**有效期 90 天**。

同一页往下是 **实例记录** 表：每台实例的 ID、起止时间、运行时长、**耗费积分** 和 **结束原因**（手动销毁 / 到期销毁 / 积分不足销毁 / 启动失败 / 异常销毁）。对账或者排查「机器怎么没了」都先看这里；每次兑换的结果也会留在 **兑换记录** 里。

> **Token Factory 也从这里拿额度**：新版把 GPU 实例和 Token Factory 的「积分兑换」档放进了同一个积分余额。另外，**第一次创建 Token Factory API 密钥前，必须先在本页成功兑换过一次积分**（数量不限），这是平台防批量注册的限制。

<div align="center">
  <img src="../../public/images/cloud/radeon/06-credits-usage.png" alt="Radeon Cloud 积分与用量页面" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

<div align="center">
  <img src="../../public/images/cloud/radeon/07-redeem-dialog.png" alt="兑换积分弹窗" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

---

## 五、扣费逻辑与兑换失败排查

- **按整点向上扣费**：实例变成 `Ready` 后一两分钟内就会扣掉第 1 小时的积分；之后每跨入新的一小时再扣 1 分。比如开机试了 9 分钟就删，扣 1 分；跑了 4 小时 9 分钟，扣 5 分。
- **没积分会自动删机**：余额扣光时运行中的实例会被直接回收，重要权重平时要存进持久化 `/workspace`。
- **提示兑换码无效怎么办？** 九成是这四个原因之一：复制时漏了首尾字符、卡券放了超过 30 天、已经充过一次，或者不小心登到了国际站（中文站的券只能充在 <https://developer.amd.com.cn/radeon/?source=91kadjjnI>）。另外可以去 [设置页](https://developer.amd.com.cn/radeon/settings?source=91kadjjnI) 底部看一眼，确保 **AMDAI 账号** 显示为 **已绑定**。

---

下一页：[容器启动：实例配置、Notebook 与 SSH →](./radeon-containers.md)

# ACCEPTANCE — `hello-rocm 2.0` 分章节配套实战实验箱（`src/labs/`）整体验收台账

> **执行阶段**：6A 工作流 — 阶段 5（Automate） & 阶段 6（Assess 终验通过）  
> **任务名称**：`v2-course-expansion`（模块 A：分章节配套实战实验箱）  
> **工作分支**：`dev_1.0`（`master` 分支保持 `78a6f19` 未动）

---

## 一、原子任务完成总表

| 任务编号 | 原子任务名称 | 核心交付物 | 单测与门控结果 | 验收状态 |
|:---:|:---|:---|:---|:---|
| **Task 1** | 测试优先：编写 `tests/test_labs_v2.py` 全套单测 | `tests/test_labs_v2.py` | 8 大综合测试全覆盖 | ✅ 已完成 |
| **Task 2** | 实现第 1～4 章配套实验箱模块 | `src/labs/ch01_env_and_engines/`、`ch02_office_and_agents/`、`ch03_prompt_and_rag/`、`ch04_mcp_and_skills/` | 正常/边界/防越界异常全部 `OK` | ✅ 已完成 |
| **Task 3** | 实现第 5～8 章微调配方、测试集与案例工具箱 | `src/labs/ch05_chinese_finetune/`（含 20 题测试集与 3 份 YAML）、`ch06_quant_and_speed/`、`ch07_portfolio_scaffold/`、`ch08_fun_cases_kit/` | 隐私脱敏、`WeClone` 聚合与评测兼容全部 `OK` | ✅ 已完成 |
| **Task 4** | 编写实验箱总索引并串联主线教材入口 | `src/labs/README.md`、`README.md`、`docs/zh/01~08/index.md` | 全站 57 页路由与相对链接校验 `OK` | ✅ 已完成 |
| **Task 5** | 阶段 6 整体验收与推送 | `FINAL_v2-course-expansion.md`、`TODO_v2-course-expansion.md` | **总计 17 项单测 100% `OK`** | ✅ 已完成 |

---

## 二、阶段 6 整体验收核查清单

- [x] **所有选定需求（模块 A）100% 实现**：第 1～8 章均拥有独立命名空间与开箱即跑实验脚本、模拟数据、独立评测集与 YAML 配方。
- [x] **测试先行与边界覆盖**：`test_course_v2.py`（9 项）+ `test_labs_v2.py`（8 项）合计 **17 项自动化测试全部通过**。
- [x] **安全与编码规范**：所有沙箱工具强制执行 `is_relative_to()` 边界检查；五件套脚手架自动注入 `.gitignore` 屏蔽 `.env` 与大权重文件；代码与教材零冲突、零技术债。

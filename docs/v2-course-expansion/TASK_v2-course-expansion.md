# TASK — `hello-rocm 2.0` 分章节配套实战实验箱原子任务计划

> **当前阶段**：6A 工作流 — 阶段 3 & 4：Atomize & Approve  
> **任务名称**：`v2-course-expansion`

---

## 一、原子任务依赖关系图

```mermaid
flowchart LR
    T1["Task 1 (测试先行)<br/>编写 tests/test_labs_v2.py<br/>覆盖 ch01~ch08 全部契约"] --> T2["Task 2 (底座与办公)<br/>实现 ch01 ~ ch04 实验箱<br/>(显存账/办公沙箱/菜谱切分/MCP生成)"]
    T1 --> T3["Task 3 (微调加速与案例)<br/>实现 ch05 ~ ch08 实验箱<br/>(脱敏/WeClone聚合/YAML/脚手架/播客纪要)"]
    T2 & T3 --> T4["Task 4 (集成与文档串联)<br/>编写 src/labs/README.md<br/>更新根目录 README 与各章入口"]
    T4 --> T5["Task 5 (阶段 6 终验)<br/>全跑 test_labs_v2 + test_course_v2<br/>输出 ACCEPTANCE / FINAL / TODO"]
```

---

## 二、原子任务契约明细

| 任务编号 | 原子任务名称 | 输入契约 | 输出交付物 | 独立验收标准 |
|:---:|:---|:---|:---|:---|
| **Task 1** | 测试优先：编写 `src/labs` 全套单元测试 | `DESIGN_v2-course-expansion.md` 接口定义 | `tests/test_labs_v2.py` | 覆盖 `ch01~ch08` 正常路径、空边界与恶意越界异常 |
| **Task 2** | 实现第 1～4 章实验箱模块 | Task 1 测试用例与第 1～4 章教材规范 | `src/labs/__init__.py`、`ch01_env_and_engines/`、`ch02_office_and_agents/`、`ch03_prompt_and_rag/`、`ch04_mcp_and_skills/` | `TestLabsCh01ToCh04` 全部单测变绿，CLI `--help` / `--demo` 正常运行 |
| **Task 3** | 实现第 5～8 章实验箱、测试集与 YAML 配方 | Task 1 测试用例、`eval_before_after_zh.py` 格式要求 | `ch05_chinese_finetune/`（含 `data/office_json_test.jsonl` 与 3 个 `.yaml`）、`ch06_quant_and_speed/`、`ch07_portfolio_scaffold/`、`ch08_fun_cases_kit/` | `TestLabsCh05ToCh08` 全部单测变绿，`office_json_test.jsonl` 兼容主线评测器 |
| **Task 4** | 编写实验箱总索引并串联主线教材 | Task 2 & Task 3 产物 | `src/labs/README.md`，更新 `README.md` 及 `docs/zh/01~08/index.md` 实验箱指引 | `tests/test_course_v2.py` 全站零死链断言 100% 通过 |
| **Task 5** | 阶段 6（Assess）整体验收与推送 | 全部代码与文档变更 | `ACCEPTANCE_v2-course-expansion.md`、`FINAL_v2-course-expansion.md`、`TODO_v2-course-expansion.md` | 双测试套件 100% `OK`，推送 `origin/dev_1.0` 且 `master` 保持不变 |

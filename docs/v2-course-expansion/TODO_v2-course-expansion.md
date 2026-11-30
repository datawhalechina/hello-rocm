# TODO — `hello-rocm 2.0` 后续可选拓展模块与上线待办清单

> 当前 **57 篇中文核心教材 + `src/labs/ch01~ch08` 全套配套实验箱 + 17 项自动化测试门控** 已全部在 `dev_1.0` 分支就绪。以下为对齐阶段识别出的其余可选拓展模块与发布操作指引，供后续按需推进：

---

## 一、后续可选继续推进的课程周边模块

1. **可选模块 B：升级 `docs/zh/learning/` 组队共学营 2.0 课表与闯关题库**
   - 将现有 `20-day-learning-plan.md` 中的 1.0 纯云端旧课表升级为匹配 2.0 十章主线（含 WorkBuddy 大师 PPT、Obsidian RAG、知识管理 MCP、`AMD Quark` 与 `src/labs/` 打卡命令）的新版共学营课表与助教验收卡。
2. **可选模块 D：根目录英文与协作周边文档净空 + CI 自动门控 + 最新大纲 PDF**
   - 清理根目录 `README_en.md`、`CONTRIBUTING.md`、`CONTRIBUTING_en.md` 与 `docs-readme/*` 中遗留的 `00-environment ~ 05-amd-yes` 旧链接；
   - 在 `.github/workflows/deploy.yml` 中增加一行 `PYTHONPATH=. python3 -m unittest discover -s tests -p "test_*.py" -v`，实现每次提交自动跑全站死链与实验箱单测；
   - 重新导出包含 57 篇定稿目录与 `src/labs/` 实验箱说明的最新宣发版 PDF。
3. **可选模块 C：英文版 `docs/en/00-guide ~ 09-amd-ecosystem` 国际课程同步构建**
   - 面向海外 AMD 社区开发者同步翻译构建完整英文版教程站。

---

## 二、正式上线合并操作指引（`dev_1.0 -> master`）

待审阅确认后，执行以下命令即可合并上线并触发 GitHub Pages 自动构建发布：

```bash
npm install && npm run docs:build
git checkout master
git merge --no-ff dev_1.0 -m "release: launch hello-rocm 2.0 textbook tutorials and companion labs"
git push origin master
```

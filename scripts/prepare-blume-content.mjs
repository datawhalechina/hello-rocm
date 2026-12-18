#!/usr/bin/env node
/**
 * 无损同步脚本：将 docs/zh 与 docs/en 中的 VitePress Markdown 文档
 * 转换为 Blume 兼容的 .blume-content/*.mdx 与目录 meta.ts，
 * 并建立根目录 public -> docs/public 符号链接。
 *
 * 原有 docs/zh/*.md、docs/en/*.md、docs/public 与 tests/ 均保持原位不动。
 */

import {
  existsSync,
  lstatSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { dirname, join, posix, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, "..");
const DOCS_ROOT = join(REPO_ROOT, "docs");
const ZH_ROOT = join(DOCS_ROOT, "zh");
const EN_ROOT = join(DOCS_ROOT, "en");
const PUBLIC_TARGET = join(DOCS_ROOT, "public");
const PUBLIC_LINK = join(REPO_ROOT, "public");
const CONTENT_OUT = join(REPO_ROOT, ".blume-content");

// 章节与独立分组元数据（对齐原 docs/.vitepress/config.mts）
const GROUP_META = {
  "00-guide": {
    title: "第 0 章｜导读与体验旅程",
    icon: "compass",
    order: 1,
    collapsed: false,
  },
  "01-first-model": {
    title: "第 1 章｜环境配置与三大引擎部署",
    icon: "cpu",
    order: 2,
    collapsed: false,
  },
  "02-connect-tools": {
    title: "第 2 章｜办公先行：WorkBuddy 与 Qoder",
    icon: "briefcase",
    order: 3,
    collapsed: true,
  },
  "03-prompt-and-rag": {
    title: "第 3 章｜提示词闯关与个人知识库",
    icon: "book-open",
    order: 4,
    collapsed: true,
  },
  "04-mcp-and-skills": {
    title: "第 4 章｜知识管理 MCP 与 Skills",
    icon: "blocks",
    order: 5,
    collapsed: true,
  },
  "05-fine-tune": {
    title: "第 5 章｜第一次中文模型微调",
    icon: "sparkles",
    order: 6,
    collapsed: true,
  },
  "06-optimize-speed": {
    title: "第 6 章｜AMD 量化对比与自动加速",
    icon: "zap",
    order: 7,
    collapsed: true,
  },
  "07-portfolio-resume": {
    title: "第 7 章｜作品集与简历成果锻造",
    icon: "award",
    order: 8,
    collapsed: true,
  },
  "08-fun-cases": {
    title: "第 8 章｜15 篇趣味实战案例超市",
    icon: "flask-conical",
    order: 9,
    collapsed: true,
  },
  "09-amd-ecosystem": {
    title: "第 9 章｜AMD 优秀项目与资源百宝箱",
    icon: "boxes",
    order: 10,
    collapsed: true,
  },
  learning: {
    title: "组队学习与 20 天计划",
    icon: "users",
    order: 11,
    collapsed: true,
  },
  cloud: {
    title: "云算力平台指南",
    icon: "cloud",
    order: 12,
    collapsed: true,
  },
};

// 对齐 docs/.vitepress/config.mts 的精炼侧边栏标题与顺序
const PAGE_SIDEBAR_OVERRIDES = {
  "00-guide/index.md": { label: "0.1~0.2 为什么装本地 AI 与六站旅程", order: 0 },
  "00-guide/03-hardware-and-cloud.md": { label: "0.3 3分钟硬件体检、模型选型与云算力", order: 1 },
  "00-guide/04-roadmap-and-skill.md": { label: "0.4 课程全景地图、导流表与伴学 Skill", order: 2 },

  "01-first-model/index.md": { label: "导览：四大主体模型全景档案", order: 0 },
  "01-first-model/01-model-intuition.md": { label: "1.1 参数量、量化精度与显存占用模型", order: 1 },
  "01-first-model/02-rocm-env-setup.md": { label: "1.2 ROCm 10.0.0 与基础环境完整配置", order: 2 },
  "01-first-model/03-llama-server.md": { label: "1.3 引擎一：llama-server (:8080)", order: 3 },
  "01-first-model/04-lemonade-server.md": { label: "1.4 引擎二：lemonade-server (:13305)", order: 4 },
  "01-first-model/05-vllm-server.md": { label: "1.5 引擎三：vLLM (:8000) 与横评导流", order: 5 },

  "02-connect-tools/index.md": { label: "2.1 OpenAI 兼容接口与安全沙箱规范", order: 0 },
  "02-connect-tools/02-workbuddy-setup.md": { label: "2.2.1 接入 WorkBuddy 与五大避坑指南", order: 1 },
  "02-connect-tools/03-workbuddy-dashi-ppt.md": { label: "2.2.2 实战一：dashi-ppt-skill 大师 PPT", order: 2 },
  "02-connect-tools/04-workbuddy-excel-and-cron.md": { label: "2.2.3 实战二与三：AI 自动填表与定时任务", order: 3 },
  "02-connect-tools/05-qoder-ide.md": { label: "2.3 接入 Qoder 全离线 AI 编程 IDE", order: 4 },
  "02-connect-tools/06-codex-and-toy-cli.md": { label: "2.4 接入 Codex CLI 与解剖百行 toy-cli", order: 5 },

  "03-prompt-and-rag/index.md": { label: "导览：提示词 vs RAG 决策边界", order: 0 },
  "03-prompt-and-rag/01-prompt-6-levels.md": { label: "3.1 提示词闯关：6 关驯服本地模型", order: 1 },
  "03-prompt-and-rag/02-chunking-intuition.md": { label: "3.2 RAG 流水线与文档分块对比实验", order: 2 },
  "03-prompt-and-rag/03-workbuddy-obsidian-rag.md": { label: "3.3~3.4 WorkBuddy + Obsidian 双链知识库", order: 3 },

  "04-mcp-and-skills/index.md": { label: "4.1 ReAct 范式与 MCP 协议架构", order: 0 },
  "04-mcp-and-skills/02-knowledge-mcp-server.md": { label: "4.2 实战：可共享「知识管理 MCP」", order: 1 },
  "04-mcp-and-skills/03-custom-office-skill.md": { label: "4.3 SKILL.md 省显存原理与办公技能", order: 2 },
  "04-mcp-and-skills/04-safety-guardrails.md": { label: "4.4 四道安全护栏与助手 v2.0 验收", order: 3 },

  "05-fine-tune/index.md": { label: "5.1 微调决策树与纯中文技术栈", order: 0 },
  "05-fine-tune/02-lora-and-ruozhiba.md": { label: "5.2 LoRA 低秩微调原理与中文破冰实验", order: 1 },
  "05-fine-tune/03-office-json-sft.md": { label: "5.3 主线：中文群通知 JSON 抽取微调", order: 2 },
  "05-fine-tune/04-eval-before-after.md": { label: "5.4 自建中文测试集微调前后客观评测", order: 3 },
  "05-fine-tune/05-weclone-and-xhs.md": { label: "5.5 WeClone 微信分身与小红书种草体", order: 4 },

  "06-optimize-speed/index.md": { label: "6.1 两阶段瓶颈与 TraceLens 体检", order: 0 },
  "06-optimize-speed/02-quark-before-after.md": { label: "6.2 AMD Quark 单模型量化前后对比", order: 1 },
  "06-optimize-speed/03-zero-cpp-operators.md": { label: "6.3 零 C++ 唤醒 @torch.compile 与 AITER", order: 2 },
  "06-optimize-speed/04-agent-prefix-caching.md": { label: "6.4 前缀缓存、投机解码与异构加速", order: 3 },
  "06-optimize-speed/05-hyperloom-auto-opt.md": { label: "6.5 Hyperloom 与 AMD Skills 自动寻优", order: 4 },

  "07-portfolio-resume/index.md": { label: "7.1 写下你的本地 AI 改造成功故事", order: 0 },
  "07-portfolio-resume/02-portfolio-5-pieces.md": { label: "7.2 个人 AI 作品集「五件套」打包指南", order: 1 },
  "07-portfolio-resume/03-star-resume-interview.md": { label: "7.3 STAR 简历模板、面试真题与深造驿站", order: 2 },

  "08-fun-cases/index.md": { label: "全景选菜矩阵与新手试学机制", order: 0 },
  "08-fun-cases/case-01-dashi-ppt.md": { label: "Case 01 大师 PPT 一键出可编辑课件", order: 1 },
  "08-fun-cases/case-02-auto-excel-archive.md": { label: "Case 02 AI 零幻觉填表与文件夹归档", order: 2 },
  "08-fun-cases/case-03-scheduled-office.md": { label: "Case 03 AI 定时任务日常办公值守", order: 3 },
  "08-fun-cases/case-04-local-deep-research.md": { label: "Case 04 全本地万字深度调研报告专家", order: 4 },
  "08-fun-cases/case-05-paper-review-ppt.md": { label: "Case 05 多篇英文论文横评直出组会 PPT", order: 5 },
  "08-fun-cases/case-06-pdf-math-translate.md": { label: "Case 06 双语公式图表零损精翻神器", order: 6 },
  "08-fun-cases/case-07-obsidian-knowledge-mcp.md": { label: "Case 07 Obsidian 双链与可共享知识库 MCP", order: 7 },
  "08-fun-cases/case-08-podcast-and-weclone.md": { label: "Case 08 复习讲义秒变双人播客与分身联动", order: 8 },
  "08-fun-cases/case-09-offline-meeting-minutes.md": { label: "Case 09 全离线保密会议与网课纪要神器", order: 9 },
  "08-fun-cases/case-10-live2d-voice-tutor.md": { label: "Case 10 桌面 Live2D 实时英语口语陪练", order: 10 },
  "08-fun-cases/case-11-qoder-offline-ide.md": { label: "Case 11 Qoder 全离线内网重构与单测", order: 11 },
  "08-fun-cases/case-12-codex-and-toy-cli.md": { label: "Case 12 Codex 终端修 Bug 与魔改 toy-cli", order: 12 },
  "08-fun-cases/case-13-travel-planner-browser.md": { label: "Case 13 高德 MCP 智能旅行规划与网页操控", order: 13 },
  "08-fun-cases/case-14-openclaw-hub.md": { label: "Case 14 OpenClaw 24h 全隐私飞书管家中枢", order: 14 },
  "08-fun-cases/case-15-minesweeper-and-game-ai.md": { label: "Case 15 扫雷挑战赛、Minecraft 与跑团剧场", order: 15 },
  "08-fun-cases/_CASE_TEMPLATE.md": { label: "附：五要素标准案例贡献模板", order: 16 },

  "09-amd-ecosystem/index.md": { label: "9.1 AMD 官方明星开源项目全景巡礼", order: 0 },
  "09-amd-ecosystem/02-research-and-industry-cases.md": { label: "9.2 前沿科研与工业案例精讲", order: 1 },
  "09-amd-ecosystem/03-hardware-dictionary-and-cloud.md": { label: "9.3 全系 AMD gfx 硬件大字典与算力福利", order: 2 },

  "learning/index.md": { label: "hello-rocm 组队学习", order: 0 },
  "learning/20-day-learning-plan.md": { label: "20 天纯云端组队学习计划", order: 1 },

  "cloud/amd-radeon-cloud.md": { label: "AMD Radeon Cloud 使用指南", order: 0 },
  "cloud/aup-learning-cloud.md": { label: "AUP Learning Cloud 使用指南", order: 1 },
};

function ensurePublicSymlink() {
  if (existsSync(PUBLIC_LINK)) {
    const stat = lstatSync(PUBLIC_LINK);
    if (stat.isSymbolicLink()) {
      rmSync(PUBLIC_LINK);
    } else {
      throw new Error(
        `Refusing to overwrite non-symlink directory/file at ${PUBLIC_LINK}`
      );
    }
  }
  symlinkSync(relative(REPO_ROOT, PUBLIC_TARGET), PUBLIC_LINK, "dir");
}

function splitFrontmatter(raw) {
  if (!raw.startsWith("---\n") && !raw.startsWith("---\r\n")) {
    return { frontmatterRaw: "", body: raw };
  }
  const normalized = raw.replace(/\r\n/g, "\n");
  const endIdx = normalized.indexOf("\n---\n", 4);
  if (endIdx === -1) {
    return { frontmatterRaw: "", body: normalized };
  }
  return {
    frontmatterRaw: normalized.slice(4, endIdx),
    body: normalized.slice(endIdx + 5),
  };
}

function parseSimpleYamlScalars(yamlStr) {
  const result = {};
  for (const line of yamlStr.split("\n")) {
    const m = line.match(/^([A-Za-z0-9_-]+):\s*(.+)$/);
    if (!m) continue;
    let val = m[2].trim();
    if (
      (val.startsWith('"') && val.endsWith('"')) ||
      (val.startsWith("'") && val.endsWith("'"))
    ) {
      val = val.slice(1, -1);
    }
    result[m[1]] = val;
  }
  return result;
}

function cleanTitleText(text) {
  return text
    .replace(/^#+\s*/, "")
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .trim();
}

function extractFirstHeading(body) {
  let inFence = false;
  for (const line of body.split("\n")) {
    if (/^\s*(`{3,}|~{3,})/.test(line)) {
      inFence = !inFence;
      continue;
    }
    if (inFence) continue;
    const m = line.match(/^#\s+(.+)$/);
    if (m) {
      return cleanTitleText(m[1]);
    }
  }
  return "";
}

function toPosixSlug(relMdPath) {
  const clean = relMdPath.replace(/\\/g, "/").replace(/\.md$/, "");
  if (clean === "index") return "";
  if (clean.endsWith("/index")) return clean.slice(0, -"/index".length);
  return clean;
}

function normalizeInternalUrl(rawTarget, currentRelMdPath, isEnLocale) {
  const [pathAndQuery, hashPart] = rawTarget.split("#");
  const hash = hashPart ? `#${hashPart}` : "";
  const trimmed = pathAndQuery.trim();
  if (
    !trimmed ||
    trimmed.startsWith("http://") ||
    trimmed.startsWith("https://") ||
    trimmed.startsWith("mailto:") ||
    trimmed.startsWith("tel:")
  ) {
    return rawTarget;
  }

  // Static public assets from /images or relative ../../public/images/...
  if (trimmed.includes("/public/")) {
    const idx = trimmed.indexOf("/public/");
    return `${trimmed.slice(idx + "/public".length)}${hash}`;
  }
  if (
    trimmed.startsWith("/images/") ||
    trimmed.startsWith("/atlas/") ||
    trimmed.startsWith("/files/")
  ) {
    return `${trimmed}${hash}`;
  }

  // Absolute /zh/... links -> default locale (root)
  if (trimmed === "/zh" || trimmed === "/zh/") {
    return `/${hash}`;
  }
  if (trimmed.startsWith("/zh/")) {
    let route = trimmed.slice(3); // keep leading /
    if (route.length > 1 && route.endsWith("/")) {
      route = route.slice(0, -1);
    }
    route = route.replace(/\.md$/, "");
    if (route.endsWith("/index")) {
      route = route.slice(0, -"/index".length) || "/";
    }
    return `${route}${hash}`;
  }

  if (trimmed === "/") {
    return isEnLocale ? "/en" : "/";
  }

  if (trimmed.startsWith("/")) {
    return `${trimmed}${hash}`;
  }

  // Relative link inside docs/zh or docs/en
  const curDir = posix.dirname(currentRelMdPath.replace(/\\/g, "/"));
  const resolved = posix.normalize(posix.join(curDir, trimmed));
  if (resolved.startsWith("public/")) {
    return `/${resolved.slice("public/".length)}${hash}`;
  }
  if (
    resolved.endsWith(".md") ||
    !posix.basename(resolved).includes(".")
  ) {
    let slug = resolved.replace(/\.md$/, "");
    if (slug === "index") {
      return `${isEnLocale ? "/en" : "/"}${hash}`;
    }
    if (slug.endsWith("/index")) {
      slug = slug.slice(0, -"/index".length);
    }
    const prefix = isEnLocale ? "/en" : "";
    return `${prefix}/${slug.replace(/^\/+/, "")}${hash}`;
  }

  return `${trimmed}${hash}`;
}

function cssStringToJsxStyle(cssText) {
  const entries = [];
  for (const decl of cssText.split(";")) {
    const trimmed = decl.trim();
    if (!trimmed) continue;
    const colonIdx = trimmed.indexOf(":");
    if (colonIdx === -1) continue;
    const rawKey = trimmed.slice(0, colonIdx).trim();
    const rawVal = trimmed.slice(colonIdx + 1).trim();
    const camelKey = rawKey.replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
    entries.push(`${camelKey}: ${JSON.stringify(rawVal)}`);
  }
  return `style={{ ${entries.join(", ")} }}`;
}

function transformInlineSegment(segment, currentRelMdPath, isEnLocale) {
  let out = segment;

  // 1. Convert single-$ LaTeX math (only when containing LaTeX commands/operators) to $$...$$
  // Avoid matching shell vars like $HOME, $env:..., $BOX
  out = out.replace(
    /(?<!\$)\$(?!\$)([^\n$]+?)\$(?!\$)/g,
    (full, expr) => {
      const hasLatex =
        /\\[A-Za-z]+|[_^]\{|[A-Za-z0-9]\s*\\times\s*[A-Za-z0-9]/.test(expr);
      if (!hasLatex) return full;
      return `$$${expr}$$`;
    }
  );

  // 1b. Escape bare % inside $$...$$ so KaTeX does not treat rest of math as comment
  out = out.replace(/\$\$([\s\S]*?)\$\$/g, (full, expr) => {
    const escaped = expr.replace(/(?<!\\)%/g, "\\%");
    return `$$${escaped}$$`;
  });

  // 2. Convert bare autolinks <https://...> to [url](url)
  out = out.replace(/<(https?:\/\/[^\s>]+)>/g, "[$1]($1)");

  // 3. Convert inline HTML style="..." to JSX style={{ ... }}
  out = out.replace(/\bstyle="([^"]+)"/g, (_, css) =>
    cssStringToJsxStyle(css)
  );

  // 4. Close unclosed void HTML tags (<br>, <hr>, <img ...>)
  const deployBase = (process.env.BLUME_BASE || "").replace(/\/+$/, "");
  out = out.replace(/<(br|hr)\b([^>/]*?)>/gi, "<$1$2 />");
  out = out.replace(/<img\b([^>]*?)\s*\/?>/gi, (full, attrs) => {
    const fixedAttrs = attrs.replace(
      /\bsrc="([^"]+)"/i,
      (_, src) => {
        const normalized = normalizeInternalUrl(src, currentRelMdPath, isEnLocale);
        const withBase =
          deployBase &&
          normalized.startsWith("/") &&
          !normalized.startsWith("//") &&
          normalized !== deployBase &&
          !normalized.startsWith(`${deployBase}/`)
            ? `${deployBase}${normalized}`
            : normalized;
        return `src="${withBase}"`;
      }
    );
    return `<img${fixedAttrs} />`;
  });

  // 5. Rewrite Markdown links & images [text](target) / ![alt](target)
  out = out.replace(
    /(!?\[[^\]]*\])\(([^)\s]+)(\s+"[^"]*")?\)/g,
    (full, label, target, titlePart) => {
      const nextTarget = normalizeInternalUrl(
        target,
        currentRelMdPath,
        isEnLocale
      );
      return `${label}(${nextTarget}${titlePart || ""})`;
    }
  );

  return out;
}

function transformLineOutsideInlineCode(line, currentRelMdPath, isEnLocale) {
  // Split by inline code spans `...` (or ``...``)
  const parts = line.split(/(`+[^`]*`+)/g);
  return parts
    .map((part, idx) =>
      idx % 2 === 1
        ? part
        : transformInlineSegment(part, currentRelMdPath, isEnLocale)
    )
    .join("");
}

const GITHUB_ALERT_META = {
  TIP: { kind: "tip", zhTitle: "通俗理解", enTitle: "Tip" },
  NOTE: { kind: "note", zhTitle: "补充说明", enTitle: "Note" },
  IMPORTANT: { kind: "info", zhTitle: "重要提示", enTitle: "Important" },
  WARNING: { kind: "warning", zhTitle: "注意事项", enTitle: "Warning" },
  CAUTION: { kind: "danger", zhTitle: "风险警示", enTitle: "Caution" },
};

function convertGithubAlertBlock(lines, startIdx, currentRelMdPath, isEnLocale) {
  const firstMatch = lines[startIdx].match(
    /^>\s*\[!(TIP|NOTE|WARNING|IMPORTANT|CAUTION)\]\s*(.*)$/i
  );
  if (!firstMatch) return null;

  const alertKey = firstMatch[1].toUpperCase();
  const meta = GITHUB_ALERT_META[alertKey] || GITHUB_ALERT_META.NOTE;
  let title = cleanTitleText((firstMatch[2] || "").trim());

  const bodyLines = [];
  let idx = startIdx + 1;
  while (idx < lines.length) {
    const lineMatch = lines[idx].match(/^>(?:\s?(.*))?$/);
    if (!lineMatch) break;
    bodyLines.push(lineMatch[1] ?? "");
    idx += 1;
  }

  // Drop leading/trailing blank lines inside alert body before title inspection
  while (bodyLines.length > 0 && bodyLines[0].trim() === "") {
    bodyLines.shift();
  }
  while (bodyLines.length > 0 && bodyLines[bodyLines.length - 1].trim() === "") {
    bodyLines.pop();
  }

  if (!title && bodyLines.length > 0) {
    const firstBody = bodyLines[0];
    const standaloneBold = firstBody.match(/^\*\*([^*]+)\*\*[：:]?\s*$/);
    const inlineBold = firstBody.match(/^\*\*([^*]+)\*\*[：:]\s*(.+)$/);
    if (standaloneBold) {
      title = cleanTitleText(standaloneBold[1]);
      bodyLines.shift();
      while (bodyLines.length > 0 && bodyLines[0].trim() === "") {
        bodyLines.shift();
      }
    } else if (inlineBold) {
      title = cleanTitleText(inlineBold[1]);
      bodyLines[0] = inlineBold[2];
    }
  }

  if (!title) {
    title = isEnLocale ? meta.enTitle : meta.zhTitle;
  }
  const safeTitle = title.replace(/"/g, "”");

  const transformedInner = [];
  let innerFence = false;
  let innerFenceMarker = "";
  for (const rawInner of bodyLines) {
    const fenceMatch = rawInner.match(/^\s*(`{3,}|~{3,})/);
    if (fenceMatch) {
      const ch = fenceMatch[1][0];
      if (!innerFence) {
        innerFence = true;
        innerFenceMarker = ch.repeat(3);
      } else if (rawInner.trim().startsWith(innerFenceMarker)) {
        innerFence = false;
        innerFenceMarker = "";
      }
      transformedInner.push(rawInner);
      continue;
    }
    if (innerFence) {
      transformedInner.push(rawInner);
      continue;
    }
    transformedInner.push(
      transformLineOutsideInlineCode(rawInner, currentRelMdPath, isEnLocale)
    );
  }

  return {
    nextIndex: idx,
    outputLines: [
      `:::${meta.kind}{title="${safeTitle}"}`,
      ...transformedInner,
      ":::",
    ],
  };
}

function transformMarkdownBody(body, currentRelMdPath, isEnLocale) {
  const lines = body.replace(/\r\n/g, "\n").split("\n");
  const out = [];
  let inFence = false;
  let fenceMarker = "";
  let inDirective = false;

  for (let i = 0; i < lines.length; i++) {
    const rawLine = lines[i];
    const fenceMatch = rawLine.match(/^\s*(`{3,}|~{3,})/);
    if (fenceMatch) {
      const markerChar = fenceMatch[1][0];
      if (!inFence) {
        inFence = true;
        fenceMarker = markerChar.repeat(fenceMatch[1].length);
      } else if (rawLine.trim().startsWith(fenceCharOnly(fenceMarker))) {
        inFence = false;
        fenceMarker = "";
      }
      out.push(rawLine);
      continue;
    }

    if (inFence) {
      out.push(rawLine);
      continue;
    }

    // GitHub Alerts: > [!TIP] ... -> :::tip{title="..."} ... :::
    const alertBlock = convertGithubAlertBlock(
      lines,
      i,
      currentRelMdPath,
      isEnLocale
    );
    if (alertBlock) {
      if (out.length > 0 && out[out.length - 1].trim() !== "") {
        out.push("");
      }
      out.push(...alertBlock.outputLines);
      if (
        alertBlock.nextIndex < lines.length &&
        lines[alertBlock.nextIndex].trim() !== ""
      ) {
        out.push("");
      }
      i = alertBlock.nextIndex - 1;
      continue;
    }

    // VitePress containers: ::: warning 标题 -> :::warning[标题]
    const dirOpen = rawLine.match(
      /^:::\s*(warning|tip|info|danger|note|details)(?:\s+(.*))?$/i
    );
    if (dirOpen) {
      inDirective = true;
      const rawKind = dirOpen[1].toLowerCase();
      const kind = rawKind === "details" ? "note" : rawKind;
      const title = (dirOpen[2] || "").trim();
      out.push(title ? `:::${kind}[${title}]` : `:::${kind}`);
      continue;
    }

    if (inDirective && /^:::\s*$/.test(rawLine)) {
      inDirective = false;
      out.push(":::");
      continue;
    }

    out.push(transformLineOutsideInlineCode(rawLine, currentRelMdPath, isEnLocale));
  }

  return out.join("\n").trimStart();
}

function fenceCharOnly(marker) {
  return marker[0].repeat(3);
}

function parseHomeFrontmatter(fmRaw) {
  const lines = fmRaw.split("\n");
  const hero = { name: "hello-rocm", text: "", tagline: "", actions: [] };
  const features = [];
  let section = "";
  let subSection = "";
  let currentItem = null;

  const unquote = (s) => {
    const t = s.trim();
    if (
      (t.startsWith('"') && t.endsWith('"')) ||
      (t.startsWith("'") && t.endsWith("'"))
    ) {
      return t.slice(1, -1);
    }
    return t;
  };

  for (const line of lines) {
    if (/^hero:\s*$/.test(line)) {
      section = "hero";
      subSection = "";
      continue;
    }
    if (/^features:\s*$/.test(line)) {
      if (currentItem && subSection === "actions") {
        hero.actions.push(currentItem);
      }
      currentItem = null;
      section = "features";
      subSection = "";
      continue;
    }
    if (section === "hero") {
      if (/^\s{2}actions:\s*$/.test(line)) {
        subSection = "actions";
        continue;
      }
      if (/^\s{2}image:\s*$/.test(line)) {
        subSection = "image";
        continue;
      }
      if (subSection === "actions") {
        const dash = line.match(/^\s{4}-\s+([a-zA-Z0-9_-]+):\s*(.*)$/);
        if (dash) {
          if (currentItem) hero.actions.push(currentItem);
          currentItem = { [dash[1]]: unquote(dash[2]) };
          continue;
        }
        const prop = line.match(/^\s{6}([a-zA-Z0-9_-]+):\s*(.*)$/);
        if (prop && currentItem) {
          currentItem[prop[1]] = unquote(prop[2]);
          continue;
        }
      } else if (subSection === "") {
        const prop = line.match(/^\s{2}([a-zA-Z0-9_-]+):\s*(.*)$/);
        if (prop) {
          hero[prop[1]] = unquote(prop[2]);
        }
      }
    } else if (section === "features") {
      const dash = line.match(/^\s{2}-\s+([a-zA-Z0-9_-]+):\s*(.*)$/);
      if (dash) {
        if (currentItem) features.push(currentItem);
        currentItem = { [dash[1]]: unquote(dash[2]) };
        continue;
      }
      const prop = line.match(/^\s{4}([a-zA-Z0-9_-]+):\s*(.*)$/);
      if (prop && currentItem) {
        currentItem[prop[1]] = unquote(prop[2]);
      }
    }
  }
  if (currentItem && section === "features") {
    features.push(currentItem);
  } else if (currentItem && section === "hero" && subSection === "actions") {
    hero.actions.push(currentItem);
  }
  return { hero, features };
}

const FEATURE_ICONS = [
  "cpu",
  "briefcase",
  "brain",
  "wrench",
  "zap",
  "award",
];

function stripLeadingEmoji(text) {
  return text
    .replace(/^[\p{Emoji_Presentation}\p{Extended_Pictographic}\uFE0F\u200D\s]+/gu, "")
    .trim();
}

function buildHomeMdx(raw, isEnLocale) {
  const { frontmatterRaw, body } = splitFrontmatter(raw);
  const { hero, features } = parseHomeFrontmatter(frontmatterRaw);

  const title = isEnLocale
    ? "hello-rocm Documentation"
    : "hello-rocm 文档";
  const description = hero.tagline || hero.text;

  const startLinksMd = hero.actions
    .map((act) => {
      let link = normalizeInternalUrl(
        act.link || "/",
        "index.md",
        isEnLocale
      );
      if (!isEnLocale && act.text === "English" && link === "/") {
        link = "/en";
      }
      const cleanLabel = stripLeadingEmoji(act.text || "") || act.text;
      return `[${cleanLabel}](${link})`;
    })
    .join("\n");

  const skillSection = isEnLocale
    ? `<Prompt description="hello-rocm Skill — Copy this prompt into any AI tool that supports Skills, Rules, or Agent configs to load src/hello-rocm-skill automatically." actions={["copy"]}>
  Use src/hello-rocm-skill in the current repository as the hello-rocm Skill. If your tool supports Skills, Rules, or Agent configuration, install or load it in the appropriate place (such as .claude/skills, .cursor/skills, or .agents/skills), then use that Skill to help me learn, deploy, and troubleshoot AMD ROCm.
</Prompt>`
    : `<Prompt description="hello-rocm Skill · 把本项目一键交给你的 AI 助手（复制粘贴给支持 Skills / Rules / Agent 配置的 AI 工具，自动加载 src/hello-rocm-skill）" actions={["copy"]}>
  请使用当前仓库的 src/hello-rocm-skill 作为 hello-rocm Skill；如果你的工具支持 Skills、Rules 或 Agent 配置，请把它安装或加载到合适位置（例如 .claude/skills、.cursor/skills 或 .agents/skills），然后根据该 Skill 帮我学习、部署和排查 AMD ROCm。
</Prompt>`;

  const featureCardsMdx = features
    .map((feat, idx) => {
      const href = normalizeInternalUrl(
        feat.link || "/",
        "index.md",
        isEnLocale
      );
      const icon = FEATURE_ICONS[idx % FEATURE_ICONS.length];
      const cleanTitle = stripLeadingEmoji(feat.title || "") || feat.title;
      return `  <Card title=${JSON.stringify(cleanTitle)} href=${JSON.stringify(href)} icon=${JSON.stringify(icon)} arrow>${feat.details}</Card>`;
    })
    .join("\n");

  const trackCardsMdx = isEnLocale
    ? `  <Card title="Core Track (Ch 0–6)" href="/00-guide" icon="compass" arrow>From hardware check and ROCm 10 setup to local inference engines, WorkBuddy office automation, RAG, MCP, LoRA fine-tuning, and Quark acceleration.</Card>
  <Card title="15 Fun Cases (Ch 8)" href="/08-fun-cases" icon="flask-conical" arrow>Hands-on templates covering PPT generation, Excel extraction, local deep research, bilingual PDF translation, meeting minutes, and desktop agents.</Card>
  <Card title="AMD Ecosystem & Cloud (Ch 9)" href="/09-amd-ecosystem" icon="cloud" arrow>Explore official AMD open-source projects, gfx hardware dictionary, free Radeon Cloud / AUP Learning Cloud compute, and 20-day study plans.</Card>`
    : `  <Card title="入门主线（第 0～6 章）" href="/00-guide" icon="compass" arrow>从 3 分钟硬件体检、ROCm 10 与三大引擎部署，一路通关 WorkBuddy 办公、知识管理 MCP、中文 LoRA 微调与 Quark 量化加速。</Card>
  <Card title="15 大趣味实战案例（第 8 章）" href="/08-fun-cases" icon="flask-conical" arrow>覆盖大师 PPT、零幻觉填表、深度调研、公式精翻、离线会议纪要、Live2D 陪练与 OpenClaw 管家的五要素标准案例。</Card>
  <Card title="AMD 生态与免费云算力（第 9 章）" href="/09-amd-ecosystem" icon="cloud" arrow>一站速查全系 gfx 硬件架构、AMD 明星开源项目、Radeon Cloud / AUP 高校免费算力与 20 天纯云端组队打卡课表。</Card>`;

  const quickIndexMd = isEnLocale
    ? `**Engines & Office**: [llama-server](/01-first-model/03-llama-server) · [lemonade-server](/01-first-model/04-lemonade-server) · [vLLM](/01-first-model/05-vllm-server) · [WorkBuddy Setup](/02-connect-tools/02-workbuddy-setup) · [dashi-ppt-skill](/02-connect-tools/03-workbuddy-dashi-ppt) · [Qoder IDE](/02-connect-tools/05-qoder-ide) · [Codex CLI](/02-connect-tools/06-codex-and-toy-cli)

**Fine-tuning & Optimization**: [LoRA Ruozhiba](/05-fine-tune/02-lora-and-ruozhiba) · [JSON SFT](/05-fine-tune/03-office-json-sft) · [AMD Quark](/06-optimize-speed/02-quark-before-after) · [AITER & torch.compile](/06-optimize-speed/03-zero-cpp-operators) · [Hyperloom](/06-optimize-speed/05-hyperloom-auto-opt)

**Cloud & Community**: [AMD Radeon Cloud](/cloud/amd-radeon-cloud) · [AUP Learning Cloud](/cloud/aup-learning-cloud) · [Study Camp](/learning) · [20-Day Plan](/learning/20-day-learning-plan) · [ROCm Atlas](/atlas/rocm/index.html)`
    : `**引擎与办公直达**：[\`llama-server\`](/01-first-model/03-llama-server) · [\`lemonade-server\`](/01-first-model/04-lemonade-server) · [\`vLLM\`](/01-first-model/05-vllm-server) · [WorkBuddy 接入](/02-connect-tools/02-workbuddy-setup) · [大师 PPT 实战](/02-connect-tools/03-workbuddy-dashi-ppt) · [自动填表与定时任务](/02-connect-tools/04-workbuddy-excel-and-cron) · [Qoder IDE](/02-connect-tools/05-qoder-ide) · [Codex CLI](/02-connect-tools/06-codex-and-toy-cli)

**RAG、微调与加速**：[6 关提示词](/03-prompt-and-rag/01-prompt-6-levels) · [Obsidian 双链知识库](/03-prompt-and-rag/03-workbuddy-obsidian-rag) · [知识管理 MCP](/04-mcp-and-skills/02-knowledge-mcp-server) · [LoRA 微调破冰](/05-fine-tune/02-lora-and-ruozhiba) · [AMD Quark 量化对比](/06-optimize-speed/02-quark-before-after) · [Hyperloom 自动寻优](/06-optimize-speed/05-hyperloom-auto-opt)

**云算力与作品集**：[AMD Radeon Cloud](/cloud/amd-radeon-cloud) · [AUP Learning Cloud](/cloud/aup-learning-cloud) · [组队学习营](/learning) · [20 天云端课表](/learning/20-day-learning-plan) · [作品集五件套](/07-portfolio-resume/02-portfolio-5-pieces) · [ROCm 软件栈图谱](/atlas/rocm/index.html)`;

  const transformedBody = transformMarkdownBody(
    body,
    "index.md",
    isEnLocale
  );

  const lines = [
    "---",
    `title: ${JSON.stringify(title)}`,
    `description: ${JSON.stringify(description)}`,
    "mode: custom",
    "---",
    "",
    `<div class="hr-home">`,
    `<div class="hr-intro">`,
    `<div>`,
    "",
    `# ${hero.name || "hello-rocm"}`,
    "",
    `${hero.text} ${hero.tagline}`,
    "",
    `<div class="hr-start">`,
    "",
    startLinksMd,
    "",
    `</div>`,
    `</div>`,
    "",
    `![hello-rocm](/images/logo.png)`,
    "",
    `</div>`,
    "",
    isEnLocale ? "## Learning Tracks" : "## 文档分区",
    "",
    `<CardGroup cols={3}>`,
    trackCardsMdx,
    `</CardGroup>`,
    "",
    isEnLocale ? "## Core Capabilities & Practice" : "## 核心能力与实战直达",
    "",
    `<CardGroup cols={3}>`,
    featureCardsMdx,
    `</CardGroup>`,
    "",
    quickIndexMd,
    "",
    isEnLocale ? "## One-Click AI Study Skill" : "## 一键接入 AI 伴学 Skill",
    "",
    skillSection,
    "",
    transformedBody,
    "",
    `</div>`,
    "",
  ];

  return lines.join("\n");
}

function stripLeadingH1(body) {
  const lines = body.replace(/\r\n/g, "\n").split("\n");
  let idx = 0;
  while (idx < lines.length && lines[idx].trim() === "") {
    idx += 1;
  }
  if (idx < lines.length && /^#\s+.+$/.test(lines[idx])) {
    idx += 1;
    while (idx < lines.length && lines[idx].trim() === "") {
      idx += 1;
    }
    return lines.slice(idx).join("\n");
  }
  return body;
}

const CHAPTER_HEADER_OVERRIDES = {
  "00-guide/index.md": {
    title: "第 0 章｜欢迎来到本地 AI 世界",
    description: "课程导读与你的成长旅程",
  },
  "01-first-model/index.md": {
    title: "第 1 章｜跑通你的第一个本地大模型",
    description: "ROCm 10 环境与三大标准引擎部署",
  },
  "02-connect-tools/index.md": {
    title: "第 2 章｜零代码办公与编程先行",
    description: "把本地大模型接进 WorkBuddy、Qoder 与 Codex",
  },
  "03-prompt-and-rag/index.md": {
    title: "第 3 章｜让助手读懂你：提示词与 RAG",
    description: "6 级提示词工程与私人笔记库 RAG 实战",
  },
  "04-mcp-and-skills/index.md": {
    title: "第 4 章｜让助手长出手脚：MCP 与 Skills",
    description: "把个人知识库做成可共享 MCP 与自定义 Skills",
  },
  "05-fine-tune/index.md": {
    title: "第 5 章｜亲手做第一次中文模型微调",
    description: "能力不够？LoRA 实战与自建测试集客观评测",
  },
  "06-optimize-speed/index.md": {
    title: "第 6 章｜AMD 量化对比与自动加速",
    description: "速度不够？AMD Quark 量化对比、零 C++ 算子加速与 Hyperloom 自动寻优",
  },
  "07-portfolio-resume/index.md": {
    title: "第 7 章｜作品集打包与高分简历锻造",
    description: "收获时刻：写下你的成功故事、打包五件套作品集与锻造高分简历",
  },
  "08-fun-cases/index.md": {
    title: "第 8 章｜15 篇趣味实战案例超市",
    description: "学以致用：15 篇独立五要素趣味实战案例（办公置顶 · 覆盖 8 大场景）",
  },
  "09-amd-ecosystem/index.md": {
    title: "第 9 章｜AMD 开源生态与硬件百宝箱",
    description: "拓展视野：AMD 官方明星开源项目、前沿行业案例与全系硬件百宝箱",
  },
};

function visualCharWidth(str) {
  let width = 0;
  for (const ch of str) {
    width += ch.charCodeAt(0) <= 0x7f ? 0.56 : 1;
  }
  return width;
}

function splitLongHeading(headingTitle) {
  if (visualCharWidth(headingTitle) <= 25) {
    return { title: headingTitle, subtitle: "" };
  }

  let main = headingTitle;
  let subParts = [];

  // 1. Split on em-dash separator (" —— ") used in Case 01~15
  const dashIdx = main.indexOf(" —— ");
  if (dashIdx !== -1) {
    subParts.unshift(main.slice(dashIdx + 4).trim());
    main = main.slice(0, dashIdx).trim();
  }

  // 2. Extract trailing parenthetical note if still too wide
  if (visualCharWidth(main) > 25) {
    const parenMatch = main.match(/^(.+?)[（(]([^（）()]+)[）)]\s*$/);
    if (parenMatch && visualCharWidth(parenMatch[1].trim()) >= 12) {
      subParts.unshift(parenMatch[2].trim());
      main = parenMatch[1].trim();
    }
  }

  // 3. Split on colon ("：" or ": ") when left side is a substantive heading
  if (visualCharWidth(main) > 25) {
    const colonMatch = main.match(/^(.+?)(?:：|:\s+)(.+)$/);
    if (colonMatch && visualCharWidth(colonMatch[1].trim()) >= 9) {
      subParts.unshift(colonMatch[2].trim());
      main = colonMatch[1].trim();
    }
  }

  // 4. Split on " & " or last "、" if still slightly wider than one line
  if (visualCharWidth(main) > 26) {
    const ampIdx = main.indexOf(" & ");
    if (ampIdx !== -1 && visualCharWidth(main.slice(0, ampIdx)) >= 12) {
      subParts.unshift(main.slice(ampIdx + 3).trim());
      main = main.slice(0, ampIdx).trim();
    } else {
      const pauseIdx = main.lastIndexOf("、");
      if (pauseIdx !== -1 && visualCharWidth(main.slice(0, pauseIdx)) >= 12) {
        subParts.unshift(main.slice(pauseIdx + 1).trim());
        main = main.slice(0, pauseIdx).trim();
      }
    }
  }

  return {
    title: main,
    subtitle: subParts.filter(Boolean).join(" · "),
  };
}

function buildStandardPageMdx(raw, relMdPath, isEnLocale) {
  const { frontmatterRaw, body } = splitFrontmatter(raw);
  const scalars = parseSimpleYamlScalars(frontmatterRaw);
  const headingTitle = extractFirstHeading(body);
  const override = !isEnLocale ? CHAPTER_HEADER_OVERRIDES[relMdPath] : undefined;

  let title =
    scalars.title || headingTitle || posix.basename(relMdPath, ".md");
  let description = scalars.description || "";

  if (override) {
    title = override.title;
    description = override.description;
  } else if (!scalars.title && headingTitle) {
    const split = splitLongHeading(headingTitle);
    title = split.title;
    if (!description && split.subtitle) {
      description = split.subtitle;
    }
  }

  const slug = toPosixSlug(relMdPath);
  const sidebarOverride = PAGE_SIDEBAR_OVERRIDES[relMdPath];

  const fmLines = ["---", `title: ${JSON.stringify(title)}`];
  if (description) {
    fmLines.push(`description: ${JSON.stringify(description)}`);
  }
  if (slug) {
    fmLines.push(`slug: ${JSON.stringify(slug)}`);
  }
  if (sidebarOverride) {
    fmLines.push("sidebar:");
    fmLines.push(`  label: ${JSON.stringify(sidebarOverride.label)}`);
    fmLines.push(`  order: ${sidebarOverride.order}`);
  }
  fmLines.push("---", "");

  const bodyWithoutLeadingH1 = stripLeadingH1(body);
  const transformedBody = transformMarkdownBody(
    bodyWithoutLeadingH1,
    relMdPath,
    isEnLocale
  );

  return `${fmLines.join("\n")}\n${transformedBody}\n`;
}

function walkMarkdownFiles(rootDir, baseDir = rootDir) {
  const files = [];
  if (!existsSync(rootDir)) return files;
  for (const entry of readdirSync(rootDir, { withFileTypes: true })) {
    if (entry.name.startsWith(".")) continue;
    const full = join(rootDir, entry.name);
    if (entry.isDirectory()) {
      files.push(...walkMarkdownFiles(full, baseDir));
    } else if (entry.isFile() && entry.name.endsWith(".md")) {
      files.push(relative(baseDir, full).replace(/\\/g, "/"));
    }
  }
  return files.sort();
}

function writeMetaFiles() {
  // Root meta.ts controlling top-level section ordering
  const rootMeta = `import { defineMeta } from "blume";

export default defineMeta({
  directory: "none",
  pages: [
    "index",
    "00-guide",
    "01-first-model",
    "02-connect-tools",
    "03-prompt-and-rag",
    "04-mcp-and-skills",
    "05-fine-tune",
    "06-optimize-speed",
    "07-portfolio-resume",
    "08-fun-cases",
    "09-amd-ecosystem",
    "learning",
    "cloud",
  ],
});
`;
  writeFileSync(join(CONTENT_OUT, "meta.ts"), rootMeta, "utf-8");

  for (const [dirName, meta] of Object.entries(GROUP_META)) {
    const dirOut = join(CONTENT_OUT, dirName);
    if (!existsSync(dirOut)) continue;
    const metaContent = `import { defineMeta } from "blume";

export default defineMeta({
  title: ${JSON.stringify(meta.title)},
  icon: ${JSON.stringify(meta.icon)},
  order: ${meta.order},
  collapsed: ${meta.collapsed},
  directory: "none",
});
`;
    writeFileSync(join(dirOut, "meta.ts"), metaContent, "utf-8");
  }
}

function main() {
  ensurePublicSymlink();

  rmSync(CONTENT_OUT, { recursive: true, force: true });
  mkdirSync(CONTENT_OUT, { recursive: true });

  const zhFiles = walkMarkdownFiles(ZH_ROOT);
  const enFiles = walkMarkdownFiles(EN_ROOT);

  for (const rel of zhFiles) {
    const src = readFileSync(join(ZH_ROOT, rel), "utf-8");
    const outRel = rel.replace(/\.md$/, ".mdx");
    const outPath = join(CONTENT_OUT, outRel);
    mkdirSync(dirname(outPath), { recursive: true });

    const mdx =
      rel === "index.md"
        ? buildHomeMdx(src, false)
        : buildStandardPageMdx(src, rel, false);
    writeFileSync(outPath, mdx, "utf-8");
  }

  for (const rel of enFiles) {
    const src = readFileSync(join(EN_ROOT, rel), "utf-8");
    const outRel = rel.replace(/\.md$/, ".mdx");
    const outPath = join(CONTENT_OUT, "en", outRel);
    mkdirSync(dirname(outPath), { recursive: true });

    const mdx =
      rel === "index.md"
        ? buildHomeMdx(src, true)
        : buildStandardPageMdx(src, rel, true);
    writeFileSync(outPath, mdx, "utf-8");
  }

  writeMetaFiles();

  console.log(
    `Prepared Blume content: ${zhFiles.length} zh + ${enFiles.length} en = ${
      zhFiles.length + enFiles.length
    } .mdx files -> .blume-content/`
  );
}

main();

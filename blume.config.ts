import { defineConfig } from "blume";

const repository = "https://github.com/datawhalechina/hello-rocm";
const siteBase = process.env.BLUME_BASE || "";

export default defineConfig({
  title: "hello-rocm",
  description:
    "每个 AI 小白，从零开始，动手实践的第一站 —— 基于 AMD 平台的 AI 与 Agentic AI 入门实践手册",
  logo: {
    image: "/images/logo.png",
    text: "hello-rocm",
    href: "/",
  },
  content: {
    root: ".blume-content",
    exclude: ["!**/_*"],
  },
  theme: {
    accent: {
      light: "oklch(0.49 0.15 255)",
      dark: "oklch(0.70 0.14 255)",
    },
    radius: "md",
    fonts: {
      display: "inter",
      body: "inter",
      mono: "jetbrains-mono",
    },
  },
  i18n: {
    defaultLocale: "zh",
    hideDefaultLocalePrefix: true,
    fallbackLocale: "zh",
    locales: [
      { code: "zh", label: "简体中文" },
      { code: "en", label: "English" },
    ],
  },
  navigation: {
    selectors: [
      {
        kind: "product",
        label: "文档区",
        items: [
          { label: "首页", path: "/" },
          { label: "入门主线 (第0~6章)", path: "/00-guide" },
          { label: "作品与简历 (第7章)", path: "/07-portfolio-resume" },
          { label: "15大趣味案例 (第8章)", path: "/08-fun-cases" },
          { label: "AMD生态百宝箱 (第9章)", path: "/09-amd-ecosystem" },
          { label: "组队学习与云算力", path: "/learning" },
        ],
      },
    ],
    sidebar: {
      display: "flat",
      items: [
        "/",
        {
          label: "入门主线（第 0～6 章）",
          items: [
            {
              label: "第 0 章｜导读与体验旅程",
              root: "/00-guide",
              display: "group",
              collapsed: false,
              items: [
                "/00-guide",
                "/00-guide/03-hardware-and-cloud",
                "/00-guide/04-roadmap-and-skill",
              ],
            },
            {
              label: "第 1 章｜环境与三大引擎",
              root: "/01-first-model",
              display: "group",
              items: [
                "/01-first-model",
                "/01-first-model/01-model-intuition",
                "/01-first-model/02-rocm-env-setup",
                "/01-first-model/03-llama-server",
                "/01-first-model/04-lemonade-server",
                "/01-first-model/05-vllm-server",
              ],
            },
            {
              label: "第 2 章｜办公先行与 IDE",
              root: "/02-connect-tools",
              display: "group",
              items: [
                "/02-connect-tools",
                "/02-connect-tools/02-workbuddy-setup",
                "/02-connect-tools/03-workbuddy-dashi-ppt",
                "/02-connect-tools/04-workbuddy-excel-and-cron",
                "/02-connect-tools/05-qoder-ide",
                "/02-connect-tools/06-codex-and-toy-cli",
              ],
            },
            {
              label: "第 3 章｜提示词与知识库",
              root: "/03-prompt-and-rag",
              display: "group",
              items: [
                "/03-prompt-and-rag",
                "/03-prompt-and-rag/01-prompt-6-levels",
                "/03-prompt-and-rag/02-chunking-intuition",
                "/03-prompt-and-rag/03-workbuddy-obsidian-rag",
              ],
            },
            {
              label: "第 4 章｜知识管理 MCP",
              root: "/04-mcp-and-skills",
              display: "group",
              items: [
                "/04-mcp-and-skills",
                "/04-mcp-and-skills/02-knowledge-mcp-server",
                "/04-mcp-and-skills/03-custom-office-skill",
                "/04-mcp-and-skills/04-safety-guardrails",
              ],
            },
            {
              label: "第 5 章｜第一次中文微调",
              root: "/05-fine-tune",
              display: "group",
              items: [
                "/05-fine-tune",
                "/05-fine-tune/02-lora-and-ruozhiba",
                "/05-fine-tune/03-office-json-sft",
                "/05-fine-tune/04-eval-before-after",
                "/05-fine-tune/05-weclone-and-xhs",
              ],
            },
            {
              label: "第 6 章｜量化与自动加速",
              root: "/06-optimize-speed",
              display: "group",
              items: [
                "/06-optimize-speed",
                "/06-optimize-speed/02-quark-before-after",
                "/06-optimize-speed/03-zero-cpp-operators",
                "/06-optimize-speed/04-agent-prefix-caching",
                "/06-optimize-speed/05-hyperloom-auto-opt",
              ],
            },
          ],
        },
        {
          label: "作品、案例与生态（第 7～9 章）",
          items: [
            {
              label: "第 7 章｜作品集与简历",
              root: "/07-portfolio-resume",
              display: "group",
              items: [
                "/07-portfolio-resume",
                "/07-portfolio-resume/02-portfolio-5-pieces",
                "/07-portfolio-resume/03-star-resume-interview",
              ],
            },
            {
              label: "第 8 章｜15 篇趣味案例",
              root: "/08-fun-cases",
              display: "group",
              items: [
                "/08-fun-cases",
                "/08-fun-cases/case-01-dashi-ppt",
                "/08-fun-cases/case-02-auto-excel-archive",
                "/08-fun-cases/case-03-scheduled-office",
                "/08-fun-cases/case-04-local-deep-research",
                "/08-fun-cases/case-05-paper-review-ppt",
                "/08-fun-cases/case-06-pdf-math-translate",
                "/08-fun-cases/case-07-obsidian-knowledge-mcp",
                "/08-fun-cases/case-08-podcast-and-weclone",
                "/08-fun-cases/case-09-offline-meeting-minutes",
                "/08-fun-cases/case-10-live2d-voice-tutor",
                "/08-fun-cases/case-11-qoder-offline-ide",
                "/08-fun-cases/case-12-codex-and-toy-cli",
                "/08-fun-cases/case-13-travel-planner-browser",
                "/08-fun-cases/case-14-openclaw-hub",
                "/08-fun-cases/case-15-minesweeper-and-game-ai",
                "/08-fun-cases/_CASE_TEMPLATE",
              ],
            },
            {
              label: "第 9 章｜AMD 生态百宝箱",
              root: "/09-amd-ecosystem",
              display: "group",
              items: [
                "/09-amd-ecosystem",
                "/09-amd-ecosystem/02-research-and-industry-cases",
                "/09-amd-ecosystem/03-hardware-dictionary-and-cloud",
              ],
            },
          ],
        },
        {
          label: "云算力与组队学习",
          items: [
            "/learning",
            "/learning/20-day-learning-plan",
            "/cloud/amd-radeon-cloud",
            "/cloud/aup-learning-cloud",
          ],
        },
      ],
    },
    repo: true,
  },
  search: {
    indexing: {
      includeCodeBlocks: true,
    },
  },
  markdown: {
    imageZoom: true,
    externalLinks: true,
    headingAnchors: true,
    code: {
      icons: true,
      wrap: true,
      theme: {
        light: "github-light",
        dark: "github-dark",
      },
    },
  },
  toc: {
    minHeadingLevel: 2,
    maxHeadingLevel: 3,
  },
  ai: {
    openInChat: ["claude", "chatgpt", "cursor"],
  },
  export: true,
  feedback: {
    comments: true,
  },
  lastModified: false,
  github: {
    owner: "datawhalechina",
    repo: "hello-rocm",
    branch: "dev_1.0",
  },
  seo: {
    og: { enabled: false },
    sitemap: true,
    robots: true,
    structuredData: true,
  },
  footer: {
    links: [
      { label: "MIT 许可证", href: `${repository}/blob/dev_1.0/LICENSE` },
      { label: "问题反馈", href: `${repository}/issues` },
      { label: "ROCm 交互图谱", href: "/atlas/rocm/index.html" },
    ],
    socials: {
      github: repository,
    },
  },
  deployment: {
    site: "https://datawhalechina.github.io",
    ...(siteBase ? { base: siteBase } : {}),
  },
});

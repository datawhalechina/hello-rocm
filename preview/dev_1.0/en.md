---
title: "hello-rocm Documentation"
description: "Turn your AMD PC into an everyday AI assistant for study and work — from local deployment (Gemma 4 E4B/12B, Qwen3.5-9B, Qwen3.6-35B-A3B) to WorkBuddy office automation, shareable Knowledge MCP, Chinese LoRA fine-tuning, and AMD Quark / Hyperloom acceleration."
mode: custom
---

<div class="hr-home">
<div class="hr-intro">
<div>

# hello-rocm

Your First Hands-On Station for AI & Agentic AI on AMD. Turn your AMD PC into an everyday AI assistant for study and work — from local deployment (Gemma 4 E4B/12B, Qwen3.5-9B, Qwen3.6-35B-A3B) to WorkBuddy office automation, shareable Knowledge MCP, Chinese LoRA fine-tuning, and AMD Quark / Hyperloom acceleration.

<div class="hr-start">

[Read Full 2.0 Guide (简体中文)](/hello-rocm/preview/dev_1.0/en)
[Start Chapter 0 (中文导读)](/hello-rocm/preview/dev_1.0/en/00-guide)
[ROCm Atlas](/hello-rocm/preview/dev_1.0/atlas/rocm/index.html)

</div>
</div>

![hello-rocm](/hello-rocm/preview/dev_1.0/images/logo.png)

</div>

## Learning Tracks

**[Core Track (Ch 0–6)](/hello-rocm/preview/dev_1.0/en/00-guide)**

From hardware check and ROCm 10 setup to local inference engines, WorkBuddy office automation, RAG, MCP, LoRA fine-tuning, and Quark acceleration.

**[15 Fun Cases (Ch 8)](/hello-rocm/preview/dev_1.0/en/08-fun-cases)**

Hands-on templates covering PPT generation, Excel extraction, local deep research, bilingual PDF translation, meeting minutes, and desktop agents.

**[AMD Ecosystem & Cloud (Ch 9)](/hello-rocm/preview/dev_1.0/en/09-amd-ecosystem)**

Explore official AMD open-source projects, gfx hardware dictionary, free Radeon Cloud / AUP Learning Cloud compute, and 20-day study plans.

## Core Capabilities & Practice

**[4 Tiered Flagship Models × 3 Standard Engines](/hello-rocm/preview/dev_1.0/en/01-first-model)**

Standardized on Gemma 4 E4B (8G entry), Qwen3.5-9B & Gemma 4 12B (16G+ sweet-spot), and Qwen3.6-35B-A3B (64G+ unified memory flagship) served via llama-server, lemonade-server, and vLLM.

**[Zero-Code Office & Coding First](/hello-rocm/preview/dev_1.0/en/02-connect-tools)**

Connect local models directly to WorkBuddy (editable .pptx via dashi-ppt-skill, auto Excel filling, RRULE scheduled tasks), Qoder IDE, and Codex CLI.

**[Personal RAG & Shareable Knowledge MCP](/hello-rocm/preview/dev_1.0/en/04-mcp-and-skills)**

Build a bi-directional Obsidian knowledge base and wrap it with FastMCP into a reusable Knowledge Management MCP Server alongside progressive Agent Skills.

**[LoRA Fine-Tuning, AMD Quark & Hyperloom](/hello-rocm/preview/dev_1.0/en/06-optimize-speed)**

Fine-tune Chinese notification extraction & digital personas, benchmark before/after quantization with AMD Quark, unlock AITER kernels, and auto-optimize via AMD-AGI/Hyperloom.

**Engines & Office**: [llama-server](/hello-rocm/preview/dev_1.0/en/01-first-model/03-llama-server) · [lemonade-server](/hello-rocm/preview/dev_1.0/en/01-first-model/04-lemonade-server) · [vLLM](/hello-rocm/preview/dev_1.0/en/01-first-model/05-vllm-server) · [WorkBuddy Setup](/hello-rocm/preview/dev_1.0/en/02-connect-tools/02-workbuddy-setup) · [dashi-ppt-skill](/hello-rocm/preview/dev_1.0/en/02-connect-tools/03-workbuddy-dashi-ppt) · [Qoder IDE](/hello-rocm/preview/dev_1.0/en/02-connect-tools/05-qoder-ide) · [Codex CLI](/hello-rocm/preview/dev_1.0/en/02-connect-tools/06-codex-and-toy-cli)

**Fine-tuning & Optimization**: [LoRA Ruozhiba](/hello-rocm/preview/dev_1.0/en/05-fine-tune/02-lora-and-ruozhiba) · [JSON SFT](/hello-rocm/preview/dev_1.0/en/05-fine-tune/03-office-json-sft) · [AMD Quark](/hello-rocm/preview/dev_1.0/en/06-optimize-speed/02-quark-before-after) · [AITER & torch.compile](/hello-rocm/preview/dev_1.0/en/06-optimize-speed/03-zero-cpp-operators) · [Hyperloom](/hello-rocm/preview/dev_1.0/en/06-optimize-speed/05-hyperloom-auto-opt)

**Cloud & Community**: [AMD Radeon Cloud](/hello-rocm/preview/dev_1.0/en/cloud/amd-radeon-cloud) · [AUP Learning Cloud](/hello-rocm/preview/dev_1.0/en/cloud/aup-learning-cloud) · [Study Camp](/hello-rocm/preview/dev_1.0/en/learning) · [20-Day Plan](/hello-rocm/preview/dev_1.0/en/learning/20-day-learning-plan) · [ROCm Atlas](/hello-rocm/preview/dev_1.0/atlas/rocm/index.html)

## One-Click AI Study Skill

**hello-rocm Skill — Copy this prompt into any AI tool that supports Skills, Rules, or Agent configs to load src/hello-rocm-skill automatically.**

> Use src/hello-rocm-skill in the current repository as the hello-rocm Skill. If your tool supports Skills, Rules, or Agent configuration, install or load it in the appropriate place (such as .claude/skills, .cursor/skills, or .agents/skills), then use that Skill to help me learn, deploy, and troubleshoot AMD ROCm.

## 🌐 Language Note

**hello-rocm 2.0** has been completely redesigned into a clean 10-chapter (**Chapters 0–9**) hands-on curriculum. The complete edition is currently published in Simplified Chinese at **[/zh/](/hello-rocm/preview/dev_1.0/en)**, with verified client configurations available under `src/configs/` and runnable MCP / evaluation scripts under `src/main-assistant/`.


</div>

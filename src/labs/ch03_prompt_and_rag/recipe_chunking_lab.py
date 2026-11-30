"""第 3.2 节配套源码：复现 Datawhale all-in-rag 经典「今天吃什么 · 黑暗料理菜谱切分对比实验」

用法：
  python src/labs/ch03_prompt_and_rag/recipe_chunking_lab.py
"""

from __future__ import annotations

SAMPLE_RECIPES_MD = """## 西红柿炒鸡蛋
食材：熟透西红柿 2 个、土鸡蛋 3 个、食盐半勺、小葱花少许。
做法：鸡蛋打散滑熟盛出；西红柿炒出红汁倒回鸡蛋，撒盐和葱花出锅。

## 秘制红烧排骨
食材：猪肋排 500g、老冰糖 35g、八角 2 颗、桂皮 1 小段、老抽 2 勺。
做法：排骨冷水焯水；小火把老冰糖炒出琥珀糖色，下排骨八角桂皮慢炖 45 分钟收汁。

## 蒜蓉粉丝蒸扇贝
食材：鲜活扇贝 6 只、龙口粉丝 1 把、大蒜 2 头、蒸鱼豉油 2 勺。
做法：粉丝泡软铺底，摆上洗净的扇贝肉，浇上金银蒜蓉酱，大火蒸 5 分钟淋热油即可。"""


def fixed_length_chunk(text: str, chunk_size: int = 115) -> list[str]:
    """反面教材：无视标题与段落结构，按固定字符长度硬切（极易跨段落串味！）"""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size 必须为正整数，收到: {chunk_size}")
    cleaned = text.strip()
    if not cleaned:
        return []
    return [cleaned[i : i + chunk_size] for i in range(0, len(cleaned), chunk_size)]


def markdown_heading_chunk(text: str) -> list[str]:
    """正面示范：按 Markdown 二级标题 '## ' 语义边界切分，每道菜完整独立不串台"""
    cleaned = text.strip()
    if not cleaned:
        return []
    parts = [blk.strip() for blk in cleaned.split("## ") if blk.strip()]
    return [f"## {p}" for p in parts]


if __name__ == "__main__":
    bad = fixed_length_chunk(SAMPLE_RECIPES_MD, chunk_size=115)
    good = markdown_heading_chunk(SAMPLE_RECIPES_MD)
    print("❌ [错误硬切第 1 块 —— 隔壁红烧排骨的冰糖八角串进来了！]:\n" + bad[0])
    print("\n" + "=" * 60 + "\n")
    print("✅ [按 ## 标题语义切分第 1 块 —— 100% 纯净西红柿炒蛋！]:\n" + good[0])

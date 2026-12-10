"""All language-dependent strings in one place.

Two audiences, one bot: `language="zh"` (Chinese prose keeping English technical
terms) or `language="en"`. Every user-visible label and every prompt's
language-instruction lives here so adding a language is a single edit, not a hunt
across modules.

  LABELS[lang]       — fixed card chrome (section headings, "why it matters", …)
  PROMPT_LANG[lang]  — the paragraph appended to each LLM system prompt telling it
                       which language to write in.
"""

from __future__ import annotations

LABELS: dict[str, dict[str, str]] = {
    "zh": {
        "daily_title": "AI Engineering Daily",
        "weekly_title": "AI Engineering Weekly",
        "stat_found": "发现",
        "stat_filtered": "过滤",
        "stat_worth": "精选",
        "summary": "内容摘要",
        "why": "为什么重要",
        "body_unavailable": "_未能获取正文，仅标题可用。_",
        "also_seen": "另见",
        "p0_head": "**P0 · 必读**",
        "p1_head": "**P1 · 延伸阅读 · {n} 条**",
        "empty": "_今天没有达到阈值的内容。_",
        "trend_head": "**今日趋势**",
        "reading_head": "**30 分钟阅读推荐**",
        "dead_head": "**失效源**",
        "dead_note": "_连续 3 次运行失败；每次运行均已自动重试。_",
        "weekly_more": "**更多：方向 · 高估 · 深入学习 · 阅读计划**",
        "alert_title": "Frontier Signal · 本次未推送",
        "llm_down": (
            "**LLM 调用失败，已停止本次推送。**\n\n"
            "没有模型筛选和摘要，只能发出未经处理的原始内容，所以这次不发。"
            "请检查 API key、账户额度和模型名，修好后重新运行 workflow。\n\n"
            "错误：`{error}`"
        ),
    },
    "en": {
        "daily_title": "AI Engineering Daily",
        "weekly_title": "AI Engineering Weekly",
        "stat_found": "Found",
        "stat_filtered": "Filtered",
        "stat_worth": "Worth reading",
        "summary": "Summary",
        "why": "Why it matters",
        "body_unavailable": "_Full text could not be retrieved; only the title is available._",
        "also_seen": "Also",
        "p0_head": "**P0 · Must-read**",
        "p1_head": "**P1 · Further reading · {n}**",
        "empty": "_Nothing cleared the bar today._",
        "trend_head": "**Today's trend**",
        "reading_head": "**If you have 30 minutes**",
        "dead_head": "**Dead sources**",
        "dead_note": "_Failed in 3+ consecutive runs; each run was automatically retried._",
        "weekly_more": "**More: direction · overhyped · study · reading plan**",
        "alert_title": "Frontier Signal · Nothing sent",
        "llm_down": (
            "**LLM calls failed, so this run was stopped before sending.**\n\n"
            "Without the model's filtering and summaries the report would be raw "
            "feed content. Check the API key, account credit and model names, then "
            "re-run the workflow.\n\n"
            "Error: `{error}`"
        ),
    },
}

# Appended to each LLM system prompt. Keeps the CJK typography rules with the
# Chinese instruction so they travel together.
PROMPT_LANG: dict[str, str] = {
    "zh": (
        "WRITE IN SIMPLIFIED CHINESE (简体中文), keeping established English "
        "technical terms in English — do NOT force awkward translations (agent, "
        "inference, LLM serving, KV-cache, MCP, RAG, eval, context window, "
        "embedding, distillation, throughput, latency, rollout, GUI, prompt, "
        "token, benchmark, and product/library names like vLLM, SGLang, Llama). "
        "Mixed Chinese-English is expected. Write natural, concise engineering "
        "Chinese, not a literal translation. Put ONE space between Chinese "
        "characters and adjacent English/numbers. Use full-width Chinese "
        "punctuation (，。、；：). Do NOT stack terms with「+」. No emoji.\n"
        "TERMS BOTH WAYS, on first use in each field: "
        "(1) An English term the reader may not know — a concept the paper coins "
        "or a niche research term, i.e. anything not in the everyday list above — "
        "keeps its English name followed by a Chinese gloss in full-width "
        "parentheses saying what it means, e.g. catastrophic forgetting（灾难性遗忘："
        "学完新任务后旧任务能力明显下降）. Never leave such a term unexplained. "
        "(2) A research term you write in Chinese gets its standard English term in "
        "parentheses, e.g. 留出集（held-out set）、拟合（fit）、消融实验（ablation "
        "study）、泛化（generalization）、置信区间（confidence interval）.\n"
        "NO LaTeX or math markup: never write $...$, \\text{}, _{}, ^{}, \\frac. "
        "Write symbols as plain text and put a variable with a subscript in "
        "backticks: `P_sat`, α, ≤, x², O(n log n)."
    ),
    "en": (
        "WRITE IN ENGLISH. Concise, technical, no marketing tone, no hype, "
        "no emoji. Write for a senior engineer who values signal over length. "
        "When a paper coins a term or uses a niche one, add a short plain-English "
        "gloss on first use. NO LaTeX or math markup: never write $...$, \\text{}, "
        "_{}, ^{}, \\frac. Write symbols as plain text and put a variable with a "
        "subscript in backticks: `P_sat`, α, ≤, x²."
    ),
}


def labels(language: str) -> dict[str, str]:
    return LABELS.get(language, LABELS["zh"])


def prompt_lang(language: str) -> str:
    return PROMPT_LANG.get(language, PROMPT_LANG["zh"])

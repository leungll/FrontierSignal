import json

import pytest

from radar.i18n import prompt_lang
from radar.summarize import item as item_summary
from radar.summarize.plain import plain_math


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"并以 $P_{\text{sat}}$ 作为饱和点", "并以 `P_sat` 作为饱和点"),
        (r"误差 $\leq 0.1$，复杂度 $O(n^2)$", "误差 ≤ 0.1，复杂度 O(n²)"),
        (r"$\alpha = 0.5$ 时 \(\frac{a}{b}\) 最大", "α = 0.5 时 a/b 最大"),
        (r"$$\mathbf{x}_{t+1} = x_t \cdot \gamma$$", "`x_(t+1) = x_t · γ`"),
        (r"\[\sqrt{d_k}\]", "`√d_k`"),
    ],
)
def test_latex_spans_become_plain_text(text, expected):
    assert plain_math(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "成本降至 $5 到 $10 之间",
        "raised $5M-$10M",
        "普通文本，没有公式",
        "C:\\path\\to\\file",
    ],
)
def test_text_without_math_is_unchanged(text):
    assert plain_math(text) == text


def test_item_summaries_are_cleaned():
    reply = json.dumps(
        [{"i": 0, "summary": ["- 以 $P_{\\text{sat}}$ 衡量"], "why": "$\\alpha$ 更小"}]
    )
    assert item_summary._parse(reply, 1) == {0: ("- 以 `P_sat` 衡量", "α 更小")}


def test_chinese_prompt_asks_for_glosses_both_ways_and_no_latex():
    rule = prompt_lang("zh")
    assert "held-out set" in rule  # Chinese term -> English original
    assert "灾难性遗忘" in rule  # unfamiliar English term -> Chinese gloss
    assert "NO LaTeX" in rule

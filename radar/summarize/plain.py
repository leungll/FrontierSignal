"""Turn LaTeX math the model writes anyway into plain text the channels can show.

Lark, Slack, Discord and Telegram render no math, so `并以 $P_{\\text{sat}}$` reached
readers verbatim. The prompt forbids LaTeX; this is the backstop. A math span
($...$, $$...$$, \\(...\\), \\[...\\]) becomes plain text: commands to Unicode
(α, ≤, ×), \\text{sat} to sat, digit exponents to superscripts. A result that still
has _ or ^ goes in backticks (`P_sat`), so markdown can't read the underscore as
italics. Dollar amounts ($5 and $10) are left alone: a math span may not start or
end with a space, nor be followed by a digit.
"""

from __future__ import annotations

import re

# fmt: off
_SYMBOLS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε",
    "varepsilon": "ε", "zeta": "ζ", "eta": "η", "theta": "θ", "kappa": "κ",
    "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ",
    "sigma": "σ", "tau": "τ", "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ",
    "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ",
    "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
    "times": "×", "cdot": "·", "div": "÷", "pm": "±", "mp": "∓",
    "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "neq": "≠", "ne": "≠",
    "approx": "≈", "sim": "~", "propto": "∝", "equiv": "≡",
    "ll": "≪", "gg": "≫", "infty": "∞", "partial": "∂", "nabla": "∇",
    "sum": "Σ", "prod": "Π", "int": "∫", "in": "∈", "notin": "∉",
    "subset": "⊂", "subseteq": "⊆", "cup": "∪", "cap": "∩",
    "to": "→", "rightarrow": "→", "leftarrow": "←", "Rightarrow": "⇒",
    "mapsto": "↦", "ldots": "…", "cdots": "⋯", "dots": "…",
    "%": "%", "_": "_", "&": "&", "#": "#", "$": "$", "{": "{", "}": "}",
    ",": " ", ";": " ", ":": " ", "!": "", "quad": " ", "qquad": " ",
    "left": "", "right": "", "big": "", "Big": "", "displaystyle": "",
}
# fmt: on
_SUPERSCRIPT = str.maketrans("0123456789+-()", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁽⁾")

# $$...$$ and \[...\] first, so their inner $ is not read as an inline span.
_SPANS = re.compile(
    r"\$\$(.+?)\$\$"
    r"|\\\[(.+?)\\\]"
    r"|\\\((.+?)\\\)"
    r"|\$(?=\S)([^$\n]+?)(?<=\S)\$(?!\d)",
    re.S,
)
_WRAPPERS = re.compile(
    r"\\(?:text|textrm|textbf|textit|mathrm|mathbf|mathit|mathsf|mathtt|mathcal|"
    r"operatorname|boldsymbol|bm)\s*\{([^{}]*)\}"
)
_FRAC = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
_SQRT = re.compile(r"\\sqrt\s*\{([^{}]*)\}")
_COMMAND = re.compile(r"\\([A-Za-z]+|[%_&#${},;:!])")
_SCRIPT = re.compile(r"([_^])\{([^{}]*)\}")


def _group(text: str) -> str:
    return text if re.fullmatch(r"[\w.]+", text) else f"({text})"


def _script(match: re.Match[str]) -> str:
    mark, body = match.group(1), match.group(2).strip()
    if mark == "^" and re.fullmatch(r"[0-9+\-()]+", body):
        return body.translate(_SUPERSCRIPT)
    return mark + _group(body)


def _math(tex: str) -> str:
    out = tex
    for _ in range(4):  # nested wrappers: \mathbf{\text{x}}
        new = _WRAPPERS.sub(r"\1", out)
        new = _FRAC.sub(lambda m: f"{_group(m.group(1))}/{_group(m.group(2))}", new)
        new = _SQRT.sub(lambda m: f"√{_group(m.group(1))}", new)
        if new == out:
            break
        out = new
    out = _COMMAND.sub(lambda m: _SYMBOLS.get(m.group(1), m.group(1)), out)
    out = _SCRIPT.sub(_script, out)
    out = re.sub(r"\^([0-9])", lambda m: m.group(1).translate(_SUPERSCRIPT), out)
    out = out.replace("{", "").replace("}", "")
    out = re.sub(r"\s+", " ", out).strip()
    return f"`{out}`" if re.search(r"[_^*]", out) else out


def plain_math(text: str) -> str:
    """Replace every LaTeX math span in `text` with plain text."""
    if "$" not in text and "\\" not in text:
        return text
    return _SPANS.sub(lambda m: _math(next(g for g in m.groups() if g is not None)), text)

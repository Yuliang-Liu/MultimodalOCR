"""Visual-rendered CDM (Character Detection Matching) F1 for LaTeX formulas.

Aligns with OmniDocBench / PolyOCR v2.1:
- When `xelatex` or `pdflatex` is available in PATH (along with PyMuPDF `fitz` + `numpy`),
  each visual token in the LaTeX expression is rendered with a unique RGB color, its
  rendered bounding box is extracted, and predicted vs. ground-truth tokens are matched
  one-to-one by symbol identity and spatial proximity to compute CDM F1.
- When TeX is not installed locally (e.g., Windows dev machines), emits an explicit
  one-time warning (unless `require_tex=True`, which raises RuntimeError) and falls back
  to deterministic LaTeX-normalized 1-NED for local pipeline debugging.
"""
import functools
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np

try:
    import pymupdf as fitz
except ImportError:
    try:
        import fitz  # PyMuPDF
    except ImportError:
        fitz = None

try:
    import Levenshtein as _Levenshtein
except ImportError:
    _Levenshtein = None

try:
    import jellyfish as _jellyfish
except ImportError:
    _jellyfish = None


def _find_tex_engine():
    local_bin = Path(__file__).resolve().parent.parent / "bin" / ("tectonic.exe" if os.name == "nt" else "tectonic")
    if local_bin.is_file() and (os.name == "nt" or os.access(local_bin, os.X_OK)):
        return "tectonic", str(local_bin)
    for exe in ("tectonic", "xelatex", "pdflatex"):
        path = shutil.which(exe)
        if path:
            return exe, path
    return None, None


@functools.lru_cache(maxsize=1)
def _find_cjk_font() -> str:
    """Detect an installed CJK font suitable for xeCJK across Linux/macOS/Windows."""
    env_font = os.environ.get("CDM_CJK_FONT", "").strip()
    if env_font:
        return env_font
    if os.name == "nt":
        return "SimSun"
    preferred = (
        "Noto Serif CJK SC",
        "Noto Sans CJK SC",
        "Source Han Serif SC",
        "Source Han Sans SC",
        "SimSun",
        "Songti SC",
        "PingFang SC",
        "WenQuanYi Micro Hei",
        "WenQuanYi Zen Hei",
        "FandolSong",
        "AR PL UMing CN",
        "Droid Sans Fallback",
    )
    fc_list = shutil.which("fc-list")
    if fc_list:
        try:
            proc = subprocess.run(
                [fc_list, ":lang=zh", "family"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0 and proc.stdout:
                available = set()
                for line in proc.stdout.splitlines():
                    for fam in line.split(","):
                        fam = fam.strip()
                        if fam:
                            available.add(fam)
                for font in preferred:
                    if font in available:
                        return font
                if available:
                    return sorted(available)[0]
        except (subprocess.TimeoutExpired, OSError):
            pass
    return "Noto Serif CJK SC"


TEX_ENGINE_NAME, TEX_ENGINE_PATH = _find_tex_engine()
CDM_TEX_AVAILABLE = bool(TEX_ENGINE_PATH and fitz is not None)
_WARNED_FALLBACK = False
CDM_STATS = {"exact_fast": 0, "rendered_ok": 0, "render_fallback": 0, "disk_cache_hit": 0}
_CDM_CACHE_DB_PATH = Path(__file__).resolve().parent.parent / "cache" / "cdm_render_cache.sqlite"
_CDM_DB_CONN = None
_CDM_CACHE_VERSION = "v2.3"


def _reset_cdm_db_after_fork():
    global _CDM_DB_CONN
    _CDM_DB_CONN = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_cdm_db_after_fork)


def _get_cdm_db():
    """Return a per-process SQLite WAL connection for multiprocess-safe CDM render caching."""
    global _CDM_DB_CONN
    if _CDM_DB_CONN is not None:
        return _CDM_DB_CONN
    try:
        _CDM_CACHE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(_CDM_CACHE_DB_PATH), timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS cdm_boxes ("
            "cache_key TEXT PRIMARY KEY, "
            "boxes_json TEXT"
            ");"
        )
        conn.commit()
        _CDM_DB_CONN = conn
        return conn
    except Exception:
        return None


def _cdm_cache_key(expr: str, dpi: int) -> str:
    raw = f"{_CDM_CACHE_VERSION}|{TEX_ENGINE_NAME or 'none'}|dpi={dpi}|{expr}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _cdm_cache_get(key: str):
    conn = _get_cdm_db()
    if conn is None:
        return False, None
    try:
        row = conn.execute("SELECT boxes_json FROM cdm_boxes WHERE cache_key = ?", (key,)).fetchone()
        if row is None:
            return False, None
        if row[0] is None:
            return True, None
        parsed = json.loads(row[0])
        return True, tuple((tok, tuple(box)) for tok, box in parsed)
    except Exception:
        return False, None


def _cdm_cache_put(key: str, boxes) -> None:
    conn = _get_cdm_db()
    if conn is None:
        return
    try:
        payload = None if boxes is None else json.dumps([[tok, list(box)] for tok, box in boxes], ensure_ascii=False)
        conn.execute("INSERT OR REPLACE INTO cdm_boxes (cache_key, boxes_json) VALUES (?, ?)", (key, payload))
        conn.commit()
    except Exception:
        pass

# Structural / non-visual commands that should not be wrapped in \textcolor
_NON_VISUAL_CMDS = {
    r"\left", r"\right", r"\big", r"\Big", r"\bigg", r"\Bigg",
    r"\bigl", r"\bigr", r"\Bigl", r"\Bigr", r"\biggl", r"\biggr", r"\Biggl", r"\Biggr",
    r"\displaystyle", r"\textstyle", r"\scriptstyle", r"\scriptscriptstyle",
    r"\limits", r"\nolimits", r"\quad", r"\qquad", r"\,", r"\;", r"\:", r"\!", r"\ ",
    r"\hline", r"\cr", r"\newline", r"\notag", r"\nonumber", r"\allowbreak",
}

# Commands that take arguments and structure layout rather than being atomic colored leaves
_STRUCT_CMDS = {
    r"\frac", r"\dfrac", r"\tfrac", r"\cfrac", r"\over", r"\choose", r"\atop", r"\sqrt", r"\begin", r"\end",
    r"\text", r"\textrm", r"\textbf", r"\textit", r"\mathrm", r"\mathbf", r"\mathit", r"\mathcal", r"\mathbb",
    r"\mathfrak", r"\mathsf", r"\mathtt", r"\rm", r"\bf", r"\it", r"\tt", r"\sf",
    r"\boldsymbol", r"\bm", r"\operatorname", r"\overline", r"\underline", r"\hat", r"\tilde", r"\bar", r"\vec",
    r"\dot", r"\ddot", r"\widehat", r"\widetilde", r"\overbrace", r"\underbrace",
    r"\stackrel", r"\overset", r"\underset", r"\xrightarrow", r"\xleftarrow", r"\xrightleftharpoons",
    r"\xRightarrow", r"\xLeftarrow", r"\xLeftrightarrow", r"\mathrel", r"\mathbin", r"\mathop",
    r"\color", r"\textcolor", r"\tag", r"\label", r"\ce", r"\phantom", r"\hphantom", r"\vphantom",
}

# Commands that take an optional [...] argument whose outer [ and ] are TeX syntax delimiters, not visible brackets
_OPT_ARG_CMDS = {
    r"\sqrt",
    r"\xrightarrow", r"\xleftarrow", r"\xrightleftharpoons", r"\xleftrightharpoons",
    r"\xRightarrow", r"\xLeftarrow", r"\xLeftrightarrow",
    r"\xhookrightarrow", r"\xhookleftarrow", r"\xmapsto", r"\xlongequal",
    r"\xleftharpoondown", r"\xleftharpoonup", r"\xrightharpoondown", r"\xrightharpoonup",
}

_LEFT_RIGHT_CMDS = {r"\left", r"\right"}
_SIZED_DELIM_CMDS = {
    r"\big", r"\Big", r"\bigg", r"\Bigg",
    r"\bigl", r"\bigr", r"\Bigl", r"\Bigr", r"\biggl", r"\biggr", r"\Biggl", r"\Biggr",
}

# Big operators that must preserve \mathop class so \limits/\nolimits and display limits compile cleanly
_BIG_MATHOP_CMDS = {
    r"\sum", r"\prod", r"\coprod", r"\int", r"\oint", r"\iint", r"\iiint", r"\iiiint",
    r"\bigcup", r"\bigcap", r"\bigoplus", r"\bigotimes", r"\bigsqcup", r"\bigvee", r"\bigwedge",
    r"\bigodot", r"\biguplus",
}

# Multi-letter named math operators: decompose into \mathop{per-letter \mathrm{c}} so \ln == \mathrm{ln} == ln
_NAMED_MATH_OPS = {
    r"\sin": "sin", r"\cos": "cos", r"\tan": "tan", r"\cot": "cot", r"\sec": "sec", r"\csc": "csc",
    r"\arcsin": "arcsin", r"\arccos": "arccos", r"\arctan": "arctan",
    r"\sinh": "sinh", r"\cosh": "cosh", r"\tanh": "tanh", r"\coth": "coth",
    r"\ln": "ln", r"\log": "log", r"\lg": "lg", r"\exp": "exp",
    r"\lim": "lim", r"\limsup": "limsup", r"\liminf": "liminf",
    r"\max": "max", r"\min": "min", r"\sup": "sup", r"\inf": "inf",
    r"\det": "det", r"\arg": "arg", r"\deg": "deg", r"\gcd": "gcd",
    r"\hom": "hom", r"\ker": "ker", r"\dim": "dim", r"\Pr": "Pr",
}

_UNICODE_MATH_MAP = {
    "×": r"\times ",
    "÷": r"\div ",
    "≤": r"\leq ",
    "≥": r"\geq ",
    "≠": r"\neq ",
    "±": r"\pm ",
    "∓": r"\mp ",
    "∞": r"\infty ",
    "·": r"\cdot ",
    "−": "-",
    "－": "-",
    "°": r"^{\circ}",
    "→": r"\rightarrow ",
    "←": r"\leftarrow ",
    "↔": r"\leftrightarrow ",
    "⇒": r"\Rightarrow ",
    "⇐": r"\Leftarrow ",
    "⇔": r"\Leftrightarrow ",
    "∈": r"\in ",
    "∉": r"\notin ",
    "⊂": r"\subset ",
    "⊆": r"\subseteq ",
    "∪": r"\cup ",
    "∩": r"\cap ",
    "∀": r"\forall ",
    "∃": r"\exists ",
    "∂": r"\partial ",
    "∇": r"\nabla ",
    "≈": r"\approx ",
    "≡": r"\equiv ",
    "∝": r"\propto ",
    "（": "(",
    "）": ")",
    "，": ",",
    "：": ":",
    "；": ";",
    "α": r"\alpha ", "β": r"\beta ", "γ": r"\gamma ", "δ": r"\delta ",
    "ε": r"\epsilon ", "ζ": r"\zeta ", "η": r"\eta ", "θ": r"\theta ",
    "λ": r"\lambda ", "μ": r"\mu ", "ν": r"\nu ", "ξ": r"\xi ",
    "π": r"\pi ", "ρ": r"\rho ", "σ": r"\sigma ", "τ": r"\tau ",
    "φ": r"\phi ", "χ": r"\chi ", "ψ": r"\psi ", "ω": r"\omega ",
    "Γ": r"\Gamma ", "Δ": r"\Delta ", "Θ": r"\Theta ", "Λ": r"\Lambda ",
    "Ξ": r"\Xi ", "Π": r"\Pi ", "Σ": r"\Sigma ", "Φ": r"\Phi ",
    "Ψ": r"\Psi ", "Ω": r"\Omega ",
}
_UNICODE_MATH_RE = re.compile("|".join(re.escape(k) for k in _UNICODE_MATH_MAP))

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_ARRAY_ENVS = {"array", "tabular", "tabularx"}


def _normalize_unicode_math(expr: str) -> str:
    if not expr:
        return expr
    return _UNICODE_MATH_RE.sub(lambda m: _UNICODE_MATH_MAP[m.group(0)], expr)


def strip_math_delimiters(expr: str) -> str:
    if not isinstance(expr, str):
        return ""
    s = expr.strip()
    for left, right in (("$$", "$$"), (r"\[", r"\]"), (r"\(", r"\)"), ("$", "$")):
        if s.startswith(left) and s.endswith(right) and len(s) >= len(left) + len(right):
            s = s[len(left):-len(right)].strip()
            break
    s = re.sub(r"\\(?:tag|label)\s*\{[^}]*\}", "", s)
    # Strip \eqno(...) / \leqno(...) / \eqno{...} at end
    s = re.sub(r"\\(?:eqno|leqno)\s*(?:\([^)]*\)|\{[^}]*\})\s*$", "", s)
    # Strip trailing equation numbers separated by \qquad / \quad / \hfill / \hspace / ~~+
    s = re.sub(
        r"(?:(?:\\(?:q?quad|hfill|hspace\*?\{[^}]*\}))|(?:~{2,}))(?:[\s~]|\\[,;:! ])*\(\s*\d[\d\s.\\,a-zA-Z\-]*\)\s*$",
        "",
        s,
    )
    return s.strip()


def _expand_single_ce(body: str) -> str:
    """Conservatively convert mhchem \\ce{...} body into standard LaTeX math."""
    s = body.strip()

    def _arrow_repl(m):
        arr = m.group(1)
        above = m.group(2)
        below = m.group(3)
        cmd_map = {
            "->": r"\rightarrow",
            "<-": r"\leftarrow",
            "<->": r"\leftrightarrow",
            "<=>": r"\rightleftharpoons",
            "<<=>": r"\rightleftharpoons",
            "<=>>": r"\rightleftharpoons",
        }
        base = cmd_map.get(arr, r"\rightarrow")
        if above and below:
            if arr == "->":
                return rf"\xrightarrow[{below}]{{{above}}}"
            return rf"\underset{{{below}}}{{\overset{{{above}}}{{{base}}}}}"
        if above:
            if arr == "->":
                return rf"\xrightarrow{{{above}}}"
            return rf"\overset{{{above}}}{{{base}}}"
        return f" {base} "

    s = re.sub(
        r"\s*(<<=>|<=>>|<=>|<->|->|<-)\s*(?:\[([^\]]*)\])?(?:\[([^\]]*)\])?\s*",
        _arrow_repl,
        s,
    )
    s = s.replace("#", r"\equiv ")
    s = re.sub(r"\^(\d*[+-])", r"^{\1}", s)
    s = re.sub(r"([A-Za-z)\]])(\d+)", r"\1_{\2}", s)
    return s


def _expand_mhchem(expr: str) -> str:
    """Expand \\ce{...} blocks into standard LaTeX math so every chemical token is colorized."""
    if r"\ce{" not in expr and r"\ce " not in expr:
        return expr
    out = []
    i = 0
    n = len(expr)
    while i < n:
        if expr.startswith(r"\ce", i) and (i + 3 == n or not expr[i + 3].isalpha()):
            j = i + 3
            while j < n and expr[j].isspace():
                j += 1
            if j < n and expr[j] == "{":
                depth = 0
                start = j + 1
                k = j
                while k < n:
                    if expr[k] == "{":
                        depth += 1
                    elif expr[k] == "}":
                        depth -= 1
                        if depth == 0:
                            break
                    k += 1
                if depth == 0:
                    inner = expr[start:k]
                    out.append(_expand_single_ce(inner))
                    i = k + 1
                    continue
        out.append(expr[i])
        i += 1
    return "".join(out)


def normalize_latex_fallback(expr: str) -> str:
    """Deterministic LaTeX normalization used for exact-fast check and compile-failure fallback."""
    s = strip_math_delimiters(expr)
    s = _normalize_unicode_math(s)
    s = _expand_mhchem(s)
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac").replace(r"\cfrac", r"\frac")
    for k, v in _TOKEN_ALIASES.items():
        if k.startswith("\\"):
            s = re.sub(re.escape(k) + r"(?![a-zA-Z])", lambda _m, rep=v: rep, s)
    s = re.sub(r"\^\{\s*'\s*\}|\^'", "'", s)
    for cmd, letters in _NAMED_MATH_OPS.items():
        s = re.sub(re.escape(cmd) + r"(?![a-zA-Z])", letters, s)
    s = re.sub(r"\\(?:left|right|big|Big|bigg|Bigg|bigl|bigr|Bigl|Bigr|displaystyle|textstyle|scriptstyle|limits|nolimits|quad|qquad)\b", "", s)
    s = re.sub(r"\\[,;:! ]", "", s)
    s = re.sub(r"\\(?:mathrm|text|mathbf|mathit|operatorname)\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s)
    return s


def _str_edit_distance(a: str, b: str) -> int:
    if _Levenshtein is not None:
        return _Levenshtein.distance(a, b)
    if _jellyfish is not None:
        return _jellyfish.levenshtein_distance(a, b)
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ca = a[i - 1]
        for j in range(1, m + 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == b[j - 1] else 1))
        prev = curr
    return prev[m]


def _colorize_latex(expr: str):
    """Instrument atomic visual tokens with unique RGB colors for CDM rendering."""
    # Fixed regex: \\[^a-zA-Z] captures control space `\ ` instead of splitting into `\` + ` `
    token_re = re.compile(r"(\\[a-zA-Z]+|\\[^a-zA-Z]|\s+|.)")
    raw_tokens = token_re.findall(expr)
    out = []
    color_map = {}  # (r, g, b) -> token_label
    color_idx = 1

    def next_rgb():
        nonlocal color_idx
        # Spread RGB channels away from pure black (0,0,0) and white (255,255,255)
        r = (color_idx * 53) % 210 + 20
        g = (color_idx * 97) % 210 + 20
        b = (color_idx * 149) % 210 + 20
        color_idx += 1
        return (r, g, b)

    i = 0
    n = len(raw_tokens)
    uncolored_indices = set()
    while i < n:
        tok = raw_tokens[i]
        if i in uncolored_indices:
            out.append(tok)
            i += 1
            continue

        # Keep optional [...] delimiters of \sqrt[n]{...}, \xrightleftharpoons[below]{above}, etc. uncolored
        # while still colorizing the visible tokens inside [...]
        if tok in _OPT_ARG_CMDS:
            out.append(tok)
            i += 1
            while i < n and raw_tokens[i].isspace():
                out.append(raw_tokens[i])
                i += 1
            if i < n and raw_tokens[i] == "[":
                # Find matching closing "]" at brace_depth == 0
                b_depth = 0
                br_depth = 0
                k = i + 1
                while k < n:
                    tk = raw_tokens[k]
                    if tk == "{":
                        b_depth += 1
                    elif tk == "}":
                        b_depth = max(0, b_depth - 1)
                    elif b_depth == 0:
                        if tk == "[":
                            br_depth += 1
                        elif tk == "]":
                            if br_depth == 0:
                                uncolored_indices.add(k)
                                break
                            br_depth -= 1
                    k += 1
                out.append("[")
                i += 1
            continue
        # Skip \begin{env} / \end{env} arguments (and column spec for \begin{array}{...})
        if tok in (r"\begin", r"\end") and i + 1 < n and raw_tokens[i + 1] == "{":
            is_begin = (tok == r"\begin")
            out.append(tok)
            i += 1
            env_name_parts = []
            while i < n:
                out.append(raw_tokens[i])
                if raw_tokens[i] == "}":
                    i += 1
                    break
                if raw_tokens[i] != "{":
                    env_name_parts.append(raw_tokens[i])
                i += 1
            env_name = "".join(env_name_parts).strip()
            if is_begin and env_name in _ARRAY_ENVS:
                # Skip optional whitespace and column specification brace group e.g. {ll}
                while i < n and raw_tokens[i].isspace():
                    out.append(raw_tokens[i])
                    i += 1
                if i < n and raw_tokens[i] == "{":
                    brace_depth = 0
                    while i < n:
                        out.append(raw_tokens[i])
                        if raw_tokens[i] == "{":
                            brace_depth += 1
                        elif raw_tokens[i] == "}":
                            brace_depth -= 1
                            if brace_depth == 0:
                                i += 1
                                break
                        i += 1
            continue

        # Colorize \left<delim> / \right<delim> using \color switch (keeps \left and \right in same TeX group!)
        if tok in _LEFT_RIGHT_CMDS:
            j = i + 1
            while j < n and raw_tokens[j].isspace():
                j += 1
            if j < n:
                delim = raw_tokens[j]
                if delim == ".":
                    out.append(tok)
                    out.append(delim)
                else:
                    rgb = next_rgb()
                    color_map[rgb] = delim
                    out.append(f"\\color[RGB]{{{rgb[0]},{rgb[1]},{rgb[2]}}}{tok}{delim}\\color{{black}}")
                i = j + 1
            else:
                out.append(tok)
                i += 1
            continue

        # Colorize \big<delim>, \Big<delim>, \bigl<delim>, etc. via \textcolor
        if tok in _SIZED_DELIM_CMDS:
            j = i + 1
            while j < n and raw_tokens[j].isspace():
                j += 1
            if j < n:
                delim = raw_tokens[j]
                if delim == ".":
                    out.append(tok)
                    out.append(delim)
                else:
                    rgb = next_rgb()
                    color_map[rgb] = delim
                    out.append(f"{{\\textcolor[RGB]{{{rgb[0]},{rgb[1]},{rgb[2]}}}{{{tok}{delim}}}}}")
                i = j + 1
            else:
                out.append(tok)
                i += 1
            continue

        # Decompose named multi-letter math operators (\ln, \sin, \max, \lim, ...) into per-letter \mathrm inside \mathop
        if tok in _NAMED_MATH_OPS:
            letters = _NAMED_MATH_OPS[tok]
            parts = []
            for ch in letters:
                rgb = next_rgb()
                color_map[rgb] = ch
                parts.append(f"{{\\textcolor[RGB]{{{rgb[0]},{rgb[1]},{rgb[2]}}}{{\\mathrm{{{ch}}}}}}}")
            out.append("\\mathop{" + "".join(parts) + "}")
            i += 1
            continue

        # Preserve \mathop for big operators (\sum, \prod, \int, ...) so \limits/\nolimits compile cleanly
        if tok in _BIG_MATHOP_CMDS:
            rgb = next_rgb()
            color_map[rgb] = tok
            out.append(f"\\mathop{{{{\\textcolor[RGB]{{{rgb[0]},{rgb[1]},{rgb[2]}}}{{{tok}}}}}}}")
            i += 1
            continue

        if (
            tok.isspace()
            or tok in ("{", "}", "^", "_", "&", r"\\", "~")
            or tok in _NON_VISUAL_CMDS
            or tok in _STRUCT_CMDS
        ):
            out.append(tok)
            i += 1
            continue

        rgb = next_rgb()
        color_map[rgb] = tok
        out.append(f"{{\\textcolor[RGB]{{{rgb[0]},{rgb[1]},{rgb[2]}}}{{{tok}}}}}")
        i += 1

    return "".join(out), color_map


_TOKEN_ALIASES = {
    r"\le": r"\leq",
    r"\leqslant": r"\leq",
    r"\ge": r"\geq",
    r"\geqslant": r"\geq",
    r"\ldots": r"\dots",
    r"\cdots": r"\dots",
    r"\dotsb": r"\dots",
    r"\dotsc": r"\dots",
    r"\dotsm": r"\dots",
    r"\dotsi": r"\dots",
    r"\dotso": r"\dots",
    r"\varepsilon": r"\epsilon",
    r"\varphi": r"\phi",
    r"\vartheta": r"\theta",
    r"\varrho": r"\rho",
    r"\varsigma": r"\sigma",
    r"\varpi": r"\pi",
    r"\varkappa": r"\kappa",
    r"\to": r"\rightarrow",
    r"\longrightarrow": r"\rightarrow",
    r"\gets": r"\leftarrow",
    r"\longleftarrow": r"\leftarrow",
    r"\longleftrightarrow": r"\leftrightarrow",
    r"\iff": r"\Leftrightarrow",
    r"\Longleftrightarrow": r"\Leftrightarrow",
    r"\implies": r"\Rightarrow",
    r"\Longrightarrow": r"\Rightarrow",
    r"\impliedby": r"\Leftarrow",
    r"\Longleftarrow": r"\Leftarrow",
    r"\ne": r"\neq",
    r"\prime": "'",
    r"\vert": "|",
    r"\mid": "|",
    r"\lvert": "|",
    r"\rvert": "|",
    r"\Vert": r"\|",
    r"\lVert": r"\|",
    r"\rVert": r"\|",
    r"\varnothing": r"\emptyset",
    r"\thicksim": r"\sim",
    r"\thickapprox": r"\approx",
    r"\varpropto": r"\propto",
    r"\land": r"\wedge",
    r"\lor": r"\vee",
    r"\lnot": r"\neg",
    r"\ast": "*",
    r"\colon": ":",
    r"\centerdot": r"\cdot",
    "（": "(",
    "）": ")",
    "，": ",",
    "：": ":",
    "；": ";",
}


def _canon_tok(tok: str) -> str:
    return _TOKEN_ALIASES.get(tok, tok)


def _normalize_cases_env(expr: str) -> str:
    """Normalize \\begin{cases}...\\end{cases} to \\left\\{\\begin{array}{ll}...\\end{array}\\right.
    so its left brace is colorized identically to explicit \\left\\{\\begin{array/matrix}...\\right.
    """
    if r"\begin{cases}" not in expr and r"\begin{dcases}" not in expr:
        return expr
    s = re.sub(r"\\begin\{d?cases\}", r"\\left\\{\\begin{array}{ll}", expr)
    s = re.sub(r"\\end\{d?cases\}", r"\\end{array}\\right.", s)
    return s


def _fix_array_colspec(expr: str) -> str:
    """Expand sloppy 1-col \\begin{array}{l} to {llllllll} when '&' alignment tabs are used."""
    if "&" in expr and r"\begin{array}" in expr:
        return re.sub(r"\\begin\{array\}\s*\{[lcr]\}", r"\\begin{array}{llllllll}", expr)
    return expr


def _wrap_cjk_for_math(expr: str) -> str:
    """Wrap bare CJK character runs inside \\text{...} if not already inside \\text{...}."""
    if not _CJK_RE.search(expr):
        return expr
    # Only wrap CJK runs that are not immediately preceded by \text{ or \mathrm{
    # Simple safe approach: replace bare CJK sequences outside \text{...}
    out = []
    i = 0
    n = len(expr)
    in_text_brace = 0
    while i < n:
        if expr.startswith(r"\text{", i) or expr.startswith(r"\mathrm{", i) or expr.startswith(r"\ce{", i):
            cmd_end = expr.find("{", i) + 1
            out.append(expr[i:cmd_end])
            in_text_brace += 1
            i = cmd_end
            continue
        if in_text_brace > 0:
            ch = expr[i]
            out.append(ch)
            if ch == "{":
                in_text_brace += 1
            elif ch == "}":
                in_text_brace -= 1
            i += 1
            continue
        m = _CJK_RE.match(expr, i)
        if m:
            j = i
            while j < n and _CJK_RE.match(expr, j):
                j += 1
            out.append(r"\text{" + expr[i:j] + "}")
            i = j
        else:
            out.append(expr[i])
            i += 1
    return "".join(out)


_ENV_MATH_RE = re.compile(r"^\s*\\begin\{(align\*?|equation\*?|gather\*?|multline\*?|flalign\*?|split)\}", re.DOTALL)
_LINEWRAP_ENV_RE = re.compile(r"\\begin\{(align\*?|aligned|gather\*?|gathered|multline\*?|flalign\*?|split)\}")
_STRUCT2D_ENV_RE = re.compile(r"\\begin\{(cases|dcases|array|matrix|pmatrix|bmatrix|Bmatrix|vmatrix|Vmatrix|smallmatrix)\}")


def _can_flatten_linewrap(expr: str) -> bool:
    """True if expr uses line-wrapping (\\\\) without 2D structures (cases/matrix/array)."""
    if r"\\" not in expr:
        return False
    if _STRUCT2D_ENV_RE.search(expr):
        return False
    return bool(_LINEWRAP_ENV_RE.search(expr)) or (r"\\" in expr)


def _flatten_linewrap(expr: str) -> str:
    """Flatten line-wrapping environments (split/aligned/align/gather) into a single line."""
    s = re.sub(r"\\(?:begin|end)\{(?:align\*?|aligned|gather\*?|gathered|multline\*?|flalign\*?|split)\}", " ", expr)
    s = s.replace(r"\\", " ").replace("&", " ")
    return re.sub(r"\s+", " ", s).strip()


def _render_cdm_boxes_impl(expr: str, dpi: int = 180, timeout: int = 15):
    return _render_cdm_boxes(expr, dpi=dpi, timeout=timeout)


@functools.lru_cache(maxsize=4096)
def _render_cdm_boxes(expr: str, dpi: int = 180, timeout: int = 15):
    """Compile colorized LaTeX via tectonic/xelatex/pdflatex and extract normalized token boxes."""
    if not CDM_TEX_AVAILABLE:
        return None
    ck = _cdm_cache_key(expr, dpi)
    hit, cached_val = _cdm_cache_get(ck)
    if hit:
        CDM_STATS["disk_cache_hit"] += 1
        return cached_val

    expr_work = _normalize_unicode_math(expr)
    expr_work = _expand_mhchem(expr_work)
    expr_work = _normalize_cases_env(expr_work)
    expr_work = _fix_array_colspec(expr_work)
    has_cjk = bool(_CJK_RE.search(expr_work))
    work_expr = _wrap_cjk_for_math(expr_work) if has_cjk else expr_work
    colored_expr, color_map = _colorize_latex(work_expr)
    if not color_map:
        _cdm_cache_put(ck, None)
        return None

    if _ENV_MATH_RE.match(work_expr):
        if work_expr.lstrip().startswith(r"\begin{split}"):
            body = r"\begin{equation*}" + colored_expr + r"\end{equation*}"
        else:
            body = colored_expr
    else:
        body = r"$\displaystyle " + colored_expr + r"$"

    cjk_pkg = ""
    if has_cjk and TEX_ENGINE_NAME in ("tectonic", "xelatex"):
        cjk_font = _find_cjk_font()
        cjk_pkg = (
            r"\usepackage{xeCJK}" "\n"
            + rf"\setCJKmainfont{{{cjk_font}}}" + "\n"
        )

    tex_doc = (
        r"\documentclass[varwidth,border=4pt]{standalone}" "\n"
        r"\usepackage{amsmath,amssymb,mathtools,xcolor}" "\n"
        + cjk_pkg
        + r"\begin{document}" "\n"
        + body + "\n"
        r"\end{document}" "\n"
    )

    with tempfile.TemporaryDirectory(prefix="cdm_") as tmpdir:
        tmp = Path(tmpdir)
        tex_file = tmp / "formula.tex"
        tex_file.write_text(tex_doc, encoding="utf-8")
        if TEX_ENGINE_NAME == "tectonic":
            cmd = [TEX_ENGINE_PATH, "-Z", "continue-on-errors", "formula.tex"]
        else:
            cmd = [TEX_ENGINE_PATH, "-interaction=nonstopmode", "formula.tex"]
        try:
            proc = subprocess.run(
                cmd,
                cwd=tmpdir,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
            )
        except (subprocess.TimeoutExpired, OSError):
            return None
        pdf_file = tmp / "formula.pdf"
        if proc.returncode != 0 or not pdf_file.exists():
            _cdm_cache_put(ck, None)
            return None

        fitz.TOOLS.set_aa_level(0)
        doc = fitz.open(str(pdf_file))
        if len(doc) == 0:
            doc.close()
            _cdm_cache_put(ck, None)
            return None
        pix = doc[0].get_pixmap(dpi=dpi, alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        doc.close()

    h, w, _ = img.shape
    if h == 0 or w == 0:
        _cdm_cache_put(ck, ())
        return ()

    # Exact pre-filter: all palette RGB channels lie in [20, 229], so |c - r| <= 12 implies c <= 241 < 245.
    non_white = (img[:, :, 0] < 245) | (img[:, :, 1] < 245) | (img[:, :, 2] < 245)
    nw_ys, nw_xs = np.where(non_white)
    if len(nw_xs) == 0:
        _cdm_cache_put(ck, ())
        return ()
    nw_rgb = img[nw_ys, nw_xs].astype(np.int16)
    nw_r, nw_g, nw_b = nw_rgb[:, 0], nw_rgb[:, 1], nw_rgb[:, 2]

    boxes = []
    for (r, g, b), tok in color_map.items():
        mask = (np.abs(nw_r - r) <= 12) & (np.abs(nw_g - g) <= 12) & (np.abs(nw_b - b) <= 12)
        if not np.any(mask):
            continue
        xs = nw_xs[mask]
        ys = nw_ys[mask]
        x1, x2 = float(xs.min()) / w, float(xs.max() + 1) / w
        y1, y2 = float(ys.min()) / h, float(ys.max() + 1) / h
        boxes.append((tok, (x1, y1, x2, y2)))
    result = tuple(boxes)
    _cdm_cache_put(ck, result)
    return result


def _box_proximity(b1, b2) -> float:
    cx1, cy1 = 0.5 * (b1[0] + b1[2]), 0.5 * (b1[1] + b1[3])
    cx2, cy2 = 0.5 * (b2[0] + b2[2]), 0.5 * (b2[1] + b2[3])
    dist = ((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2) ** 0.5
    return max(0.0, 1.0 - dist / 0.35)


def _match_boxes_f1(p_boxes, g_boxes) -> float:
    if not p_boxes and not g_boxes:
        return 1.0
    if not p_boxes or not g_boxes:
        return 0.0
    candidates = []
    for pi, (ptok, pbox) in enumerate(p_boxes):
        cp = _canon_tok(ptok)
        for gi, (gtok, gbox) in enumerate(g_boxes):
            if cp != _canon_tok(gtok):
                continue
            prox = _box_proximity(pbox, gbox)
            if prox > 0.0:
                candidates.append((prox, pi, gi))
    candidates.sort(key=lambda x: x[0], reverse=True)
    used_p = set()
    used_g = set()
    matched = 0
    for _, pi, gi in candidates:
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        matched += 1
    return (2.0 * matched) / (len(p_boxes) + len(g_boxes))


def cdm_formula_f1(pred_latex: str, gt_latex: str, require_tex: bool = False) -> float:
    """Compute CDM F1 between two LaTeX formula strings."""
    global _WARNED_FALLBACK
    p_clean = strip_math_delimiters(pred_latex)
    g_clean = strip_math_delimiters(gt_latex)
    if not p_clean and not g_clean:
        return 1.0
    if not p_clean or not g_clean:
        return 0.0
    if normalize_latex_fallback(p_clean) == normalize_latex_fallback(g_clean):
        CDM_STATS["exact_fast"] += 1
        return 1.0

    if not CDM_TEX_AVAILABLE:
        if require_tex:
            raise RuntimeError("CDM F1 requires tectonic, xelatex, or pdflatex + PyMuPDF (fitz).")
        if not _WARNED_FALLBACK:
            warnings.warn(
                "CDM F1: tectonic/xelatex/pdflatex not found in PATH; using normalized-LaTeX 1-NED "
                "fallback for local debugging.",
                RuntimeWarning,
                stacklevel=2,
            )
            _WARNED_FALLBACK = True
        CDM_STATS["render_fallback"] += 1
        np_s, ng_s = normalize_latex_fallback(p_clean), normalize_latex_fallback(g_clean)
        if not np_s and not ng_s:
            return 1.0
        if not np_s or not ng_s:
            return 0.0
        return max(0.0, 1.0 - float(_str_edit_distance(np_s, ng_s)) / max(len(np_s), len(ng_s)))

    p_boxes = _render_cdm_boxes(p_clean)
    g_boxes = _render_cdm_boxes(g_clean)
    if p_boxes is None or g_boxes is None:
        CDM_STATS["render_fallback"] += 1
        np_s, ng_s = normalize_latex_fallback(p_clean), normalize_latex_fallback(g_clean)
        if not np_s or not ng_s:
            return 0.0
        return max(0.0, 1.0 - float(_str_edit_distance(np_s, ng_s)) / max(len(np_s), len(ng_s)))

    CDM_STATS["rendered_ok"] += 1
    score = _match_boxes_f1(p_boxes, g_boxes)

    # Single-line vs multi-line line-wrapping tolerance (only for non-2D line-wrap asymmetry)
    p_wrap = _can_flatten_linewrap(p_clean)
    g_wrap = _can_flatten_linewrap(g_clean)
    if p_wrap != g_wrap and score < 0.999:
        p_flat = _flatten_linewrap(p_clean) if p_wrap else p_clean
        g_flat = _flatten_linewrap(g_clean) if g_wrap else g_clean
        if normalize_latex_fallback(p_flat) == normalize_latex_fallback(g_flat):
            return 1.0
        pf_boxes = _render_cdm_boxes(p_flat) if p_wrap else p_boxes
        gf_boxes = _render_cdm_boxes(g_flat) if g_wrap else g_boxes
        if pf_boxes is not None and gf_boxes is not None:
            score = max(score, _match_boxes_f1(pf_boxes, gf_boxes))

    return score


# ---------------------------------------------------------------------------
# Formula Recognition (LaTeX CDM F1 + Chemical SMILES Canonical Evaluation)
# ---------------------------------------------------------------------------

try:
    from rdkit import Chem as _RDChem
    from rdkit import RDLogger as _RDLogger
    _RDLogger.DisableLog("rdApp.*")
except ImportError:
    _RDChem = None

RDKIT_AVAILABLE = _RDChem is not None

_SMILES_CHARS_RE = re.compile(r"^[A-Za-z0-9@+\-\[\]()=#$:/\\.%]+$")
_SMILES_ORGANIC_RE = re.compile(r"[CcNnOoPpSsFfIiBrCl0-9]")


def _looks_like_smiles(token: str) -> bool:
    s = token.strip()
    if len(s) < 3 or " " in s or "\n" in s:
        return False
    if not _SMILES_CHARS_RE.match(s):
        return False
    if not _SMILES_ORGANIC_RE.search(s):
        return False
    # Reject plain English words (all letters with no digits/brackets/bonds)
    if s.isalpha() and len(s) > 4 and not any(c in s for c in "=#()[]123456789"):
        return False
    return True


def extract_smiles_prediction(predict_str: str) -> str:
    """Extract the final SMILES string from a model response (code fence, backtick, bold, or last line)."""
    if not isinstance(predict_str, str) or not predict_str.strip():
        return ""
    s = predict_str.strip()

    # 1. Code fences (prefer last fence)
    fences = re.findall(r"```[a-zA-Z0-9_-]*\s*\n?(.*?)```", s, re.DOTALL)
    for block in reversed(fences):
        for line in reversed(block.strip().splitlines()):
            cand = line.strip().strip("`*_.,;:")
            if _looks_like_smiles(cand):
                return cand

    # 2. Inline backticks or bold spans (prefer longest valid SMILES, breaking ties by last)
    spans = re.findall(r"`([^`\n]+)`|\*\*([^*\n]+)\*\*", s)
    span_cands = []
    for idx, (a, b) in enumerate(spans):
        cand = (a or b).strip().strip(".,;:")
        if _looks_like_smiles(cand):
            span_cands.append((len(cand), idx, cand))
    if span_cands:
        span_cands.sort(reverse=True)
        return span_cands[0][2]

    # 3. Line-by-line from bottom to top
    for line in reversed(s.splitlines()):
        ln = re.sub(r"^(?:final\s+)?(?:smiles(?:\s+string)?|answer)\s*[:：\-]\s*", "", line.strip(), flags=re.IGNORECASE)
        ln = ln.strip().strip("`*_")
        if _looks_like_smiles(ln.rstrip(".,;:")):
            return ln.rstrip(".,;:")
        # Check whitespace-separated tokens on the line from right to left
        for tok in reversed(ln.split()):
            t = tok.strip("`*_.,;:()\"'")
            if _looks_like_smiles(t):
                return t
            # Also try keeping parentheses (SMILES uses () for branches!)
            t2 = tok.strip("`*_.,;:\"'")
            if _looks_like_smiles(t2):
                return t2

    return s.strip("`*_ \t\n")


def smiles_evaluation(predict_str: str, gt_answers) -> float:
    """Evaluate SMILES prediction against one or more GT SMILES using RDKit canonical equivalence."""
    if not isinstance(predict_str, str) or not predict_str.strip():
        return 0.0
    p_smi = extract_smiles_prediction(predict_str)
    if not p_smi:
        return 0.0
    gts = gt_answers if isinstance(gt_answers, list) else [gt_answers]
    p_mol = _RDChem.MolFromSmiles(p_smi) if _RDChem is not None else None
    p_canon = _RDChem.MolToSmiles(p_mol, canonical=True) if p_mol is not None else None

    for g in gts:
        if not isinstance(g, str) or not g.strip():
            continue
        g_smi = g.strip().strip("`")
        if p_smi == g_smi:
            return 1.0
        if p_canon is not None and _RDChem is not None:
            g_mol = _RDChem.MolFromSmiles(g_smi)
            if g_mol is not None:
                if p_canon == _RDChem.MolToSmiles(g_mol, canonical=True):
                    return 1.0
    return 0.0


def extract_formula_prediction(predict_str: str) -> str:
    """Extract the primary LaTeX formula from a model response without grabbing stray inline variables."""
    if not isinstance(predict_str, str) or not predict_str.strip():
        return ""
    s = predict_str.strip()

    # 1. Code fence (prefer last fence)
    fences = re.findall(r"```(?:latex|tex|math|markdown)?\s*\n?(.*?)```", s, re.DOTALL | re.IGNORECASE)
    if fences:
        s = fences[-1].strip()

    # 2. Display math blocks ($$...$$, \[...\], matching \begin{env}...\end{env})
    disp = re.findall(
        r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|(\\begin\{(align\*?|equation\*?|gather\*?|split|cases)\}.+?\\end\{\4\})",
        s,
        re.DOTALL,
    )
    if disp:
        parts = [a or b or c for a, b, c, _ in disp if (a or b or c).strip()]
        if parts:
            return " ".join(p.strip() for p in parts)

    # 3. Chemical \ce{...} command
    ce_m = re.findall(r"(\\ce\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})", s)
    if ce_m:
        return max(ce_m, key=len).strip()

    # 4. Inline math: take the LONGEST inline math span (avoids grabbing stray $x$ from prose)
    inl = re.findall(r"\\\((.+?)\\\)|\$([^$\n]+?)\$", s, re.DOTALL)
    if inl:
        parts = [(a or b).strip() for a, b in inl if (a or b).strip()]
        if parts:
            return max(parts, key=len)

    return s


def formula_recognition_evaluation(predict_str: str, gt_answers, question: str = "", require_tex: bool = False) -> float:
    """Unified evaluator for formula recognition en/cn.

    Routes chemical SMILES questions to RDKit canonical SMILES evaluation,
    and LaTeX mathematical/chemical equations to visual-rendered CDM F1.
    """
    if not isinstance(predict_str, str) or not predict_str.strip():
        return 0.0
    if isinstance(question, str) and "smiles" in question.lower():
        return smiles_evaluation(predict_str, gt_answers)

    pred_latex = extract_formula_prediction(predict_str)
    if not pred_latex:
        return 0.0
    gts = gt_answers if isinstance(gt_answers, list) else [gt_answers]
    scores = [cdm_formula_f1(pred_latex, str(g), require_tex=require_tex) for g in gts if g is not None]
    return max(scores) if scores else 0.0

import re
import os
import json
import math
import unicodedata
import numpy as np


_HOMOGLYPH_TO_LATIN_TRANS = str.maketrans({
    # Visually identical Cyrillic -> Latin
    "А": "A", "В": "B", "С": "C", "Е": "E", "Н": "H", "І": "I", "Ј": "J",
    "К": "K", "М": "M", "О": "O", "Р": "P", "Ѕ": "S", "Т": "T", "Х": "X", "У": "Y",
    "а": "a", "с": "c", "е": "e", "і": "i", "ј": "j", "о": "o", "р": "p",
    "ѕ": "s", "х": "x", "у": "y",
    # Visually identical Greek -> Latin
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K",
    "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X",
    "α": "a", "ο": "o", "ρ": "p", "ν": "v", "χ": "x",
})


def normalize_homoglyph_nfkc(text):
    """Normalize compatibility width/superscript forms (NFKC) and visually identical Cyrillic/Greek homoglyphs."""
    if not isinstance(text, str) or not text:
        return text if isinstance(text, str) else ""
    return unicodedata.normalize("NFKC", text).translate(_HOMOGLYPH_TO_LATIN_TRANS)


def levenshtein_distance(s1, s2):
    if len(s1) > len(s2):
        s1, s2 = s2, s1

    distances = range(len(s1) + 1)
    for i2, c2 in enumerate(s2):
        distances_ = [i2+1]
        for i1, c1 in enumerate(s1):
            if c1 == c2:
                distances_.append(distances[i1])
            else:
                distances_.append(1 + min((distances[i1], distances[i1 + 1], distances_[-1])))
        distances = distances_
    return distances[-1]


def vqa_evaluation(predict, answers):
    score = 0
    if type(answers)==list:
        for j in range(len(answers)):
            if isinstance(answers[j], (int, float)):
                answers[j] = str(answers[j])
            answer = normalize_homoglyph_nfkc(str(answers[j])).lower().strip().replace("\n"," ")
            if isinstance(predict, (int, float)):
                predict = str(predict)
            predict = normalize_homoglyph_nfkc(predict).lower().strip().replace("\n"," ")
            if len(answer.split()) < 5:
                if answer in predict:
                    score = 1
            else:
                dist = levenshtein_distance(predict, answer)
                length = max(len(predict), len(answer))
                ANLS_value = 0.0 if length == 0 else float(dist) / float(length)
                ANLS_value = 1 - ANLS_value

                if ANLS_value >= 0.5 and ANLS_value > score:
                    score = ANLS_value

    else:
        answers = normalize_homoglyph_nfkc(answers).lower().strip().replace("\n"," ")
        predict = normalize_homoglyph_nfkc(predict).lower().strip().replace("\n"," ")
        if len(answers.split()) < 5:
            if answers in predict:
                score = 1
        else:
            dist = levenshtein_distance(predict, answers)
            length = max(len(predict), len(answers))
            ANLS_value = 0.0 if length == 0 else float(dist) / float(length)
            ANLS_value = 1 - ANLS_value

            if ANLS_value >= 0.5 and ANLS_value > score:
                score = ANLS_value
    
    return score


def cn_vqa_evaluation(predict, answers):
    score = 0
    if type(answers)==list:
        for j in range(len(answers)):
            if isinstance(answers[j], (int, float)):
                answers[j] = str(answers[j])
            answer = str(answers[j]).lower().strip().replace("\n"," ").replace(" ", "")
            if isinstance(predict, (int, float)):
                predict = str(predict)
            predict = predict.lower().strip().replace("\n"," ").replace(" ", "")
            if len(answer.split(",")) < 4:
                if answer in predict:
                    score = 1
            else:
                dist = levenshtein_distance(predict, answer)
                length = max(len(predict), len(answer))
                ANLS_value = 0.0 if length == 0 else float(dist) / float(length)
                ANLS_value = 1 - ANLS_value

                if ANLS_value >= 0.5 and ANLS_value > score:
                    score = ANLS_value

    else:
        answers = answers.lower().strip().replace("\n"," ").replace(" ", "")
        predict = predict.lower().strip().replace("\n"," ").replace(" ", "")
        if len(answers.split(",")) < 4:
            if answers in predict:
                score = 1
            else:
                dist = levenshtein_distance(predict, answers)
                length = max(len(predict), len(answers))
                ANLS_value = 0.0 if length == 0 else float(dist) / float(length)
                ANLS_value = 1 - ANLS_value

                if ANLS_value >= 0.5 and ANLS_value > score:
                    score = ANLS_value
    
    return score


def vqa_evaluation_case_sensitive(predict, answers):
    score = 0
    if type(answers)==list:
        for j in range(len(answers)):
            if isinstance(answers[j], (int, float)):
                answers[j] = str(answers[j])
            answer = normalize_homoglyph_nfkc(str(answers[j])).strip().replace("\n"," ")
            predict = normalize_homoglyph_nfkc(predict).strip().replace("\n"," ")
            if len(answer.split()) < 5:
                if answer in predict:
                    score = 1
            else:
                dist = levenshtein_distance(predict, answer)
                length = max(len(predict), len(answer))
                ANLS_value = 0.0 if length == 0 else float(dist) / float(length)
                ANLS_value = 1 - ANLS_value

                if ANLS_value >= 0.5 and ANLS_value > score:
                    score = ANLS_value

    else:
        answers = normalize_homoglyph_nfkc(answers).strip().replace("\n"," ")
        predict = normalize_homoglyph_nfkc(predict).strip().replace("\n"," ")
        if len(answers.split()) < 5:
            if answers in predict:
                score = 1
            else:
                dist = levenshtein_distance(predict, answers)
                length = max(len(predict), len(answers))
                ANLS_value = 0.0 if length == 0 else float(dist) / float(length)
                ANLS_value = 1 - ANLS_value

                if ANLS_value >= 0.5 and ANLS_value > score:
                    score = ANLS_value
    
    return score


_COUNT_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90,
    "once": 1, "twice": 2, "thrice": 3, "none": 0, "nil": 0,
}
_COUNT_STANDALONE_WORDS = {**_COUNT_WORDS, "no": 0}


def _parse_count_gt(value):
    """Parse a single counting GT reference (int, float, quoted digit, or number word) into int."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return int(round(value))
    s = str(value).strip().strip("'\"").strip().lower()
    s = re.sub(r"\s+times?$", "", s).strip()
    if re.fullmatch(r"-?\d[\d,]*", s):
        return int(s.replace(",", ""))
    if s in _COUNT_STANDALONE_WORDS:
        return _COUNT_STANDALONE_WORDS[s]
    return None


def extract_count_integer(predict):
    """Extract the final integer count from a model prediction.

    Supports pure integers, thousands commas (1,000), negative numbers, English number
    words (zero..twenty, once/twice/thrice/none), and multi-step reasoning text
    (prioritizing explicit final conclusion numbers over the first number).
    """
    if isinstance(predict, bool) or predict is None:
        return None
    if isinstance(predict, int):
        return predict
    if isinstance(predict, float):
        if math.isnan(predict) or math.isinf(predict):
            return None
        return int(round(predict))
    if not isinstance(predict, str) or not predict.strip():
        return None

    s = predict.strip()
    # 1. Direct integer (possibly wrapped in markdown/quotes/punctuation)
    m = re.fullmatch(r"[\s*`$'\"]*(-?\d[\d,]*)[\s*`$'\".!,]*", s)
    if m:
        return int(m.group(1).replace(",", ""))

    # 2. Direct English number word (e.g., "two", "twice", "four times", "none")
    sl = re.sub(r"[^\w\s]", "", s.lower()).strip()
    sl_clean = re.sub(r"\s+times?$", "", sl).strip()
    if sl_clean in _COUNT_STANDALONE_WORDS:
        return _COUNT_STANDALONE_WORDS[sl_clean]

    # 3. Explicit final conclusion patterns (take the last match)
    for pat in (
        r"(?:total|count|answer|result|therefore|thus|so|in total|altogether)[^\d\n]{0,40}?\*\*(-?\d[\d,]*)\*\*",
        r"(?:total|count|answer|result|therefore|thus|so|in total|altogether)[^\d\n]{0,40}?(?<![A-Za-z0-9.])(-?\d[\d,]*)(?![A-Za-z0-9.])",
        r"\*\*(-?\d[\d,]*)\*\*\s*(?:times|occurrences|instances|words|letters|characters|digits|items)?\.?\s*$",
        r"(?:appears?|occurs?|are|is|has|have|contains?)\s+(?:\*\*)?(-?\d[\d,]*)(?:\*\*)?\s+(?:times|occurrences|instances|words|letters|characters)",
    ):
        matches = list(re.finditer(pat, s, re.IGNORECASE))
        if matches:
            return int(matches[-1].group(1).replace(",", ""))

    # 4. Fallback: last standalone integer in the last line containing a number
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    for ln in reversed(lines):
        nums = re.findall(r"(?<![A-Za-z0-9.])(-?\d[\d,]*)(?![A-Za-z0-9.])", ln)
        if nums:
            return int(nums[-1].replace(",", ""))

    # 5. Fallback: English number word in a short sentence (avoid refusal prose like "not possible")
    if len(s) <= 80:
        for w in reversed(re.findall(r"[a-z]+", s.lower())):
            if w in _COUNT_WORDS:
                return _COUNT_WORDS[w]
    return None


def extract_first_number(string):
    match = re.search(r'\d+', string)
    if match:
        return int(match.group())
    return None


def counting_evaluation(predict, answers, eval_method="regression"):
    """Evaluate text counting predictions.

    - 'exact match' (character counting, small counts 0~4): strict Integer Exact Match Accuracy.
    - 'regression' (word counting, dense counts 7~320): Smooth Relative Accuracy
      max(0.0, 1.0 - |pred - gt| / |gt|) with zero-safe handling (gt==0 -> 1.0 iff pred==0).
    """
    pred_num = extract_count_integer(predict)
    if pred_num is None:
        return 0.0

    ref_list = answers if isinstance(answers, list) else [answers]
    gt_nums = [g for g in (_parse_count_gt(a) for a in ref_list) if g is not None]
    if not gt_nums:
        return 0.0

    method = str(eval_method or "regression").strip().lower()
    if method == "exact match":
        return 1.0 if pred_num in gt_nums else 0.0

    best = 0.0
    for g in gt_nums:
        if g == 0:
            score = 1.0 if pred_num == 0 else 0.0
        else:
            score = max(0.0, 1.0 - abs(pred_num - g) / abs(g))
        if score > best:
            best = score
    return best


def math_expression_evaluation(predict, answers):
    score = 0
    if type(answers)==list:
        for j in range(len(answers)):
            answer = answers[j].strip().replace("\n"," ").replace(" ","")
            predict = predict.strip().replace("\n"," ").replace(" ","")
            if answer in predict:
                score = 1
    else:
        answers = answers.strip().replace("\n"," ").replace(" ","")
        predict = predict.strip().replace("\n"," ").replace(" ","")
        if answers in predict:
            score = 1
    return score


def remove_text_tags(latex_str):
    """
    Removes LaTeX \text{...} tags while keeping their content.

    :param latex_str: A string containing LaTeX expressions
    :return: The processed string with \text{...} tags removed
    """

    pattern = r'\\text\{([^{}]*)\}'
    
    processed_str = re.sub(pattern, r'\1', latex_str)
    
    return processed_str


def cn_math_expression_evaluation(predict, answers):
    score = 0

    assert len(answers) == 1
    answers = [remove_text_tags(answers[0])]
    predict = remove_text_tags(predict)

    if type(answers)==list:
        for j in range(len(answers)):
            answer = answers[j].strip().replace("\n"," ").replace(" ","")
            predict = predict.strip().replace("\n"," ").replace(" ","")
            if answer in predict:
                score = 1
    else:
        answers = answers.strip().replace("\n"," ").replace(" ","")
        predict = predict.strip().replace("\n"," ").replace(" ","")
        if answers in predict:
            score = 1
    return score


_CLS_PREFIX_RE = re.compile(
    r"^(?:(?:the\s+)?(?:final\s+)?(?:best\s+)?(?:answer|category|class|label|option|result|type|document\s+type)\s*(?:is|:|=)\s*)",
    re.IGNORECASE,
)


def _normalize_classification_label(text) -> str:
    """Normalize a single classification label: strip wrappers/prefixes/articles, lowercase,
    and remove whitespace & punctuation/special characters."""
    if text is None or isinstance(text, bool):
        return ""
    s = str(text).strip()
    if not s:
        return ""
    s = re.sub(r"^```[a-zA-Z0-9_-]*\s*\n?(.*?)```$", r"\1", s, flags=re.DOTALL).strip()
    s = re.sub(r"^[\s*`\"'()\[\]{}]+|[\s*`\"'()\[\]{}.!?:;,]+$", "", s)
    s = _CLS_PREFIX_RE.sub("", s).strip()
    s = re.sub(r"^[\s*`\"'()\[\]{}]+|[\s*`\"'()\[\]{}.!?:;,]+$", "", s)
    s = re.sub(r"^(?:a|an|the)\s+", "", s, flags=re.IGNORECASE).strip()
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", s.lower())


def classification_evaluation(predict, answers) -> float:
    """Normalized single-label exact match accuracy for closed-set classification tasks.

    Rejects substring false positives (e.g. 'men' in 'women', 'ship' in 'spaceship')
    and multi-class hedging (e.g. 'letter, form, memo') while ignoring case, spaces,
    punctuation/special characters, and brief label wrappers.
    """
    pred_norm = _normalize_classification_label(predict)
    if not pred_norm:
        return 0.0
    ref_list = answers if isinstance(answers, list) else [answers]
    gt_norms = {_normalize_classification_label(a) for a in ref_list}
    gt_norms.discard("")
    if not gt_norms:
        return 0.0
    return 1.0 if pred_norm in gt_norms else 0.0


def reasoning_choice_evaluation(predict, answers):
    """Match an entire option string against any accepted reference."""
    if not isinstance(predict, str):
        return 0
    candidate = ''.join(char for char in predict if char.isalpha())
    references = answers if isinstance(answers, list) else [answers]
    return int(bool(candidate) and candidate in references)


try:
    import sympy as _sympy
    from sympy.parsing.sympy_parser import (
        parse_expr as _sympy_parse_expr,
        standard_transformations as _sympy_std_trans,
        implicit_multiplication_application as _sympy_implicit_mul,
        convert_xor as _sympy_convert_xor,
    )
    _SYMPY_TRANSFORMS = _sympy_std_trans + (_sympy_implicit_mul, _sympy_convert_xor)
except ImportError:
    _sympy = None
    _SYMPY_TRANSFORMS = None

_MATH_SUP_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_MATH_TRAILING_UNIT_RE = re.compile(
    r"(?:\s|\\[,;! ])*(?:"
    r"\\(?:mathrm|text|operatorname)\s*\{[^}]*\}(?:\s*\^\s*\{?\d+\}?)?"
    r"|(?:cm|mm|km|dm|µm|μm|um|nm|m|ft|in|mi|yd|kg|mg|g|lb|lbs|oz|ml|l|hz|khz|mhz|ghz|pa|kpa|mpa|n|j|kj|w|kw|v|a|mol)"
    r"(?:\s*\^\s*\{?\d+\}?|[²³])?"
    r"|(?:years?|yrs?|months?|weeks?|wks?|days?|hours?|hrs?|minutes?|mins?|seconds?|secs?|degrees?|deg|percent|units?|dollars?|cents?|euros?|pounds?|items?|objects?|ways?|times?|people|students?|micrometers?|micrometres?|millimeters?|millimetres?|nanometers?|nanometres?|meters?|metres?|centimeters?|centimetres?|kilometers?|kilometres?|grams?|kilograms?)"
    r"|[°%]"
    r")+\s*$",
    re.IGNORECASE,
)


def _extract_boxed_contents(text: str):
    """Extract all \\boxed{...} contents with balanced brace matching."""
    results = []
    idx = 0
    while True:
        pos = text.find(r"\boxed{", idx)
        if pos == -1:
            break
        start = pos + len(r"\boxed{")
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            results.append(text[start:i - 1].strip())
            idx = i
        else:
            break
    return results


def _extract_math_mc_option(predict: str):
    """Extract the final option letter(s) from a multiple-choice math prediction."""
    if not isinstance(predict, str) or not predict.strip():
        return None
    s = predict.strip()
    boxed = _extract_boxed_contents(s)
    if boxed:
        b = re.sub(r"[^A-Za-z,]", "", boxed[-1]).upper()
        if b and all(len(tok) == 1 and "A" <= tok <= "T" for tok in b.split(",") if tok):
            return b
    # Direct standalone letter or comma-separated letters (e.g. "C", "**G**", "Q,R,S,T")
    m = re.fullmatch(r"[\s*`$(\['\"]*([A-T](?:\s*,\s*[A-T])*)[\s*`$)\]'\".,:]*", s, re.IGNORECASE)
    if m:
        return re.sub(r"\s+", "", m.group(1)).upper()
    # Leading parenthesized option with value like "**(b) -1**"
    m_lead = re.match(r"^[\s*`$]*\(([A-T])\)(?:\s|$)", s, re.IGNORECASE)
    if m_lead and "\n" not in s and len(s) <= 40:
        return m_lead.group(1).upper()
    # Standalone final/first line option (higher priority than mid-reasoning "So F is...")
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if lines:
        m_last = re.fullmatch(r"[\s*`$(\['\"]*([A-T])[\s*`$)\]'\".,:]*", lines[-1], re.IGNORECASE)
        if m_last:
            return m_last.group(1).upper()
        m_first = re.fullmatch(r"[\s*`$(\['\"]*([A-T])[\s*`$)\]'\".,:]*", lines[0], re.IGNORECASE)
        if m_first:
            return m_first.group(1).upper()
    # Explicit conclusion patterns (take the LAST match)
    for pat in (
        r"(?:correct\s+)?(?:answer|option|choice)\s*(?:is|:|=)\s*(?:\*\*|\()?([A-T])(?:\*\*|\))?(?:\b|[.,\s]|$)",
        r"corresponds\s+to\s+(?:option|choice)\s*(?:\*\*|\()?([A-T])(?:\*\*|\))?(?:\b|[.,\s]|$)",
        r"^\s*\*\*([A-T])\*\*\s*$",
        r"(?:therefore|thus|so|hence)[^A-Za-z\n]{0,30}(?:option|choice|answer)?\s*(?:is|:)?\s*(?:\*\*|\()?([A-T])(?:\*\*|\))?(?:\b|[.,\s]|$)",
    ):
        matches = list(re.finditer(pat, s, re.IGNORECASE | re.MULTILINE))
        if matches:
            return matches[-1].group(1).upper()
    return None


def _strip_outer_math_wrappers(s: str) -> str:
    c = s.strip()
    c = re.sub(r"^```[a-zA-Z0-9_-]*\s*\n?(.*?)```$", r"\1", c, flags=re.DOTALL).strip()
    for _ in range(3):
        prev = c
        c = re.sub(r"^\*\*(.+?)\*\*$", r"\1", c, flags=re.DOTALL).strip()
        c = re.sub(r"^`(.+?)`$", r"\1", c, flags=re.DOTALL).strip()
        c = re.sub(r"^\\\((.+?)\\\)$", r"\1", c, flags=re.DOTALL).strip()
        c = re.sub(r"^\\\[(.+?)\\\]$", r"\1", c, flags=re.DOTALL).strip()
        c = re.sub(r"^\$\$(.+?)\$\$$", r"\1", c, flags=re.DOTALL).strip()
        c = re.sub(r"^\$(.+?)\$$", r"\1", c, flags=re.DOTALL).strip()
        c = c.strip()
        if c == prev:
            break
    return c.rstrip(".,;:")


def _extract_math_final_candidate(predict: str) -> str:
    s = str(predict).strip()
    if not s:
        return ""
    boxed = _extract_boxed_contents(s)
    if boxed:
        return _strip_outer_math_wrappers(boxed[-1])
    # Unwrap whole-string display math / code fences (e.g. "\[\n42\n\]") before line splitting
    s = _strip_outer_math_wrappers(s)
    if not s:
        return ""
    if "\n" not in s and len(s) <= 180:
        c = re.sub(r"^(?:the\s+)?(?:final\s+)?answer\s*(?:is|:|=)\s*", "", s, flags=re.IGNORECASE).strip()
        return _strip_outer_math_wrappers(c)
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if lines:
        last_ln = lines[-1]
        # Prefer a concise standalone final line (e.g. "**-5**", "**2**", "**-4l³ + 69l²**")
        if len(last_ln) <= 80 and (
            re.fullmatch(r"\*\*.+?\*\*\.?", last_ln)
            or re.fullmatch(r"[\$\\(`].+?[\$\\)`]\.?", last_ln)
            or len(re.findall(r"[A-Za-z]{4,}", last_ln)) == 0
        ):
            return _strip_outer_math_wrappers(last_ln)
    for pat in (
        r"(?:final\s+)?answer\s*(?:is|:|=)\s*(.+)$",
        r"(?:therefore|thus|so),?\s+(?:the\s+(?:final\s+)?answer\s+is\s+|the\s+value\s+is\s+)?(.+)$",
    ):
        matches = list(re.finditer(pat, s, re.IGNORECASE | re.MULTILINE))
        if matches:
            return _strip_outer_math_wrappers(matches[-1].group(1))
    return _strip_outer_math_wrappers(lines[-1]) if lines else ""


def _latex_to_sympy_str(s: str, strip_units: bool = False) -> str:
    c = _strip_outer_math_wrappers(s)
    if strip_units:
        # Strip trailing base subscript / unit both before and after unwrapping outer math delimiters
        c = re.sub(r"(?<=\d)_(?:\{\d+\}|\d+)\s*$", "", c).strip()
        c = _MATH_TRAILING_UNIT_RE.sub("", c).strip()
        c = _strip_outer_math_wrappers(c)
        c = re.sub(r"(?<=\d)_(?:\{\d+\}|\d+)\s*$", "", c).strip()
        c = _MATH_TRAILING_UNIT_RE.sub("", c).strip()
    c = c.replace(r"\left", "").replace(r"\right", "")
    c = c.replace(r"\,", "").replace(r"\;", "").replace(r"\!", "").replace(r"\ ", " ")
    c = c.replace("−", "-").replace("–", "-").replace("—", "-")
    # Unicode superscripts (e.g. 10⁻¹³)
    c = re.sub(r"10([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)", lambda m: f"10**({m.group(1).translate(_MATH_SUP_MAP)})", c)
    c = re.sub(r"([a-zA-Z0-9)])([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)", lambda m: f"{m.group(1)}**({m.group(2).translate(_MATH_SUP_MAP)})", c)
    c = c.replace("×", "*").replace("·", "*").replace(r"\times", "*").replace(r"\cdot", "*")
    c = c.replace("÷", "/").replace(r"\div", "/")
    c = c.replace("π", "pi").replace(r"\pi", "pi")
    c = re.sub(r"\\(?:text|mathrm)\s*\{([^{}]*)\}", r"\1", c)
    for _ in range(5):
        new_c = re.sub(r"\\(?:d|t)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"((\1)/(\2))", c)
        if new_c == c:
            break
        c = new_c
    for _ in range(5):
        new_c = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"sqrt(\1)", c)
        if new_c == c:
            break
        c = new_c
    c = re.sub(r"√(\d+)", r"sqrt(\1)", c)
    c = re.sub(r"\^\{?\\circ\}?|°", "", c)
    c = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", c)
    c = c.replace("{", "(").replace("}", ")")
    return c.strip()


def _try_sympy_parse(s: str, strip_units: bool = False):
    if _sympy is None or not s or len(s) > 220:
        return None
    cleaned = _latex_to_sympy_str(s, strip_units=strip_units)
    if not cleaned:
        return None
    if len(re.findall(r"[a-zA-Z]{4,}", cleaned)) > 2 and not any(
        k in cleaned for k in ("sqrt", "sin", "cos", "tan", "log", "exp")
    ):
        return None
    try:
        return _sympy_parse_expr(cleaned, transformations=_SYMPY_TRANSFORMS, evaluate=True)
    except Exception:
        return None


def _is_pure_integer_gt(gt_str: str, gt_expr) -> bool:
    if gt_expr is None or not getattr(gt_expr, "is_Integer", False):
        return False
    s = gt_str.strip()
    return bool(re.fullmatch(r"[+-]?\d+", s))


def _split_math_collection(s: str):
    """Split a comma-separated math set/list/tuple into top-level elements (preserving thousands commas)."""
    c = _strip_outer_math_wrappers(s).strip()
    if not c:
        return None
    # Strip outer set/list delimiters (e.g. \left\{...\right\}, \{...\}, {...}, [...])
    for pat in (
        r"^\\left\\\{(.+)\\right\\\}$",
        r"^\\\{(.+)\\\}$",
        r"^\\left\[(.+)\\right\]$",
        r"^\\left\((.+)\\right\)$",
        r"^\{(.+)\}$",
        r"^\[(.+)\]$",
        r"^\((.+)\)$",
    ):
        m = re.fullmatch(pat, c, flags=re.DOTALL)
        if m:
            c = m.group(1).strip()
            break
    # Do not split pure thousands-formatted numbers like "59,056,088,900,000"
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+", c):
        return None
    parts = []
    buf = []
    depth = 0
    for i, ch in enumerate(c):
        if ch in "{([":
            depth += 1
            buf.append(ch)
        elif ch in "})]":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            # Skip thousands separator comma inside a number
            prev_is_digit = i > 0 and c[i - 1].isdigit()
            next_is_3digits = bool(re.match(r"\d{3}(?:\D|$)", c[i + 1:]))
            if prev_is_digit and next_is_3digits:
                buf.append(ch)
            else:
                parts.append("".join(buf).strip())
                buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf).strip())
    parts = [p for p in parts if p]
    return parts if len(parts) >= 2 else None


def _math_single_equiv(cand: str, gt_s: str, rel_tol: float = 1e-4) -> bool:
    """Check whether a single math candidate expression matches a single GT expression."""
    gt_norm = re.sub(r"\s+", "", _strip_outer_math_wrappers(gt_s).lower())
    cand_rhs = cand.split("=")[-1].strip() if ("=" in cand and "=" not in gt_s) else cand
    for c_try in (cand, cand_rhs, _MATH_TRAILING_UNIT_RE.sub("", cand_rhs).strip()):
        c_norm = re.sub(r"\s+", "", _strip_outer_math_wrappers(c_try).lower())
        if c_norm and c_norm == gt_norm:
            return True

    e_g = _try_sympy_parse(gt_s, strip_units=False)
    if e_g is None:
        return False

    for su in (False, True):
        e_p = _try_sympy_parse(cand_rhs, strip_units=su)
        if e_p is None:
            continue

        # 1. Exact symbolic equivalence
        try:
            if _sympy.simplify(e_p - e_g) == 0:
                return True
        except Exception:
            pass

        # 2. Numeric tolerance: pure integers allow only machine-precision float noise (<= 1e-5);
        # non-integers allow relative tolerance `rel_tol`.
        is_int_gt = _is_pure_integer_gt(gt_s, e_g)
        try:
            vp = complex(e_p.evalf())
            vg = complex(e_g.evalf())
            if abs(vp.imag) < 1e-9 and abs(vg.imag) < 1e-9:
                fp, fg = vp.real, vg.real
                if math.isfinite(fp) and math.isfinite(fg):
                    if is_int_gt:
                        if abs(fp - fg) <= 1e-5:
                            return True
                    elif fg == 0:
                        if abs(fp) <= 1e-9:
                            return True
                    elif abs(fp - fg) / abs(fg) <= rel_tol:
                        return True
        except Exception:
            pass
    return False


def math_qa_evaluation(predict, answers, eval_method=None, rel_tol: float = 1e-4) -> float:
    """Evaluate Math QA predictions using strict MC option extraction or SymPy equivalence.

    - Multiple-choice branch (eval_method == 'multiple choice' or single-letter option GT):
      extracts the final option letter(s) from boxed/standalone/conclusion patterns.
    - Open-ended branch: extracts final answer, checks normalized text equality, then SymPy
      symbolic equivalence (simplify(p - g) == 0), then relative numeric tolerance (1e-4)
      ONLY for non-integer decimal/scientific/irrational GTs (pure integers require exact match).
      Also supports element-wise unordered matching for comma-separated multi-value / set answers.
    """
    if not isinstance(predict, str) or not predict.strip():
        return 0.0

    ref_list = [str(a).strip() for a in (answers if isinstance(answers, list) else [answers]) if str(a).strip()]
    if not ref_list:
        return 0.0

    is_mc = (str(eval_method or "").strip().lower() == "multiple choice") or (
        len(ref_list) == 1 and bool(re.fullmatch(r"[A-Ta-t]", ref_list[0]))
    )
    if is_mc:
        opt = _extract_math_mc_option(predict)
        if opt is None:
            return 0.0
        gt_opts = {re.sub(r"\s+", "", a).upper() for a in ref_list}
        return 1.0 if opt in gt_opts else 0.0

    cand = _extract_math_final_candidate(predict)
    if not cand:
        return 0.0

    for gt_s in ref_list:
        if _math_single_equiv(cand, gt_s, rel_tol=rel_tol):
            return 1.0

        # Multi-value / set / list element-wise equivalence (e.g. \left\{-1,\frac{15}{179},...\right\})
        cand_rhs = cand.split("=")[-1].strip() if ("=" in cand and "=" not in gt_s) else cand
        g_parts = _split_math_collection(gt_s)
        if g_parts:
            p_parts = _split_math_collection(cand_rhs)
            if p_parts and len(p_parts) == len(g_parts):
                used = [False] * len(p_parts)
                all_matched = True
                for g_elem in g_parts:
                    found = False
                    for idx, p_elem in enumerate(p_parts):
                        if not used[idx] and _math_single_equiv(p_elem, g_elem, rel_tol=rel_tol):
                            used[idx] = True
                            found = True
                            break
                    if not found:
                        all_matched = False
                        break
                if all_matched:
                    return 1.0

    return 0.0


# =============================================================================
# Three-Track VQA Evaluation (Track 1 MC, Track 2 Strict Fast Path, Track 3 LLM)
# =============================================================================

_VQA_MC_REFUSAL_RE = re.compile(
    r"(?:无正确选项|无正确答案|没有正确选项|没有正确答案|以上(?:选项)?均不正确|均不正确|none\s+of\s+the\s+above|no\s+correct\s+(?:option|answer|choice))",
    re.IGNORECASE,
)
_VQA_MC_HEDGE_RE = re.compile(
    r"(?<![A-Za-z])([A-T])\s*(?:/|or|或|或者)\s*([A-T])(?![A-Za-z])",
    re.IGNORECASE,
)
_VQA_YES_SET = {"yes", "true", "是", "对", "正确"}
_VQA_NO_SET = {"no", "false", "否", "错", "错误"}
_VQA_YN_ALL = _VQA_YES_SET | _VQA_NO_SET
_VQA_CN_NUM_MAP = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}
_VQA_NUMERIC_GT_RE = re.compile(
    r"^(?:about|approx\.?|approximately|~|≈|\$|€|£|¥|usd|rmb)?\s*"
    r"[+-]?\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?(?:\s*[×x*]\s*10\^?[+-]?\d+)?"
    r"(?:\s*(?:%|°|degrees?|percent|watts?|w|l|liters?|litres?|ml|m|cm|mm|km|ft|feet|in|inches|miles?|mi|kg|g|mg|lbs?|pounds?|oz|dollars?|cents?|euros?|s|sec|secs|seconds?|min|mins|minutes?|h|hr|hrs|hours?|days?|weeks?|months?|years?|yrs?|times?|items?|people|students?|kj|kcal|hz|khz|mhz|ghz|pa|kpa|mpa|v|a|n|j|mol|位|个|家|名|人|次|年|月|日|天|小时|分钟|秒|元|美元|米|厘米|千米|公里|克|千克|公斤|升|毫升|度|瓦|千瓦))?"
    r"\.?$",
    re.IGNORECASE,
)
_VQA_GAUGE_Q_RE = re.compile(
    r"\b(?:reading|dial|gauge|meter|photometer|gravimeter|astrolabe|speedometer|thermometer|"
    r"odometer|barometer|voltmeter|ammeter|manometer|altimeter|tachometer|hygrometer|compass|"
    r"protractor|scale|needle|pointer)\b",
    re.IGNORECASE,
)
_VQA_APPROX_GT_RE = re.compile(r"(?:^|\b)(?:approx\.?|approximately|about)\b|[~≈]", re.IGNORECASE)
_VQA_NUM_REFUSAL_RE = re.compile(
    r"\b(?:not\s+visible|cannot\s+determine|can't\s+determine|unable\s+to\s+determine|"
    r"doesn't\s+show|does\s+not\s+show|not\s+shown|not\s+provided|missing|blank)\b|"
    r"无法确定|看不清|未提供|没有显示",
    re.IGNORECASE,
)


def _extract_vqa_mc_options(predict: str, is_multi: bool = False):
    """Extract final option letter(s) from a bilingual (EN/CN) VQA multiple-choice prediction.

    Returns a sorted uppercase string of unique option letters (e.g. 'C' or 'CD'),
    or None if refusal, hedging ('A/B', 'A or B', 'A或B'), or no clear conclusion is found.
    """
    if not isinstance(predict, str) or not predict.strip():
        return None
    s = predict.strip()
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]

    # 0. Reject explicit refusal in first line or short response
    if lines and _VQA_MC_REFUSAL_RE.search(lines[0]):
        return None
    if len(s) <= 80 and _VQA_MC_REFUSAL_RE.search(s):
        return None

    # 1. \boxed{...}
    boxed = _extract_boxed_contents(s)
    if boxed:
        b = boxed[-1].strip()
        if _VQA_MC_HEDGE_RE.search(b):
            return None
        letters = re.findall(r"[A-T]", b.upper())
        if letters and len(re.sub(r"[A-Ta-t,\s、，和与&+()（）.]", "", b)) == 0:
            uniq = "".join(sorted(set(letters)))
            return uniq if is_multi else (uniq if len(uniq) == 1 else None)

    # 2. Direct standalone option letters (e.g. "C", "J", "**CD**", "C、D", "(C)")
    m_direct = re.fullmatch(
        r"[\s*`$(\['\"（【]*([A-T](?:[\s,、，和与&+]*[A-T])*)[\s*`$)\]'\".,:。）】]*",
        s,
        re.IGNORECASE,
    )
    if m_direct:
        if _VQA_MC_HEDGE_RE.search(s):
            return None
        letters = re.findall(r"[A-T]", m_direct.group(1).upper())
        uniq = "".join(sorted(set(letters)))
        return uniq if is_multi else (uniq if len(uniq) == 1 else None)

    # 3. Standalone last or first line, or leading option header like "**G. 7.70 eV**"
    if lines:
        for ln in ([lines[-1], lines[0]] if len(lines) >= 2 else [lines[0]]):
            if _VQA_MC_HEDGE_RE.search(ln):
                continue
            m_ln = re.fullmatch(
                r"[\s*`$(\['\"（【]*([A-T](?:[\s,、，和与&+]*[A-T])*)[\s*`$)\]'\".,:。）】]*",
                ln,
                re.IGNORECASE,
            )
            if m_ln:
                letters = re.findall(r"[A-T]", m_ln.group(1).upper())
                uniq = "".join(sorted(set(letters)))
                return uniq if is_multi else (uniq if len(uniq) == 1 else None)
        if not is_multi:
            first_ln = lines[0]
            if not _VQA_MC_HEDGE_RE.search(first_ln):
                m_hdr = re.match(
                    r"^[\s*`]*[\(\[（]?([A-T])[\)\]）]?[\.\:：、\s]",
                    first_ln,
                )
                if m_hdr and (
                    re.match(r"^[\s*`]*([A-T])\.\s", first_ln)
                    or re.match(r"^[\s*`]*[\(\[（]([A-T])[\)\]）](?:\s|$)", first_ln)
                ):
                    return m_hdr.group(1).upper()

    # 4. Explicit EN/CN conclusion patterns (take LAST match); allow double wrappers like "**(e)**"
    opt_pat = r"([A-T](?:[\s,、，和与&+]*[A-T])*)" if is_multi else r"([A-T])"
    lw = r"(?:\*\*|`|【|\[|\(|（){0,2}"
    rw = r"(?:\*\*|`|】|\]|\)|）){0,2}"
    patterns = (
        rf"(?:正确(?:的)?答案|最终答案|答案|正确(?:的)?选项|故选|应选|选择)\s*(?:是|为|:|：|=)?\s*{lw}{opt_pat}{rw}(?![A-Za-z])",
        rf"(?:correct\s+)?(?:answer|option|choice)\s*(?:is|are|:|=)\s*{lw}{opt_pat}{rw}(?![A-Za-z])",
        rf"(?:therefore|thus|so|hence|综上所述|因此|所以|故)[^A-Za-z\n]{{0,30}}(?:选|选择|答案|选项|option|choice|answer)?\s*(?:是|为|is|:|：)?\s*{lw}{opt_pat}{rw}(?![A-Za-z])",
    )
    for pat in patterns:
        matches = list(re.finditer(pat, s, re.IGNORECASE | re.MULTILINE))
        if matches:
            last_m = matches[-1]
            ctx = s[max(0, last_m.start() - 6):min(len(s), last_m.end() + 10)]
            if _VQA_MC_HEDGE_RE.search(ctx):
                return None
            letters = re.findall(r"[A-T]", last_m.group(1).upper())
            if letters:
                uniq = "".join(sorted(set(letters)))
                return uniq if is_multi else (uniq if len(uniq) == 1 else None)

    return None


def vqa_mc_evaluation(predict, answers) -> float:
    """Track 1: Deterministic bilingual (EN/CN) multiple-choice evaluation (0 LLM).

    - Single-choice: exact letter match (handles multi-format aliases like ['c', '(c)', 'C'], A-T).
    - Multi-choice: unordered set equality (`set(pred) == set(gt)`).
    - Rejects refusals ('无正确选项') and hedging ('A/B', 'A or B', 'A或B').
    """
    ref_list = answers if isinstance(answers, list) else [answers]
    gt_sets = set()
    is_multi = False
    for a in ref_list:
        letters = re.findall(r"[A-T]", str(a).upper())
        if letters:
            uniq = "".join(sorted(set(letters)))
            gt_sets.add(uniq)
            if len(uniq) > 1:
                is_multi = True
    if not gt_sets:
        return 0.0
    opt = _extract_vqa_mc_options(predict, is_multi=is_multi)
    if opt is None:
        return 0.0
    return 1.0 if opt in gt_sets else 0.0


def _normalize_vqa_short_text(text: str, lang: str = "en") -> str:
    if not isinstance(text, str):
        return ""
    s = text.strip()
    if not s:
        return ""
    s = re.sub(r"^```[a-zA-Z0-9_-]*\s*\n?(.*?)```$", r"\1", s, flags=re.DOTALL).strip()
    for _ in range(3):
        prev = s
        s = re.sub(r"^[\s*`\"'()\[\]{}“”‘’（）【】]+|[\s*`\"'()\[\]{}“”‘’（）【】.!?:;,。！？：；，]+$", "", s)
        s = re.sub(
            r"^(?:(?:the\s+)?(?:final\s+)?answer\s*(?:is|:|=)\s*|答案(?:是|为|:|：)\s*)",
            "",
            s,
            flags=re.IGNORECASE,
        ).strip()
        if s == prev:
            break
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-").replace("−", "-")
    if lang == "cn":
        try:
            from page_ocr_metric import to_simplified_chinese
            s = to_simplified_chinese(s)
        except Exception:
            pass
        return re.sub(r"[\s\u3000]+", "", s).lower()
    s = re.sub(r"^(?:a|an|the)\s+", "", s, flags=re.IGNORECASE).strip()
    return re.sub(r"\s+", " ", s).lower()


def _try_vqa_yesno_fast_path(predict: str, valid_refs):
    """Track 2A: Deterministic Yes/No & True/False boundary match."""
    gt_vals = set()
    for r in valid_refs:
        rl = re.sub(r"[\s.!?,。！？，]+$", "", r.lower())
        if rl in _VQA_YES_SET:
            gt_vals.add("yes")
        elif rl in _VQA_NO_SET:
            gt_vals.add("no")
        else:
            return False, 0.0, ""
    if not gt_vals:
        return False, 0.0, ""

    s = predict.strip()
    # Reject explicit hedging
    if re.search(r"\b(?:yes\s+or\s+no|true\s+or\s+false|both\s+yes\s+and\s+no)\b|无法确定|不确定", s, re.IGNORECASE):
        return False, 0.0, ""

    m_lead = re.match(
        r"^[\s*`\"']*(yes|no|true|false|是|否|对|错|正确|错误)(?:\b|[.,!?;:\s，。！？；：]|$)",
        s,
        re.IGNORECASE,
    )
    if m_lead:
        tok = m_lead.group(1).lower()
        p_val = "yes" if tok in _VQA_YES_SET else "no"
        return True, (1.0 if p_val in gt_vals else 0.0), f"fast_path_yesno:{tok}"

    m_conc = list(
        re.finditer(
            r"(?:final\s+answer|answer|statement|conclusion)\s*(?:is|:|=)\s*(?:\*\*|`)?(yes|no|true|false)\b",
            s,
            re.IGNORECASE,
        )
    )
    if m_conc:
        tok = m_conc[-1].group(1).lower()
        p_val = "yes" if tok in _VQA_YES_SET else "no"
        return True, (1.0 if p_val in gt_vals else 0.0), f"fast_path_yesno:{tok}"

    return False, 0.0, ""


def _parse_vqa_simple_number(s: str):
    if not isinstance(s, str):
        return None
    c = _strip_outer_math_wrappers(s).strip()
    c = re.sub(r"^(?:about|approx\.?|approximately|~|≈|\$|€|£|¥|usd|rmb)\s*", "", c, flags=re.IGNORECASE).strip()
    if c in _VQA_CN_NUM_MAP:
        return float(_VQA_CN_NUM_MAP[c]), True
    if len(c) == 2 and c[0] in _VQA_CN_NUM_MAP and c[1] in "位个家名人次":
        return float(_VQA_CN_NUM_MAP[c[0]]), True
    c_no_u = re.sub(
        r"\s*(?:位|个|家|名|人|次|元|美元|米|厘米|千米|公里|克|千克|公斤|升|毫升|度|瓦|千瓦|"
        r"watts?|liters?|litres?|dollars?|cents?|euros?|seconds?|secs?|minutes?|mins?|hours?|hrs?|"
        r"years?|days?|percent|%|°|[a-z]{1,3})\.?$",
        "",
        c,
        flags=re.IGNORECASE,
    ).strip()
    c_no_u = c_no_u.replace(",", "")
    if re.fullmatch(r"[+-]?\d+", c_no_u):
        return float(int(c_no_u)), True
    if re.fullmatch(r"[+-]?\d+\.\d+", c_no_u):
        return float(c_no_u), False
    return None


def _is_vqa_numeric_gt(valid_refs) -> bool:
    for a in valid_refs:
        al = a.strip()
        if al in _VQA_CN_NUM_MAP or (len(al) == 2 and al[0] in _VQA_CN_NUM_MAP and al[1] in "位个家名人次"):
            return True
        if _VQA_NUMERIC_GT_RE.fullmatch(al):
            return True
    return False


def _is_vqa_gauge_or_approx(question: str, valid_refs) -> bool:
    if isinstance(question, str) and _VQA_GAUGE_Q_RE.search(question):
        return True
    return any(_VQA_APPROX_GT_RE.search(a) for a in valid_refs)


def _extract_vqa_numeric_candidates(predict: str, is_gauge: bool = False):
    """Extract high-precision final numeric candidates from a VQA prediction."""
    if not isinstance(predict, str) or not predict.strip():
        return []
    if _VQA_NUM_REFUSAL_RE.search(predict):
        return []
    cands = []
    primary = _extract_math_final_candidate(predict)
    if primary:
        cands.append(primary)

    if is_gauge:
        lines = [ln.strip() for ln in predict.splitlines() if ln.strip()]
        if lines:
            first_ln = lines[0]
            # Heading or concise opening answer like "# About 172.5 hours" or "It will take about **173 hours**."
            m_hdr = re.match(
                r"^#+\s*(?:about|approx\.?|approximately|~|≈)?\s*(?:\*\*)?([+-]?\d[\d,]*(?:\.\d+)?)\b",
                first_ln,
                re.IGNORECASE,
            )
            if m_hdr:
                cands.append(m_hdr.group(1))
            m_bold = re.search(
                r"(?:take|takes|consume|consumes|be|is|equals?|approximately|about)\s+(?:about\s+|approximately\s+)?\*\*([+-]?\d[\d,]*(?:\.\d+)?)(?:\s*[a-zA-Z°%]+)?\*\*",
                first_ln,
                re.IGNORECASE,
            )
            if m_bold:
                cands.append(m_bold.group(1))
        # Final equation RHS like "= \mathbf{172.5\ hours}" or "= 172.8" or "= **174 hours**"
        eq_matches = list(
            re.finditer(
                r"=\s*(?:\\mathbf\{|\\textbf\{|\\boxed\{|\*\*)?\s*([+-]?\d[\d,]*(?:\.\d+)?)",
                predict,
            )
        )
        if eq_matches:
            cands.append(eq_matches[-1].group(1))

    # Deduplicate preserving order
    seen = set()
    uniq = []
    for c in cands:
        cs = c.strip()
        if cs and cs not in seen:
            seen.add(cs)
            uniq.append(cs)
    return uniq


def _try_vqa_numeric_fast_path(predict: str, valid_refs, question: str = "", rel_tol: float = 1e-4):
    """Track 2C: Strict numeric/SymPy equivalence fast path (zero false positives).

    - Standard numeric questions: pure integers require exact equality; non-integers allow `rel_tol=1e-4`.
    - Analog dial/gauge/reading or approximate GT questions: deterministic `rel_tol=0.02` (2%).
    Non-hits return (False, 0.0, '') and fall through to Track 3 LLM Judge.
    """
    if not _is_vqa_numeric_gt(valid_refs):
        return False, 0.0, ""
    is_gauge = _is_vqa_gauge_or_approx(question, valid_refs)
    eff_tol = 0.02 if is_gauge else rel_tol

    cands = _extract_vqa_numeric_candidates(predict, is_gauge=is_gauge)
    if not cands:
        return False, 0.0, ""

    for cand in cands:
        cand_clean = re.sub(
            r"^(?:about|approx\.?|approximately|~|≈|\$|€|£|¥|usd|rmb)\s*",
            "",
            cand,
            flags=re.IGNORECASE,
        ).strip()
        for gt_s in valid_refs:
            gt_clean = re.sub(
                r"^(?:about|approx\.?|approximately|~|≈|\$|€|£|¥|usd|rmb)\s*",
                "",
                gt_s,
                flags=re.IGNORECASE,
            ).strip()
            if _math_single_equiv(cand_clean, gt_clean, rel_tol=eff_tol):
                return True, 1.0, ("fast_path_gauge_2pct" if is_gauge else "fast_path_numeric_sympy")
            p_parsed = _parse_vqa_simple_number(cand_clean)
            g_parsed = _parse_vqa_simple_number(gt_clean)
            if p_parsed is not None and g_parsed is not None:
                pv, _ = p_parsed
                gv, g_is_int = g_parsed
                if g_is_int and not is_gauge:
                    if pv == gv:
                        return True, 1.0, "fast_path_numeric_int"
                else:
                    if (gv == 0 and abs(pv) <= 1e-9) or (gv != 0 and abs(pv - gv) / abs(gv) <= eff_tol):
                        return True, 1.0, ("fast_path_gauge_2pct" if is_gauge else "fast_path_numeric_float")
    return False, 0.0, ""


def vqa_fast_path_check(predict, answers, eval_method=None, lang: str = "en", question: str = ""):
    """Run Track 1 (deterministic MC) and Track 2 (zero-false-positive short-answer fast path).

    Returns (decided: bool, score: float, judge_source: str, valid_refs: list[str]).
    If decided is False, the prediction must be routed to Track 3 (LLM-as-a-Judge).
    """
    ref_list = answers if isinstance(answers, list) else [answers]
    valid_refs = [str(a).strip() for a in ref_list if isinstance(a, (str, int, float)) and str(a).strip()]
    if not valid_refs:
        return True, 0.0, "empty_reference", []

    if not isinstance(predict, str) or not predict.strip():
        return True, 0.0, "fast_path_empty", valid_refs

    ev = str(eval_method or "").strip().lower()
    if ev == "multiple choice":
        return True, vqa_mc_evaluation(predict, valid_refs), "track1_mc", valid_refs

    # Track 2A: Yes/No & True/False
    decided, sc, src = _try_vqa_yesno_fast_path(predict, valid_refs)
    if decided:
        return True, sc, src, valid_refs

    # Track 2B: Normalized exact match (and simple date/time/hyphen equivalence)
    p_norm = _normalize_vqa_short_text(predict, lang=lang)
    if p_norm:
        p_hyphen = re.sub(r"[-\s]+", " ", p_norm) if lang != "cn" else p_norm
        p_dt = re.sub(r"[-/.]", "-", p_norm)
        for r in valid_refs:
            r_norm = _normalize_vqa_short_text(r, lang=lang)
            if not r_norm:
                continue
            if p_norm == r_norm:
                return True, 1.0, "fast_path_exact", valid_refs
            if lang != "cn" and p_hyphen == re.sub(r"[-\s]+", " ", r_norm):
                return True, 1.0, "fast_path_exact_hyphen", valid_refs
            if re.search(r"\d[-/.]\d", r_norm) and p_dt == re.sub(r"[-/.]", "-", r_norm):
                return True, 1.0, "fast_path_datetime", valid_refs

    # Track 2C: Strict numeric/SymPy equivalence (2% tol for gauge/approx, strict otherwise)
    decided, sc, src = _try_vqa_numeric_fast_path(predict, valid_refs, question=question, rel_tol=1e-4)
    if decided:
        return True, sc, src, valid_refs

    return False, 0.0, "route_to_track3", valid_refs


def vqa_three_track_evaluation(
    predict,
    answers,
    question: str = "",
    task_type: str = "reasoning VQA en",
    eval_method=None,
    lang: str = "en",
    judge_client=None,
    return_detail: bool = False,
):
    """Unified 3-Track VQA Evaluator for the 7 VQA-like tasks in OCRBench v2.

    - Track 1 (Deterministic MC, 0 LLM): unified EN/CN single & unordered multi-choice scorer.
    - Track 2 (Zero-FP Short-Answer Fast Path, 0 LLM): Yes/No boundary, normalized exact,
      and strict SymPy/numeric equivalence (pure int exact, float 1e-4, gauge/approx 2%).
    - Track 3 (Rubric-based LLM-as-a-Judge, 0/1 binary): handles long open-ended answers,
      paraphrases, verbose explanations, and catches substring FPs.
    """
    decided, sc, src, valid_refs = vqa_fast_path_check(
        predict, answers, eval_method=eval_method, lang=lang, question=question
    )
    if decided:
        detail = {"score": float(sc), "judge_source": src, "reason": src}
        return detail if return_detail else float(sc)

    from llm_judge import VQA_PROMPT_VERSION, format_vqa_messages, get_default_judge

    client = judge_client if judge_client is not None else get_default_judge()
    q_text = question if isinstance(question, str) else ""
    messages = format_vqa_messages(task_type, q_text, predict.strip(), valid_refs)
    fallback = float(cn_vqa_evaluation(predict, valid_refs) if lang == "cn" else vqa_evaluation(predict, valid_refs))
    res = client.judge_single(
        task_type=task_type,
        prompt_version=VQA_PROMPT_VERSION,
        messages=messages,
        question=q_text,
        references=valid_refs,
        prediction=predict.strip(),
        max_score=1,
        fallback_score=fallback,
    )
    return res if return_detail else float(res["score"])


if __name__ == "__main__":
    test_predict = "apple pie and banana"
    test_answers = ["apple", "banana pie", "apple pie and orange"]

    vqa_score = vqa_evaluation(test_predict, test_answers)
    print(f"VQA evaluation score for predict '{test_predict}' and answers {test_answers}: {vqa_score}")

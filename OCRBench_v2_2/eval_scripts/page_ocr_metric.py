import json
import argparse
import nltk
from nltk.metrics import precision, recall, f_measure
import numpy as np
try:
    import jieba
except ImportError:
    jieba = None
import re
import unicodedata
from nltk.translate import meteor_score


def contain_chinese_string(text):
    chinese_pattern = re.compile(r'[\u4e00-\u9fa5]')
    return bool(chinese_pattern.search(text))

def cal_per_metrics(pred, gt):
    metrics = {}

    if contain_chinese_string(gt) or contain_chinese_string(pred):
        if jieba is not None:
            reference = jieba.lcut(gt)
            hypothesis = jieba.lcut(pred)
        else:
            reference = list(gt)
            hypothesis = list(pred)
    else:
        reference = gt.split()
        hypothesis = pred.split()

    metrics["bleu"] = nltk.translate.bleu([reference], hypothesis)
    metrics["meteor"] = meteor_score.meteor_score([reference], hypothesis)

    reference = set(reference)
    hypothesis = set(hypothesis)
    metrics["f_measure"] = f_measure(reference, hypothesis)

    metrics["precision"] = precision(reference, hypothesis)
    metrics["recall"] = recall(reference, hypothesis)
    metrics["edit_dist"] = 1.0 - ocr_edit_score(pred, gt)
    return metrics


def ocr_edit_score(pred, gt):
    """Character-level similarity, 1 - NED, on the provided strings."""
    if not isinstance(pred, str) or not isinstance(gt, str):
        return 0.0
    length = max(len(pred), len(gt))
    if not length:
        return 1.0
    try:
        from Levenshtein import distance
    except ImportError:
        try:
            from jellyfish import levenshtein_distance as distance
        except ImportError:
            distance = nltk.edit_distance
    return 1.0 - distance(pred, gt) / length


_OCR_EN_PUNCT_TRANS = str.maketrans({
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
    "–": "-",
    "—": "-",
    "\u00a0": " ",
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

_OCR_CN_PUNCT_TRANS = str.maketrans({
    ":": "：",
    ",": "，",
    ";": "；",
    "(": "（",
    ")": "）",
    "?": "？",
    "!": "！",
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
    "＋": "+",
})

# Standard deterministic Traditional -> Simplified fallback mapping (many-to-one)
_T2S_TRAD = (
    "來個們儘優兩別則動務勞卻員問嗎嗚國圖報場壇夠媽孫學實寧寵寶將專對導尷師帶幾廠張從徹愛態慚應捨捲掛採換損攤敗時曉書會業樑標樣橋機歷歸氣沒溝滿灣為無煩營爺爾獄獨現瓊產當瘋發盡監瞭禮穩窺簡紀納紙結給統經綜線編縣總繼續習聞聯聲職腦臥臺與興萬蔣蕭蘇號裏製見規覺記訪詢話該認說誰課調談論諧諮講謝識讀變讓讚豈負費賄資軍較輝輪轉辦這連過遲選還銀錄鎮長開間關陳陸雖離難韓頁領頤頭題願顧飲館馬驚體鵝麼點黨"
    "後麵雲廣東華豐區醫藥衛環網電飛車門寫畫語數術設計評試驗證類條單複雜藝廳園樓碼錢幣買賣價質準處決議協調節約潔淨溫濕煙燈燒爐鐵鋼銅鋁錯誤確認憶維創達運輸遞郵際陽陰階層歲歡樂慶賀親鄰鄉護養飯餅魚雞鴨豬龍鳳龜齒齊"
)
_T2S_SIMP = (
    "来个们尽优两别则动务劳却员问吗呜国图报场坛够妈孙学实宁宠宝将专对导尴师带几厂张从彻爱态惭应舍卷挂采换损摊败时晓书会业梁标样桥机历归气没沟满湾为无烦营爷尔狱独现琼产当疯发尽监了礼稳窥简纪纳纸结给统经综线编县总继续习闻联声职脑卧台与兴万蒋萧苏号里制见规觉记访询话该认说谁课调谈论谐咨讲谢识读变让赞岂负费贿资军较辉轮转办这连过迟选还银录镇长开间关陈陆虽离难韩页领颐头题愿顾饮馆马惊体鹅么点党"
    "后面云广东华丰区医药卫环网电飞车门写画语数术设计评试验证类条单复杂艺厅园楼码钱币买卖价质准处决议协调节约洁净温湿烟灯烧炉铁钢铜铝错误确认忆维创达运输递邮际阳阴阶层岁欢乐庆贺亲邻乡护养饭饼鱼鸡鸭猪龙凤龟齿齐"
)
_T2S_FALLBACK_TRANS = str.maketrans(_T2S_TRAD, _T2S_SIMP)
_T2S_CONVERTER = None


def to_simplified_chinese(text):
    """Deterministically normalize Traditional Chinese characters to Simplified Chinese."""
    global _T2S_CONVERTER
    if not isinstance(text, str) or not text:
        return ""
    if _T2S_CONVERTER is None:
        try:
            from opencc import OpenCC
            cc = OpenCC("t2s")
            _T2S_CONVERTER = cc.convert
        except Exception:
            try:
                import zhconv
                _T2S_CONVERTER = lambda s: zhconv.convert(s, "zh-hans")
            except Exception:
                _T2S_CONVERTER = lambda s: s.translate(_T2S_FALLBACK_TRANS)
    return _T2S_CONVERTER(text)


def normalize_ocr_en_text(text):
    """Normalize English OCR text for robust character-level 1-NED evaluation."""
    if not isinstance(text, str):
        return ""
    cleaned = text.replace("\\r\\n", " ").replace("\\n", " ").replace("\\r", " ").replace("\\t", " ")
    cleaned = re.sub(r"(?m)^\s*```[a-zA-Z0-9_-]*\s*$", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*[-*_]{3,}\s*$", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*#+\s*", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*>\s?", "", cleaned)
    cleaned = re.sub(r"[*`]", "", cleaned)
    cleaned = unicodedata.normalize("NFKC", cleaned).translate(_OCR_EN_PUNCT_TRANS)
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_ocr_cn_text(text):
    """Normalize Chinese OCR text (Markdown, punctuation, whitespace, Traditional->Simplified)."""
    if not isinstance(text, str):
        return ""
    cleaned = text.replace("\\r\\n", "").replace("\\n", "").replace("\\r", "").replace("\\t", "")
    cleaned = re.sub(r"(?m)^\s*```[a-zA-Z0-9_-]*\s*$", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*[-*_]{3,}\s*$", "", cleaned)
    cleaned = re.sub(r"-{3,}", "", cleaned)
    cleaned = re.sub(r"[#*>`]", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*[-•]\s+", "", cleaned)
    cleaned = cleaned.translate(_OCR_CN_PUNCT_TRANS)
    cleaned = to_simplified_chinese(cleaned)
    # Keep single space between ASCII alphanumeric tokens; strip whitespace adjacent to CJK/punctuation
    cleaned = re.sub(r"(?<=[A-Za-z0-9])[\s\u3000]+(?=[A-Za-z0-9])", " ", cleaned)
    cleaned = re.sub(r"(?<![A-Za-z0-9])[\s\u3000]+|[\s\u3000]+(?![A-Za-z0-9])", "", cleaned)
    return cleaned.strip()


def ocr_en_edit_score(predict, answers):
    """Normalized character-level 1-NED for English fine-grained / full-page OCR (multi-ref max)."""
    if not isinstance(predict, str) or not predict.strip():
        return 0.0
    pred_norm = normalize_ocr_en_text(predict)
    if not pred_norm:
        return 0.0
    references = answers if isinstance(answers, list) else [answers]
    scores = []
    for answer in references:
        if isinstance(answer, (str, int, float)) and str(answer).strip():
            gt_norm = normalize_ocr_en_text(str(answer))
            if gt_norm:
                scores.append(ocr_edit_score(pred_norm, gt_norm))
    return max(scores, default=0.0)


def ocr_cn_edit_score(predict, answers):
    """Normalized character-level 1-NED for Chinese full-page OCR (multi-ref max, t2s)."""
    if not isinstance(predict, str) or not predict.strip():
        return 0.0
    pred_norm = normalize_ocr_cn_text(predict)
    if not pred_norm:
        return 0.0
    references = answers if isinstance(answers, list) else [answers]
    scores = []
    for answer in references:
        if isinstance(answer, (str, int, float)) and str(answer).strip():
            gt_norm = normalize_ocr_cn_text(str(answer))
            if gt_norm:
                scores.append(ocr_edit_score(pred_norm, gt_norm))
    return max(scores, default=0.0)


_HANDWRITTEN_PUNCT_TRANS = str.maketrans({
    ":": "：",
    ",": "，",
    ";": "；",
    "(": "（",
    ")": "）",
    "?": "？",
    "!": "！",
    "＋": "+",
})


def normalize_handwritten_text(text):
    """Normalize handwritten essay text for robust character-level 1-NED scoring."""
    if not isinstance(text, str):
        return ""
    # 1. Remove literal escaped newline/tab sequences (e.g. "\\n" in GT)
    cleaned = text.replace("\\r\\n", "").replace("\\n", "").replace("\\r", "").replace("\\t", "")
    # 2. Remove Markdown horizontal rules, formatting symbols (#, *, >, `), and list markers
    cleaned = re.sub(r"(?m)^\s*[-*_]{3,}\s*$", "", cleaned)
    cleaned = re.sub(r"-{3,}", "", cleaned)
    cleaned = re.sub(r"[#*>`]", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*[-•]\s+", "", cleaned)
    # 3. Unify common half-width / full-width punctuation
    cleaned = cleaned.translate(_HANDWRITTEN_PUNCT_TRANS)
    # 4. Strip all ASCII and full-width whitespace / newlines
    cleaned = re.sub(r"[\s\u3000]+", "", cleaned)
    return cleaned


def handwritten_edit_score(predict, answers):
    """Score the hand-written transcription against its best valid reference."""
    if not isinstance(predict, str) or not predict.strip():
        return 0.0
    pred_norm = normalize_handwritten_text(predict)
    if not pred_norm:
        return 0.0
    references = answers if isinstance(answers, list) else [answers]
    scores = []
    for answer in references:
        if isinstance(answer, str) and answer.strip():
            gt_norm = normalize_handwritten_text(answer)
            if gt_norm:
                scores.append(ocr_edit_score(pred_norm, gt_norm))
    return max(scores, default=0.0)


_HANDWRITTEN_OPT_CHARS = set("ABCDEFGH")
_GT_OPT_RE = re.compile(r"^[A-Ha-h](?:[\s,，、.;；/|和与及&]*[A-Ha-h])*$")
_OPT_INLINE_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Ha-h](?:[\s,，、.;；/|和与及&]+[A-Ha-h])*|[A-Ha-h]{2,8})(?![A-Za-z0-9₁-₉])"
)
_OPT_BULLET_LINE_RE = re.compile(
    r"^\s*(?:[-*•·]\s+|\d+[.、)）]\s+)[*`\"'“”‘’（(【\[]*\s*([A-Ha-h])\s*[*`\"'“”‘’）)】\]]*(?:\s*[.、:：）)]\s*\S.*|\s*[（(][^)）]{1,40}[)）])?\s*$"
)
_OPT_PLAIN_LINE_RE = re.compile(
    r"^\s*[*`\"'“”‘’（(【\[]*\s*([A-Ha-h])\s*[*`\"'“”‘’）)】\]]*\s*$"
)
_CHOICE_Q_KEYWORDS = ("选择题", "选项")
_JUDGE_Q_KEYWORDS = ("判断题", "输出对或错")
_JUDGE_POS = {"对", "√", "✓", "正确", "是", "t", "true"}
_JUDGE_NEG = {"错", "×", "✗", "错误", "否", "f", "false"}


def _opt_chars(text):
    return {ch.upper() for ch in text if ch.upper() in _HANDWRITTEN_OPT_CHARS}


def _parse_gt_option_set(reference):
    if not isinstance(reference, str):
        return None
    cleaned = re.sub(r"[*`\"'“”‘’（）()【】\[\]]", "", reference).strip()
    if not cleaned or not _GT_OPT_RE.fullmatch(cleaned):
        return None
    opts = _opt_chars(cleaned)
    return opts if opts else None


def _parse_gt_judge(reference):
    if not isinstance(reference, str):
        return None
    cleaned = re.sub(r"[\s*`\"'“”‘’。.]", "", reference).casefold()
    if cleaned in _JUDGE_POS:
        return "对"
    if cleaned in _JUDGE_NEG:
        return "错"
    return None


def _strip_md_quotes(text):
    return re.sub(r"[*`\"'“”‘’【】\[\]]", "", text).strip()


def _extract_opts_from_span(span):
    """Extract an option letter set from a short conclusion span or following bullet list."""
    if not span:
        return None
    # Split off hypothetical/disclaimer clauses inside the same span
    span = re.split(r"(?:如果|若非|不过|但(?:是|不能|结合|需要)|另外|注[：:])", span, maxsplit=1)[0]
    lines = [line.strip() for line in span.splitlines() if line.strip()]
    if not lines:
        return None

    # 1. Check bulleted option listing (e.g. "* **B**\n* **D**" or "- B. xxx\n- C. xxx")
    bullet_opts = []
    for line in lines:
        m_line = _OPT_BULLET_LINE_RE.match(line)
        if m_line:
            bullet_opts.append(m_line.group(1).upper())
        elif bullet_opts:
            break
    if bullet_opts:
        return set(bullet_opts)

    # 2. Check the first sentence/clause of the span for an inline option sequence
    first_clause = re.split(r"[。！？!\n]", lines[0], maxsplit=1)[0]
    cleaned = _strip_md_quotes(first_clause)
    # Remove parenthetical option text explanations like "C（下降）" or "B（癞皮病）", then stray parens
    cleaned_no_paren = re.sub(r"[（(][^)）]{1,40}[)）]", "", cleaned)
    cleaned_no_paren = re.sub(r"[（()）]", "", cleaned_no_paren).strip()
    # Allow explicit pure option list (e.g. "B、C、D、E" / "BCDE" / "A D" / "B和D")
    if cleaned_no_paren and _GT_OPT_RE.fullmatch(cleaned_no_paren):
        return _opt_chars(cleaned_no_paren)

    matches = _OPT_INLINE_RE.findall(cleaned_no_paren)
    if matches:
        # Take the first contiguous option group right after the conclusion cue
        opts = _opt_chars(matches[0])
        return opts if opts else None
    return None


def extract_handwritten_choice_options(predict):
    """Robustly extract the final-conclusion option letter set from a model prediction."""
    if not isinstance(predict, str) or not predict.strip():
        return set()
    text = predict.strip()

    # 0. Direct bare option answer (including "C（建立领导机构）", "B、C、D、E", "ABCDE", "B和D", "* A\n* B")
    bare = _strip_md_quotes(text).rstrip("。.!！")
    bare_no_paren = re.sub(r"[（(][^)）]{1,40}[)）]", "", bare)
    bare_no_paren = re.sub(r"[（()）]", "", bare_no_paren).strip()
    if bare_no_paren and _GT_OPT_RE.fullmatch(bare_no_paren):
        return _opt_chars(bare_no_paren)
    # Pure bulleted or one-option-per-line list
    non_empty_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if non_empty_lines and all(_OPT_BULLET_LINE_RE.match(ln) or _OPT_PLAIN_LINE_RE.match(ln) for ln in non_empty_lines):
        opts = set()
        for ln in non_empty_lines:
            m = _OPT_BULLET_LINE_RE.match(ln) or _OPT_PLAIN_LINE_RE.match(ln)
            opts.add(m.group(1).upper())
        return opts

    # 1. Explicit <answer>...</answer> or \boxed{...} tags
    tag_matches = re.findall(r"<answer>(.*?)</answer>|\\boxed\{([^{}]+)\}", text, flags=re.IGNORECASE | re.DOTALL)
    for m_ans, m_box in reversed(tag_matches):
        opts = _extract_opts_from_span((m_ans or m_box).strip())
        if opts:
            return opts

    # 2. Tier 1A: Strong final-choice / effective-option conclusion cues (student's final choice)
    # Deliberately excludes textbook "本题的正确答案应为..." and hypothetical "如果...答案则为..."
    tier1a_patterns = [
        r"(?:最终保留的字母|有效选项|考生最终选择的(?:所有)?(?:选项|答案)?|考生选择的(?:所有)?选项|考生选的是|考生选择的(?:应)?(?:是|为))\s*[*`]*\s*(?:[是为：:]\s*|很可能是\s*|应该是\s*|大概是\s*|可能[是为]\s*)+([^\n]*(?:\n\s*[-*•·]\s+[^\n]+)*)",
        r"(?:最终(?:的)?(?:选择|选项))\s*[*`]*\s*(?:[是为：:]\s*|很可能是\s*|应该是\s*)+([^\n]*(?:\n\s*[-*•·]\s+[^\n]+)*)",
    ]
    for pat in tier1a_patterns:
        found = list(re.finditer(pat, text))
        for match in reversed(found):
            opts = _extract_opts_from_span(match.group(1))
            if opts:
                return opts

    # 3. Tier 1B: Student handwritten content / answer cues
    tier1b_patterns = [
        r"(?:(?:考生(?:答题)?的?|括号[内中处]的?)\s*手写的?(?:答题)?(?:内容|答案|字迹|字母)|括号[内中处]填写的手写(?:字母|内容|答案)|考生选择了)\s*[*`]*\s*(?:[是为：:]\s*|应[是为]\s*|似为\s*|看起来[是为]\s*)+([^\n]*(?:\n\s*[-*•·]\s+[^\n]+)*)",
    ]
    for pat in tier1b_patterns:
        found = list(re.finditer(pat, text))
        for match in reversed(found):
            opts = _extract_opts_from_span(match.group(1))
            if opts:
                return opts

    # 4. Tier 2: Standalone option line at the very start or end (e.g., "**D**\n\n..." or "...\n\n**C**")
    for edge_line in (non_empty_lines[-1], non_empty_lines[0]):
        edge_clean = _strip_md_quotes(edge_line).rstrip("。.!！")
        if edge_clean and _GT_OPT_RE.fullmatch(edge_clean):
            return _opt_chars(edge_clean)

    # 5. Tier 3: Generic answer cue outside hypothetical/textbook disclaimers
    filtered_lines = [
        ln for ln in non_empty_lines
        if not re.search(r"如果|本题的正确答案|标准答案|正确答案应为", ln)
    ]
    filtered_text = "\n".join(filtered_lines)
    generic_found = list(re.finditer(r"(?:答案|Answer|answer)\s*(?:[是为：:=]\s*)+([^\n]+)", filtered_text))
    for match in reversed(generic_found):
        opts = _extract_opts_from_span(match.group(1))
        if opts:
            return opts

    # 6. Conservative short-text fallback
    if len(text) <= 25:
        matches = _OPT_INLINE_RE.findall(_strip_md_quotes(text))
        if matches:
            return _opt_chars("".join(matches))
    return set()


def _extract_handwritten_judge(predict):
    if not isinstance(predict, str) or not predict.strip():
        return None
    text = predict.strip()
    if re.search(r"无法判断|无法给出|无法回答|未显示|没有.*判断题|不包含.*判断题", text):
        return None
    direct = _parse_gt_judge(text)
    if direct:
        return direct
    for pat in (
        r"(?:因此|所以|结论|考生(?:的)?(?:手写)?(?:答案|选择|判断)|应输出)[^。\n]{0,12}?(对|错|√|×|✓|✗|正确|错误)",
        r"\*\*(对|错|√|×|正确|错误)\*\*",
    ):
        matches = re.findall(pat, text)
        if matches:
            return _parse_gt_judge(matches[-1])
    return None


def handwritten_answer_evaluation(predict, answers, question=""):
    """Evaluate handwritten answer extraction by separating objective (choice/judge) and essay items.

    - Choice questions: extract the final-conclusion option set and require exact set equality
      against any accepted reference option set (`set(pred_opts) == set(gt_opts)`).
    - True/False judgment questions: extract final judgment (`对`/`错`) and match accepted references.
    - Subjective essay / free-form transcription: character-level `1 - NED` (`handwritten_edit_score`).
    """
    references = answers if isinstance(answers, list) else [answers]
    valid_refs = [str(ref).strip() for ref in references if isinstance(ref, (str, int, float)) and str(ref).strip()]
    if not valid_refs:
        return 0.0

    q_text = question if isinstance(question, str) else ""
    gt_option_sets = [_parse_gt_option_set(ref) for ref in valid_refs]
    gt_judges = [_parse_gt_judge(ref) for ref in valid_refs]

    # Route 1: Choice questions (all refs are option sets, or question asks for options and >=1 ref is option set)
    if all(gt_option_sets) or (any(k in q_text for k in _CHOICE_Q_KEYWORDS) and any(gt_option_sets)):
        if not isinstance(predict, str) or not predict.strip():
            return 0.0
        pred_opts = extract_handwritten_choice_options(predict)
        accepted_sets = [opt_set for opt_set in gt_option_sets if opt_set]
        return 1.0 if (pred_opts and any(pred_opts == gt_set for gt_set in accepted_sets)) else 0.0

    # Route 2: True/False judgment questions
    if all(gt_judges) or any(k in q_text for k in _JUDGE_Q_KEYWORDS):
        accepted_judges = {j for j in gt_judges if j}
        if not accepted_judges or not isinstance(predict, str) or not predict.strip():
            return 0.0
        pred_judge = _extract_handwritten_judge(predict)
        return 1.0 if (pred_judge and pred_judge in accepted_judges) else 0.0

    # Route 3: Subjective essay / short-answer handwritten transcription
    return handwritten_edit_score(predict, valid_refs)


def normalize_translation_text(text, is_cn=False):
    """Symmetric light normalization for translation fast-path exact matching.

    Strips code fences, outer bold/italic wrappers, and leading/trailing punctuation;
    unifies curly quotes and dashes; folds whitespace/case; and converts Traditional
    Chinese to Simplified Chinese for CN target translations.
    """
    if not isinstance(text, str):
        return ""
    s = text.strip()
    if not s:
        return ""
    s = re.sub(r"^```[a-zA-Z0-9_-]*\s*\n?(.*?)```$", r"\1", s, flags=re.DOTALL).strip()
    for _ in range(3):
        prev = s
        s = re.sub(r"^[.,!?;:。，！？；：]+|[.,!?;:。，！？；：]+$", "", s).strip()
        s = re.sub(r"^\*\*(.+?)\*\*$", r"\1", s, flags=re.DOTALL).strip()
        s = re.sub(r"^\*(.+?)\*$", r"\1", s, flags=re.DOTALL).strip()
        s = re.sub(r"^`(.+?)`$", r"\1", s, flags=re.DOTALL).strip()
        if s == prev:
            break
    s = s.translate(_OCR_EN_PUNCT_TRANS)
    s = s.replace("−", "-")
    if is_cn:
        s = to_simplified_chinese(s)
        s = re.sub(r"[\s\u3000]+", "", s)
        s = re.sub(
            r"^[.,!?;:。，！？；：“”‘’\"'`()（）【】\[\]]+|[.,!?;:。，！？；：“”‘’\"'`()（）【】\[\]]+$",
            "",
            s,
        )
        return s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^[\"'`*.,!?;:]+|[\"'`*.,!?;:]+$", "", s).strip()
    return s.lower()


def translation_offline_fallback_score(predict, valid_refs, is_cn=False):
    """Deterministic character-level 1-NED fallback when LLM Judge is offline/unavailable."""
    p_norm = normalize_translation_text(predict, is_cn=is_cn)
    if not p_norm:
        return 0.0
    best = 0.0
    for ref in valid_refs:
        r_norm = normalize_translation_text(ref, is_cn=is_cn)
        if r_norm:
            sc = ocr_edit_score(p_norm, r_norm)
            if sc > best:
                best = sc
    return best


def translation_evaluation(predict, answers, question="", judge_client=None, return_detail=False):
    """Evaluate text translation predictions with a 2-layer pipeline:

    1. Deterministic Fast Path (0 LLM):
       - Empty/non-string prediction -> 0.0
       - Symmetric normalized exact match against ANY reference in `answers` -> 1.0
    2. Rubric-based LLM-as-a-Judge (0-4 discrete scale normalized to [0.0, 1.0]):
       - Passes all multi-reference translations to `LLMJudgeClient` (with JSONL hash cache
         and deterministic offline fallback).
    """
    references = answers if isinstance(answers, list) else [answers]
    valid_refs = [str(ref).strip() for ref in references if isinstance(ref, (str, int, float)) and str(ref).strip()]
    if not valid_refs:
        detail = {"score": 0.0, "judge_source": "empty_reference", "reason": "empty_reference"}
        return detail if return_detail else 0.0

    if not isinstance(predict, str) or not predict.strip():
        detail = {"score": 0.0, "judge_source": "fast_path_empty", "reason": "empty_prediction"}
        return detail if return_detail else 0.0

    is_cn = contain_chinese_string(valid_refs[0])
    p_norm = normalize_translation_text(predict, is_cn=is_cn)
    gt_norms = {normalize_translation_text(r, is_cn=is_cn) for r in valid_refs}
    gt_norms.discard("")
    if p_norm and p_norm in gt_norms:
        detail = {"score": 1.0, "judge_source": "fast_path_exact", "reason": "normalized_exact_match"}
        return detail if return_detail else 1.0

    from llm_judge import (
        TRANSLATION_PROMPT_VERSION,
        format_translation_messages,
        get_default_judge,
    )

    client = judge_client if judge_client is not None else get_default_judge()
    target_lang = "Chinese" if is_cn else "English"
    messages = format_translation_messages(predict.strip(), valid_refs, target_lang=target_lang)
    fallback = translation_offline_fallback_score(predict, valid_refs, is_cn=is_cn)
    res = client.judge_single(
        task_type="text translation cn",
        prompt_version=TRANSLATION_PROMPT_VERSION,
        messages=messages,
        question=question if isinstance(question, str) else "",
        references=valid_refs,
        prediction=predict.strip(),
        max_score=4,
        fallback_score=fallback,
    )
    return res if return_detail else float(res["score"])


if __name__ == "__main__":

    # Examples for region text recognition and read all text tasks
    predict_text = "metrics['edit_dist'] = nltk.edit_distance(pred, gt) / max(len(pred), len(gt))"
    true_text = "metrics = nltk.edit_distance(pred, gt) / max(len(pred), len(gt))"

    scores = cal_per_metrics(predict_text, true_text)

    predict_text = "metrics['edit_dist'] len(gt))"
    true_text = "metrics = nltk.edit_distance(pred, gt) / max(len(pred), len(gt))"

    scores = cal_per_metrics(predict_text, true_text)
    print(scores)


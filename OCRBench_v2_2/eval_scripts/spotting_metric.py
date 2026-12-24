import re
import ast
import json
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
import spotting_eval.rrc_evaluation_funcs_1_1 as rrc_evaluation_funcs
from spotting_eval.script import default_evaluation_params,validate_data,evaluate_method


_QUOTE_TRANSLATION = str.maketrans({
    "\u2018": "'",  # ‘
    "\u2019": "'",  # ’
    "\u00b4": "'",  # ´
    "\u2032": "'",  # ′
    "`": "'",
    "\u201c": '"',  # “
    "\u201d": '"',  # ”
    "\u2033": '"',  # ″
})


def normalize_spotting_text(text):
    """Symmetrically normalize typographic/curly quotes and line breaks for RRC matching."""
    return str(text).translate(_QUOTE_TRANSLATION).replace("\r", " ").replace("\n", " ").strip()


def extract_bounding_boxes_robust(predict_str):
    """
    Extract coordinates and text content from the given prediction string,
    handling potential format issues (markdown fences, float coords,
    brackets/parentheses inside text content, unbalanced quotes, or dict items).

    Args:
    predict_str (str): Model prediction output as a string.

    Returns:
    list: Extracted data in the format [[x1, y1, x2, y2, text_content], ...].
          Returns None if no valid data is extracted.
    """
    if not isinstance(predict_str, str) or not predict_str.strip():
        return None

    results = []
    seen = set()

    def _add_item(x1_raw, y1_raw, x2_raw, y2_raw, text_raw):
        try:
            x1 = int(round(float(str(x1_raw).strip())))
            y1 = int(round(float(str(y1_raw).strip())))
            x2 = int(round(float(str(x2_raw).strip())))
            y2 = int(round(float(str(y2_raw).strip())))
        except (ValueError, TypeError):
            return
        if not (0 <= x1 <= 1000 and 0 <= y1 <= 1000 and 0 <= x2 <= 1000 and 0 <= y2 <= 1000):
            return
        text_content = str(text_raw).replace("\r", "").replace("\n", "").strip().strip('"').strip("'")
        key = (x1, y1, x2, y2, text_content)
        if key in seen:
            return
        seen.add(key)
        results.append([x1, y1, x2, y2, text_content])

    cleaned = re.sub(r"```(?:python|json|text|plaintext)?\s*", "", predict_str.strip(), flags=re.I)
    cleaned = cleaned.replace("```", "").strip()

    # 1. Try parsing structured list with ast.literal_eval / json.loads
    data = None
    candidates = [cleaned]
    l_idx = cleaned.find("[")
    r_idx = cleaned.rfind("]")
    if l_idx != -1 and r_idx > l_idx:
        slice_cand = cleaned[l_idx : r_idx + 1]
        if slice_cand != cleaned:
            candidates.append(slice_cand)

    for cand in candidates:
        for loader in (ast.literal_eval, json.loads):
            try:
                obj = loader(cand)
                if isinstance(obj, (list, tuple)):
                    data = obj
                    break
            except Exception:
                pass
        if data is not None:
            break

    if data is not None:
        for item in data:
            if isinstance(item, (list, tuple)) and len(item) >= 5:
                _add_item(item[0], item[1], item[2], item[3], item[4])
            elif isinstance(item, dict):
                bbox = item.get("bbox") or item.get("box") or item.get("coords")
                txt = item.get("text")
                if txt is None:
                    txt = item.get("content")
                if txt is None:
                    txt = item.get("transcription")
                if isinstance(bbox, (list, tuple)) and len(bbox) == 4 and txt is not None:
                    _add_item(bbox[0], bbox[1], bbox[2], bbox[3], txt)

    if results:
        return results

    # 2. Anchor-based fallback: locate every `(x1, y1, x2, y2,` or `[x1, y1, x2, y2,` header.
    # Slicing up to the next header preserves parentheses/brackets inside text (e.g. `PINT(S)`)
    # and never swallows subsequent tuples if a quote is unbalanced (e.g. `"Best`).
    header_pat = re.compile(
        r'([\(\[])\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,'
    )
    matches = list(header_pat.finditer(cleaned))
    if not matches:
        return None

    for idx, match in enumerate(matches):
        open_br = match.group(1)
        close_br = ")" if open_br == "(" else "]"
        seg_start = match.end()
        seg_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
        seg = cleaned[seg_start:seg_end]

        # Trim trailing outer list delimiters / comments / whitespace up to the item's closing bracket
        close_pos = seg.rfind(close_br)
        if close_pos == -1:
            continue
        text_raw = seg[:close_pos]
        _add_item(match.group(2), match.group(3), match.group(4), match.group(5), text_raw)

    if not results:
        return None

    return results


def _write_rrc_zip(path, name, lines):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(name, "\n".join(lines).encode("utf-8"))


def spotting_evaluation(prediction_list, img_metas):
    res_submit_list = []
    for item in prediction_list:
        x1, y1, x2, y2, rec = item
        if x1 >= x2 or y1 >= y2:
            continue

        rec = normalize_spotting_text(rec)
        res_submit_list.append(",".join([str(x1),str(y1),str(x2),str(y1),str(x2),str(y2),str(x1),str(y2),rec]))

    res_gt_list = []
    for bbox, rec in zip(img_metas["bbox"], img_metas["content"]):
        x_coords = bbox[0::2]
        y_coords = bbox[1::2]

        x1, y1 = min(x_coords), min(y_coords)
        x2, y2 = max(x_coords), max(y_coords)

        rec = normalize_spotting_text(rec)
        res_gt_list.append(",".join([str(x1),str(y1),str(x2),str(y1),str(x2),str(y2),str(x1),str(y2),rec]))

    if len(res_submit_list) == 0 or len(res_gt_list) == 0:
        return 0

    with TemporaryDirectory(prefix="ocrbench-spotting-") as directory:
        root = Path(directory)
        submit_zip = root / "submit.zip"
        gt_zip = root / "gt.zip"
        _write_rrc_zip(submit_zip, "res_img_0.txt", res_submit_list)
        _write_rrc_zip(gt_zip, "gt_img_0.txt", res_gt_list)
        result = rrc_evaluation_funcs.main_evaluation(
            {"g": str(gt_zip), "s": str(submit_zip), "p": {"IOU_CONSTRAINT": 0.5}},
            default_evaluation_params, validate_data, evaluate_method, show_result=False,
        )
    if not result["calculated"]:
        raise ValueError(f"RRC spotting evaluation failed: {result['Message']}")
    return result["method"]["hmean"]

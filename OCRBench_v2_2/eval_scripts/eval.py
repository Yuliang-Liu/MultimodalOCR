import os
import re
import ast
import json
import argparse
import numpy as np
from tqdm import tqdm
from vqa_metric import (
    vqa_evaluation,
    cn_vqa_evaluation,
    math_expression_evaluation,
    vqa_evaluation_case_sensitive,
    counting_evaluation,
    cn_math_expression_evaluation,
    reasoning_choice_evaluation,
    classification_evaluation,
    math_qa_evaluation,
    vqa_three_track_evaluation,
)
from IoUscore_metric import vqa_with_position_evaluation, calculate_iou, extract_coordinates, parse_vqa_with_position
from TEDS_metric import TEDS, convert_markdown_table_to_html, convert_str_to_dict, convert_str_to_multi_dict, generate_combinations, dict_to_html, compute_f1_score, kie_evaluation, doc_parsing_evaluation, wrap_html_table, extract_html_tables_str, chart_parsing_evaluation
from page_ocr_metric import (
    cal_per_metrics,
    handwritten_edit_score,
    handwritten_answer_evaluation,
    ocr_en_edit_score,
    ocr_cn_edit_score,
    translation_evaluation,
)
from spotting_metric import extract_bounding_boxes_robust, spotting_evaluation
from cdm_metric import formula_recognition_evaluation


def is_nan_value(value):
    if value is None:
        return True
    if isinstance(value, str) and value.lower() == 'nan':
        return True
    try:
        import pandas as pd
        if pd.isna(value):
            return True
    except:
        pass
    return False


def get_value_or_zero(value):
    return 0.0 if value is None else value


def score_prediction(data_item, teds):
    if data_item["type"] in ("document classification en", "ASCII art classification en"):
        data_item["score"] = classification_evaluation(data_item["predict"], data_item["answers"])

    elif data_item["type"] == "math QA en":
        data_item["score"] = math_qa_evaluation(
            data_item["predict"], data_item["answers"], data_item.get("eval")
        )

    elif data_item["type"] in (
        "APP agent en",
        "reasoning VQA en",
        "science QA en",
        "cognition VQA en",
        "diagram QA en",
    ):
        ev = data_item.get("eval")
        if ev == "case sensitive":
            data_item["score"] = vqa_evaluation_case_sensitive(data_item["predict"], data_item["answers"])
        else:
            data_item["score"] = vqa_three_track_evaluation(
                data_item["predict"],
                data_item["answers"],
                question=data_item.get("question", ""),
                task_type=data_item["type"],
                eval_method=ev,
                lang="en",
            )

    elif data_item["type"] in ("cognition VQA cn", "reasoning VQA cn"):
        ev = data_item.get("eval")
        if ev == "case sensitive":
            data_item["score"] = vqa_evaluation_case_sensitive(data_item["predict"], data_item["answers"])
        else:
            data_item["score"] = vqa_three_track_evaluation(
                data_item["predict"],
                data_item["answers"],
                question=data_item.get("question", ""),
                task_type=data_item["type"],
                eval_method=ev,
                lang="cn",
            )

    elif data_item["type"] == "text recognition en":
        if "eval" in data_item.keys():
            if data_item["eval"] == "case sensitive":
                data_item["score"] = vqa_evaluation_case_sensitive(data_item["predict"], data_item["answers"])
            else:
                raise ValueError("No such evaluation method")
        else:
            data_item["score"] = vqa_evaluation(data_item["predict"], data_item["answers"])
    
    elif data_item["type"] == "handwritten answer extraction cn":
        data_item["score"] = handwritten_answer_evaluation(
            data_item["predict"], data_item["answers"], data_item.get("question", "")
        )

    elif data_item["type"] == "formula recognition cn":
        if is_nan_value(data_item["predict"]):
            data_item["score"] = 0
        else:
            data_item["score"] = formula_recognition_evaluation(
                data_item["predict"], data_item["answers"], data_item.get("question", "")
            )

    elif data_item["type"] == "text counting en":
        data_item["score"] = counting_evaluation(data_item["predict"], data_item["answers"], data_item.get("eval", "regression"))
    
    elif data_item["type"] == "formula recognition en":
        data_item["score"] = formula_recognition_evaluation(
            data_item["predict"], data_item["answers"], data_item.get("question", "")
        )
    
    elif data_item["type"] in ("table parsing en", "table parsing cn"):
        if not isinstance(data_item["answers"], list) or len(data_item["answers"]) != 1:
            raise ValueError("Expected single reference answer per table parsing variant")
        if not isinstance(data_item["predict"], str) or not data_item["predict"].strip():
            data_item["score"] = 0
        elif not isinstance(data_item.get("question"), str):
            data_item["ignore"] = "True"
            data_item["score"] = 0
        else:
            q_lower = data_item["question"].lower()
            gt_raw = data_item["answers"][0]
            if "markdown" in q_lower:
                is_markdown = True
            elif "html" in q_lower:
                is_markdown = False
            else:
                is_markdown = "<table" not in gt_raw.lower() and "|" in gt_raw

            if is_markdown:
                pred_table_html = convert_markdown_table_to_html(data_item["predict"])
                gt_table_html = convert_markdown_table_to_html(gt_raw)
            else:
                pred_table_html = extract_html_tables_str(data_item["predict"])
                gt_table_html = extract_html_tables_str(gt_raw)

            if not pred_table_html or not gt_table_html:
                data_item["score"] = 0
            else:
                try:
                    data_item["score"] = teds.evaluate(pred_table_html, gt_table_html)
                except Exception:
                    data_item["score"] = 0

    elif data_item["type"] == "chart parsing en":
        answer = data_item["answers"][0]
        if data_item["predict"]:
            data_item["score"] = chart_parsing_evaluation(data_item["predict"], answer)
        else:
            data_item["score"] = 0

    elif data_item["type"] == "document parsing en":
        refs = data_item["answers"] if isinstance(data_item["answers"], list) else [data_item["answers"]]
        data_item["score"] = max(
            (doc_parsing_evaluation(data_item["predict"], ref, lang="en", teds=teds) for ref in refs),
            default=0.0,
        )
    
    elif data_item["type"] == "document parsing cn":
        refs = data_item["answers"] if isinstance(data_item["answers"], list) else [data_item["answers"]]
        data_item["score"] = max(
            (doc_parsing_evaluation(data_item["predict"], ref, lang="cn", teds=teds) for ref in refs),
            default=0.0,
        )

    elif data_item["type"] == "key information extraction en" or data_item["type"] == "key information mapping en":
        data_item["score"] = kie_evaluation(data_item["predict"], data_item["answers"], lang="en")
    
    elif data_item["type"] == "key information extraction cn":
        data_item["score"] = kie_evaluation(data_item["predict"], data_item["answers"], lang="cn")

    elif data_item["type"] == "VQA with position en":  
        if not isinstance(data_item["predict"], str):
            data_item["score"] = 0
        else:
            pred_dict = parse_vqa_with_position(data_item["predict"])
            data_item["score"] = vqa_with_position_evaluation(pred_dict, data_item)

    elif data_item["type"] == "text translation cn":
        refs = data_item["answers"] if isinstance(data_item["answers"], list) else [data_item["answers"]]
        if not refs or not any(isinstance(a, (str, int, float)) and str(a).strip() for a in refs):
            data_item["score"] = 0
            data_item["ignore"] = "True"
        elif not isinstance(data_item["predict"], str) or len(data_item["predict"].strip()) == 0:
            data_item["score"] = 0
        else:
            data_item["score"] = translation_evaluation(
                data_item["predict"], refs, data_item.get("question", "")
            )

    elif data_item["type"] == "fine-grained text recognition en":
        data_item["score"] = ocr_en_edit_score(data_item["predict"], data_item["answers"])

    elif data_item["type"] == "full-page OCR en":
        data_item["score"] = ocr_en_edit_score(data_item["predict"], data_item["answers"])

    elif data_item["type"] == "full-page OCR cn":
        data_item["score"] = ocr_cn_edit_score(data_item["predict"], data_item["answers"]) 
    
    elif data_item["type"] == "text grounding en":
        if not isinstance(data_item["predict"], str):
            data_item["score"] = 0
        else:
            predict_bbox = extract_coordinates(data_item["predict"])
            if not predict_bbox:
                data_item["score"] = 0
            else:
                data_item["score"] = calculate_iou(predict_bbox, data_item["answers"])

    elif data_item["type"] == "text spotting en":
        if not isinstance(data_item["predict"], str):
            data_item["score"] = 0
        else:
            predict_bbox = extract_bounding_boxes_robust(data_item["predict"])
            if not predict_bbox:
                data_item["score"] = 0
            else:
                data_item["score"] = spotting_evaluation(predict_bbox, data_item)

    else:
        raise ValueError("Unknown task type!")


_VQA_JUDGE_TASKS = {
    "APP agent en",
    "reasoning VQA en",
    "reasoning VQA cn",
    "cognition VQA en",
    "cognition VQA cn",
    "science QA en",
    "diagram QA en",
}


def _init_eval_worker():
    import warnings
    warnings.filterwarnings("ignore", message=r"(?s).*The hypothesis contains 0 counts.*", category=UserWarning)


def _trace_eval_rule(task, pred, base, variants):
    import vqa_metric as vm
    from llm_judge import (
        TRANSLATION_PROMPT_VERSION,
        VQA_PROMPT_VERSION,
        build_cache_key,
        get_default_judge,
    )
    from page_ocr_metric import (
        _CHOICE_Q_KEYWORDS,
        _JUDGE_Q_KEYWORDS,
        _parse_gt_judge,
        _parse_gt_option_set,
        contain_chinese_string,
        normalize_translation_text,
    )

    if not isinstance(pred, str) or not pred.strip():
        return task, "empty_prediction", ""

    ev = base.get("eval")
    q = base.get("question", "") or ""
    refs = [str(a).strip() for a in variants[0]["answers"] if isinstance(a, (str, int, float)) and str(a).strip()]

    if task in _VQA_JUDGE_TASKS:
        if ev == "case sensitive":
            return "vqa_case_sensitive", "case_sensitive_vqa", ""
        lang = "cn" if task.endswith(" cn") else "en"
        decided, _, src, valid_refs = vm.vqa_fast_path_check(
            pred, refs, eval_method=ev, lang=lang, question=q
        )
        if decided:
            return "vqa_three_track", src, ""
        judge = get_default_judge()
        ck = build_cache_key(judge.model, VQA_PROMPT_VERSION, task, q, valid_refs, pred.strip())
        cached = judge.get_cached(ck)
        if cached:
            return "vqa_three_track", f"track3_llm_judge_0_1 (verdict={cached.get('raw_score')})", cached.get("reason", "")
        return "vqa_three_track", "track3_llm_or_fallback", ""

    if task == "text translation cn":
        if not refs:
            return "translation_two_layer", "empty_reference", ""
        is_cn = contain_chinese_string(refs[0])
        p_norm = normalize_translation_text(pred, is_cn=is_cn)
        gt_norms = {normalize_translation_text(r, is_cn=is_cn) for r in refs}
        gt_norms.discard("")
        if p_norm and p_norm in gt_norms:
            return "translation_two_layer", "fast_path_exact", ""
        judge = get_default_judge()
        ck = build_cache_key(judge.model, TRANSLATION_PROMPT_VERSION, "text translation cn", q, refs, pred.strip())
        cached = judge.get_cached(ck)
        if cached:
            return (
                "translation_two_layer",
                f"llm_judge_0_4 (raw={cached.get('raw_score')}/4)",
                cached.get("reason", ""),
            )
        return "translation_two_layer", "llm_judge_or_fallback", ""

    if task == "math QA en":
        is_mc = (str(ev or "").strip().lower() == "multiple choice") or (
            len(refs) == 1 and bool(re.fullmatch(r"[A-Ta-t]", refs[0]))
        )
        return "math_qa_evaluation", ("math_mc_choice" if is_mc else "math_open_sympy_equiv"), ""

    if task == "text counting en":
        m = str(ev or "regression").strip().lower()
        return "counting_evaluation", ("counting_exact_int" if m == "exact match" else "counting_smooth_rel_acc"), ""

    if task in ("document classification en", "ASCII art classification en"):
        return "classification_evaluation", "classification_norm_exact", ""

    if task in ("formula recognition en", "formula recognition cn"):
        is_smiles = "smiles" in q.lower()
        return "formula_recognition_evaluation", ("formula_smiles_rdkit" if is_smiles else "formula_latex_cdm_tectonic"), ""

    if task in ("document parsing en", "document parsing cn"):
        return "doc_parsing_evaluation", "doc_parsing_md2md (text_1ned+table_teds+formula_cdm)", ""

    if task in ("table parsing en", "table parsing cn"):
        q_low = q.lower()
        gt_raw = refs[0] if refs else ""
        if "markdown" in q_low:
            is_md = True
        elif "html" in q_low:
            is_md = False
        else:
            is_md = "<table" not in gt_raw.lower() and "|" in gt_raw
        return "table_parsing_teds", ("table_teds_markdown" if is_md else "table_teds_html"), ""

    if task == "chart parsing en":
        return "chart_parsing_evaluation", "chart_0.2_meta_1ned_0.8_triplet_rms_f1", ""

    if task in ("key information extraction en", "key information extraction cn", "key information mapping en"):
        return "kie_evaluation", "kie_entity_micro_f1_null_aware", ""

    if task == "handwritten answer extraction cn":
        gt_opts = [_parse_gt_option_set(r) for r in refs]
        gt_judges = [_parse_gt_judge(r) for r in refs]
        if all(gt_opts) or (any(k in q for k in _CHOICE_Q_KEYWORDS) and any(gt_opts)):
            return "handwritten_answer_evaluation", "handwritten_choice_set", ""
        if all(gt_judges) or any(k in q for k in _JUDGE_Q_KEYWORDS):
            return "handwritten_answer_evaluation", "handwritten_judge_tf", ""
        return "handwritten_answer_evaluation", "handwritten_essay_1_ned", ""

    if task in ("full-page OCR en", "fine-grained text recognition en"):
        return "ocr_en_edit_score", "ocr_en_norm_1_ned", ""

    if task == "full-page OCR cn":
        return "ocr_cn_edit_score", "ocr_cn_t2s_norm_1_ned", ""

    if task == "text grounding en":
        return "calculate_iou", "grounding_bbox_miou", ""

    if task == "VQA with position en":
        return "vqa_with_position_evaluation", "vqa_pos_0.5_vqa_0.5_iou", ""

    if task == "text spotting en":
        return "spotting_evaluation", "spotting_rrc_hmean", ""

    if task == "text recognition en":
        return "vqa_evaluation", ("text_rec_case_sensitive" if ev == "case sensitive" else "text_rec_legacy_substring"), ""

    return task, "default", ""


def _score_single_row(row):
    from scoring_utils import prepare_reference, score_model

    task = row.get("category") or row.get("type")
    pred = row.get("predict", "")
    out = dict(row)
    try:
        _, _, base, variants = prepare_reference(row)
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        out.update(
            score=None,
            status="invalid_reference",
            eval_metric=task,
            eval_rule="invalid_reference",
            judge_reason="",
            message=str(exc),
        )
        return out

    res = score_model(pred, base, variants)
    eval_metric, eval_rule, judge_reason = _trace_eval_rule(task, pred, base, variants)
    out.update(
        eval_metric=eval_metric,
        eval_rule=eval_rule,
        judge_reason=judge_reason,
        **res,
    )
    return out


def _warmup_llm_judge(predict_file, concurrency=12, offline=False):
    import vqa_metric as vm
    from llm_judge import (
        TRANSLATION_PROMPT_VERSION,
        VQA_PROMPT_VERSION,
        build_cache_key,
        format_translation_messages,
        format_vqa_messages,
        get_default_judge,
    )
    from page_ocr_metric import (
        contain_chinese_string,
        normalize_translation_text,
        translation_offline_fallback_score,
    )
    from scoring_utils import prepare_reference

    batch_items = []
    seen_keys = set()
    for row in predict_file:
        task = row.get("category") or row.get("type")
        if task != "text translation cn" and task not in _VQA_JUDGE_TASKS:
            continue
        pred = row.get("predict", "")
        if not isinstance(pred, str) or not pred.strip():
            continue
        _, _, base, variants = prepare_reference(row)
        refs = [str(a).strip() for a in variants[0]["answers"] if str(a).strip()]
        if not refs:
            continue
        q = base.get("question", "")
        ev = base.get("eval")
        if task == "text translation cn":
            is_cn = contain_chinese_string(refs[0])
            p_norm = normalize_translation_text(pred, is_cn=is_cn)
            gt_norms = {normalize_translation_text(r, is_cn=is_cn) for r in refs}
            gt_norms.discard("")
            if p_norm and p_norm in gt_norms:
                continue
            item = {
                "task_type": "text translation cn",
                "prompt_version": TRANSLATION_PROMPT_VERSION,
                "messages": format_translation_messages(pred.strip(), refs, target_lang=("Chinese" if is_cn else "English")),
                "question": q,
                "references": refs,
                "prediction": pred.strip(),
                "max_score": 4,
                "fallback_score": translation_offline_fallback_score(pred, refs, is_cn=is_cn),
            }
        else:
            if ev == "case sensitive":
                continue
            lang = "cn" if task.endswith(" cn") else "en"
            decided, _, _, valid_refs = vm.vqa_fast_path_check(pred, refs, eval_method=ev, lang=lang, question=q)
            if decided:
                continue
            fallback = float(
                vm.cn_vqa_evaluation(pred, valid_refs) if lang == "cn" else vm.vqa_evaluation(pred, valid_refs)
            )
            item = {
                "task_type": task,
                "prompt_version": VQA_PROMPT_VERSION,
                "messages": format_vqa_messages(task, q, pred.strip(), valid_refs),
                "question": q,
                "references": valid_refs,
                "prediction": pred.strip(),
                "max_score": 1,
                "fallback_score": fallback,
            }

        dedup_key = (item["prompt_version"], item["task_type"], item["question"], tuple(item["references"]), item["prediction"])
        if dedup_key not in seen_keys:
            seen_keys.add(dedup_key)
            batch_items.append(item)

    if not batch_items:
        return
    judge = get_default_judge()
    pending = [
        it for it in batch_items
        if judge.get_cached(build_cache_key(judge.model, it["prompt_version"], it["task_type"], it["question"], it["references"], it["prediction"])) is None
    ]
    print(f"[Phase 1] Unique LLM Judge items: {len(batch_items)} (cached: {len(batch_items) - len(pending)}, pending: {len(pending)})")
    if pending and not offline:
        import urllib.request
        base_url = judge.base_url.rstrip("/")
        try:
            req = urllib.request.Request(
                f"{base_url}/models",
                headers={"Authorization": f"Bearer {judge.api_key}"},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                resp.read(256)
        except Exception as exc:
            raise SystemExit(
                f"ERROR: LLM Judge endpoint {base_url} unreachable ({exc}) with {len(pending)} uncached items. "
                f"Start the LLM service or pass --offline."
            )
        judge.judge_batch(pending, concurrency=concurrency)


def process_predictions(input_path, output_path, workers=None, llm_concurrency=12, offline=False):
    from concurrent.futures import ProcessPoolExecutor

    if offline:
        os.environ["LLM_JUDGE_OFFLINE"] = "1"

    with open(input_path, "r", encoding="utf-8-sig") as f:
        predict_file = json.load(f)

    _warmup_llm_judge(predict_file, concurrency=llm_concurrency, offline=offline)

    workers = workers if workers is not None else min(os.cpu_count() or 1, 8)
    workers = max(1, int(workers))

    if workers == 1:
        res_data_list = [_score_single_row(item) for item in tqdm(predict_file, desc=os.path.basename(input_path))]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_eval_worker) as pool:
            res_data_list = list(
                tqdm(
                    pool.map(_score_single_row, predict_file, chunksize=2),
                    total=len(predict_file),
                    desc=os.path.basename(input_path),
                )
            )

    task_type_list = [
        "APP agent en", "ASCII art classification en", "key information extraction en", "key information mapping en",
        "math QA en", "full-page OCR en", "reasoning VQA en", "fine-grained text recognition en", "science QA en",
        "table parsing en", "text counting en", "text grounding en", "text recognition en", "text spotting en",
        "document classification en", "cognition VQA en", "VQA with position en", "chart parsing en",
        "document parsing en", "formula recognition en", "diagram QA en",
        "cognition VQA cn", "key information extraction cn", "formula recognition cn", "full-page OCR cn",
        "reasoning VQA cn", "text translation cn", "table parsing cn", "handwritten answer extraction cn",
        "document parsing cn",
    ]

    for task_name in task_type_list:
        vals = [item["score"] for item in res_data_list if (item.get("category") or item.get("type")) == task_name and item.get("score") is not None]
        mean_score = sum(vals) / len(vals) if vals else 0.0
        print(f"Task {task_name}, total instructions: {len(vals)}, average score: {mean_score:.3f}")

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(res_data_list, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate OCRBench v2 model prediction JSON (Step 1: per-sample scoring).")
    parser.add_argument("--input_path", type=str, required=True, help="Path to the input prediction JSON file.")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save the per-sample scored JSON file.")
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8), help="Number of worker processes.")
    parser.add_argument("--llm_concurrency", type=int, default=12, help="Concurrent requests for uncached LLM Judge calls.")
    parser.add_argument("--offline", action="store_true", help="Disable live LLM Judge calls and use offline fallback.")

    args = parser.parse_args()
    process_predictions(
        args.input_path,
        args.output_path,
        workers=args.workers,
        llm_concurrency=args.llm_concurrency,
        offline=args.offline,
    )
    print("End of Code!")

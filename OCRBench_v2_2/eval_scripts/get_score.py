import argparse
import json
import math
import os
from collections import defaultdict


TASK_METADATA = {
    # English - text_recognition
    "text recognition en": ("English", "text_recognition"),
    "fine-grained text recognition en": ("English", "text_recognition"),
    "full-page OCR en": ("English", "text_recognition"),
    # English - text_detection
    "text grounding en": ("English", "text_detection"),
    "VQA with position en": ("English", "text_detection"),
    # English - text_spotting
    "text spotting en": ("English", "text_spotting"),
    # English - relationship_extraction
    "key information extraction en": ("English", "relationship_extraction"),
    "key information mapping en": ("English", "relationship_extraction"),
    # English - element_parsing
    "document parsing en": ("English", "element_parsing"),
    "chart parsing en": ("English", "element_parsing"),
    "table parsing en": ("English", "element_parsing"),
    "formula recognition en": ("English", "element_parsing"),
    # English - mathematical_calculation
    "math QA en": ("English", "mathematical_calculation"),
    "text counting en": ("English", "mathematical_calculation"),
    # English - visual_text_understanding
    "document classification en": ("English", "visual_text_understanding"),
    "cognition VQA en": ("English", "visual_text_understanding"),
    "diagram QA en": ("English", "visual_text_understanding"),
    # English - knowledge_reasoning
    "reasoning VQA en": ("English", "knowledge_reasoning"),
    "science QA en": ("English", "knowledge_reasoning"),
    "APP agent en": ("English", "knowledge_reasoning"),
    "ASCII art classification en": ("English", "knowledge_reasoning"),
    # Chinese - text_recognition
    "full-page OCR cn": ("Chinese", "text_recognition"),
    # Chinese - relationship_extraction
    "key information extraction cn": ("Chinese", "relationship_extraction"),
    "handwritten answer extraction cn": ("Chinese", "relationship_extraction"),
    # Chinese - element_parsing
    "document parsing cn": ("Chinese", "element_parsing"),
    "table parsing cn": ("Chinese", "element_parsing"),
    "formula recognition cn": ("Chinese", "element_parsing"),
    # Chinese - visual_text_understanding
    "cognition VQA cn": ("Chinese", "visual_text_understanding"),
    # Chinese - knowledge_reasoning
    "reasoning VQA cn": ("Chinese", "knowledge_reasoning"),
    "text translation cn": ("Chinese", "knowledge_reasoning"),
}

EN_CAPABILITIES = [
    "text_recognition",
    "text_detection",
    "text_spotting",
    "relationship_extraction",
    "element_parsing",
    "mathematical_calculation",
    "visual_text_understanding",
    "knowledge_reasoning",
]

CN_CAPABILITIES = [
    "text_recognition",
    "relationship_extraction",
    "element_parsing",
    "visual_text_understanding",
    "knowledge_reasoning",
]


def _is_valid_score(val):
    if val is None or isinstance(val, bool):
        return False
    try:
        f = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f)


def compute_capability_scores(data_list, weighting="task"):
    """Compute capability and overall scores.

    Args:
        data_list: List of per-sample scored dicts.
        weighting:
            - "task" (default, official Public split): average per task first,
              then unweighted mean across tasks within each capability, then
              unweighted mean across capabilities.
            - "sample" (official Private split): unweighted mean across all
              samples within each capability, then unweighted mean across capabilities.
    """
    task_scores = defaultdict(list)

    for item in data_list:
        if str(item.get("ignore", "")).lower() == "true":
            continue
        raw_score = item.get("score")
        if not _is_valid_score(raw_score):
            continue
        task = item.get("category") or item.get("type")
        if task not in TASK_METADATA:
            raise ValueError(f"Unknown task type: {task!r}")
        task_scores[task].append(float(raw_score))

    def _aggregate(lang, cap_order):
        cap_sample_vals = {cap: [] for cap in cap_order}
        cap_task_means = {cap: [] for cap in cap_order}

        for task, (t_lang, t_cap) in TASK_METADATA.items():
            if t_lang != lang or t_cap not in cap_sample_vals:
                continue
            vals = task_scores.get(task, [])
            if vals:
                cap_sample_vals[t_cap].extend(vals)
                cap_task_means[t_cap].append(sum(vals) / len(vals))

        averages = {}
        for cap in cap_order:
            if weighting == "task":
                t_means = cap_task_means[cap]
                if t_means:
                    averages[cap] = sum(t_means) / len(t_means)
            elif weighting == "sample":
                vals = cap_sample_vals[cap]
                if vals:
                    averages[cap] = sum(vals) / len(vals)
            else:
                raise ValueError(f"Unsupported weighting mode: {weighting!r}")

        return cap_sample_vals, averages

    en_scores, en_averages = _aggregate("English", EN_CAPABILITIES)
    cn_scores, cn_averages = _aggregate("Chinese", CN_CAPABILITIES)
    return en_scores, en_averages, cn_scores, cn_averages


def main():
    parser = argparse.ArgumentParser(
        description="Calculate official OCRBench v2 capability and overall scores."
    )
    parser.add_argument(
        "--json_file",
        type=str,
        required=True,
        help="Path to the per-sample scored JSON file.",
    )
    parser.add_argument(
        "--weighting",
        type=str,
        choices=("task", "sample"),
        default="task",
        help="Within-capability weighting: 'task' (default, Public split) or 'sample' (Private split).",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default=None,
        help="Optional path to save structured score summary JSON.",
    )
    args = parser.parse_args()

    inference_file = args.json_file
    if not os.path.exists(inference_file):
        print(f"Error: File '{inference_file}' does not exist.")
        return

    with open(inference_file, "r", encoding="utf-8-sig") as f:
        data_list = json.load(f)

    en_scores, en_averages, cn_scores, cn_averages = compute_capability_scores(
        data_list, weighting=args.weighting
    )

    print(f"Weighting: {args.weighting}-equal")
    print("\nEnglish Scores:")
    for key, score in en_averages.items():
        print(f"  {key:28s}: {score * 100:.2f} (Count: {len(en_scores[key])})")

    print("\nChinese Scores:")
    for key, score in cn_averages.items():
        print(f"  {key:28s}: {score * 100:.2f} (Count: {len(cn_scores[key])})")

    print("\nOverall Scores:")
    overall_out = {}
    for language, scores, averages in (
        ("English", en_scores, en_averages),
        ("Chinese", cn_scores, cn_averages),
    ):
        missing = [name for name in scores if name not in averages]
        if missing:
            print(f"  {language} results incomplete (missing capabilities: {', '.join(missing)})")
            overall_out[language] = None
        else:
            overall = sum(averages.values()) / len(averages)
            print(f"  {language} Overall Score: {overall * 100:.2f}")
            overall_out[language] = round(overall, 6)

    if args.output_json:
        summary = {
            "source_file": inference_file,
            "weighting": args.weighting,
            "total_samples": len(data_list),
            "English": {
                "capabilities": {
                    k: {"score": round(en_averages[k], 6), "score_pct": round(en_averages[k] * 100, 2), "count": len(en_scores[k])}
                    for k in en_averages
                },
                "overall": overall_out["English"],
                "overall_pct": round(overall_out["English"] * 100, 2) if overall_out["English"] is not None else None,
            },
            "Chinese": {
                "capabilities": {
                    k: {"score": round(cn_averages[k], 6), "score_pct": round(cn_averages[k] * 100, 2), "count": len(cn_scores[k])}
                    for k in cn_averages
                },
                "overall": overall_out["Chinese"],
                "overall_pct": round(overall_out["Chinese"] * 100, 2) if overall_out["Chinese"] is not None else None,
            },
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    print("End of Code!")


if __name__ == "__main__":
    main()

"""Reference preparation and single-sample scoring helpers for OCRBench v2 release v1."""
import ast
import json
import math
from copy import deepcopy

from TEDS_metric import TEDS, convert_str_to_multi_dict
from eval import score_prediction


TEDS_SCORER = TEDS(n_jobs=1)
KIE_TASKS = {"key information extraction en", "key information extraction cn", "key information mapping en"}
STRUCTURED_ALTERNATIVES = KIE_TASKS | {
    "chart parsing en", "document parsing cn", "document parsing en", "formula recognition cn",
    "table parsing en", "table parsing cn",
}
COUNT_WORDS = dict(zip("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(), range(21)))
COUNT_WORDS.update(once=1, twice=2, thrice=3)
TEXT_ANSWERS = {
    "APP agent en", "ASCII art classification en", "cognition VQA en", "cognition VQA cn",
    "reasoning VQA en", "reasoning VQA cn", "science QA en", "math QA en", "diagram QA en",
    "document classification en", "text recognition en", "VQA with position en",
}


def parse_literal(value):
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value


def rectangular_bbox(value):
    coords = parse_literal(value)
    if not isinstance(coords, (list, tuple)) or len(coords) < 4 or len(coords) % 2:
        raise ValueError("Invalid reference bounding box")
    coords = [int(coord) for coord in coords]
    if len(coords) == 4:
        return coords
    x, y = coords[0::2], coords[1::2]
    return [min(x), min(y), max(x), max(y)]


def prepare_reference(row):
    category = row.get("category") or row.get("type")
    reference = row["answer"]
    bbox = parse_literal(row.get("bbox"))
    content = parse_literal(row.get("content"))
    box_groups = None
    if category == "VQA with position en" and isinstance(reference, dict):
        box_groups = reference.get("bboxes")
        bbox = parse_literal(reference.get("bbox", bbox))
        reference = reference["answers"]
    if category == "text spotting en" and isinstance(reference, dict):
        units = reference["text_units"]
        bbox = [unit["bbox"] for unit in units]
        content = [unit["text_content"] for unit in units]
        reference = reference["answers"]
    if category == "VQA with position en":
        bbox = rectangular_bbox(bbox)
    if category == "text spotting en" and (
        not isinstance(bbox, (list, tuple)) or not isinstance(content, (list, tuple))
        or len(bbox) != len(content) or not bbox
    ):
        raise ValueError("Missing or mismatched spotting boxes and text")

    answers = reference if isinstance(reference, list) else [reference]
    if not answers or any(answer is None for answer in answers):
        raise ValueError("Missing reference answer")

    base = {"type": category, "question": row["question"], "bbox": bbox, "content": content}
    method = row.get("eval")
    if method and method != "without eval":
        base["eval"] = method

    if category == "text counting en" and method == "regression":
        answers = [str(COUNT_WORDS.get(str(answer).strip().casefold(), answer)) for answer in answers]
    if category in KIE_TASKS or category == "chart parsing en":
        answers = [parse_literal(answer) for answer in answers]
        if any(not isinstance(answer, dict) or not answer for answer in answers):
            raise ValueError("Unparseable structured reference")
    if category in KIE_TASKS:
        answers = [
            {
                key: [str(item) for item in (value if isinstance(value, list) else [value])]
                for key, value in answer.items()
            }
            for answer in answers
        ]
        if category == "key information extraction cn":
            answers = [repr(answer) for answer in answers]
    if category in TEXT_ANSWERS:
        if any(not isinstance(answer, (str, int, float)) for answer in answers):
            raise ValueError("Expected text or numeric references")
        answers = [str(answer) for answer in answers if str(answer).strip()]
        if not answers:
            raise ValueError("Empty text reference")
    if box_groups is not None:
        if len(box_groups) != len(answers) or not any(box_groups):
            raise ValueError("Mismatched positional answer and box alternatives")
        variants = [
            {"answers": [answer], "bbox": rectangular_bbox(box)}
            for answer, boxes in zip(answers, box_groups)
            for box in boxes
        ]
        base["bbox"] = [variant["bbox"] for variant in variants]
    elif category in STRUCTURED_ALTERNATIVES:
        variants = [{"answers": [answer]} for answer in answers]
    else:
        variants = [{"answers": answers}]
    return "final", reference, base, variants


def score_model(predict, base, variants):
    if not isinstance(predict, str) or not predict.strip():
        return {"score": 0.0, "status": "empty_prediction"}
    if base["type"] == "chart parsing en":
        parsed = convert_str_to_multi_dict(predict)
        if not isinstance(parsed, dict) or not parsed:
            return {"score": 0.0, "status": "invalid_prediction"}
    scores = []
    errors = []
    for variant in variants:
        item = {**base, **deepcopy(variant), "predict": predict}
        try:
            score_prediction(item, TEDS_SCORER)
            if item.get("ignore") == "True":
                return {"score": None, "status": "legacy_ignored"}
            if not math.isfinite(item["score"]):
                raise ValueError("Scorer returned a non-finite value")
            scores.append(float(item["score"]))
        except (ValueError, TypeError, AssertionError, IndexError, KeyError, ZeroDivisionError) as exc:
            errors.append(f"{type(exc).__name__}: {exc}"[:320])
    if errors:
        return {"score": None, "status": "scorer_error", "message": "; ".join(dict.fromkeys(errors))}
    return {"score": max(scores), "status": "scored"}

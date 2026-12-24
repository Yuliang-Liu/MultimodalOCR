import os
import re
import ast
import json
from vqa_metric import vqa_evaluation


def calculate_iou(box1, box2):

    try:
        box1 = [int(round(float(coordinate))) for coordinate in box1]
        box2 = [int(round(float(coordinate))) for coordinate in box2]
    except Exception:
        return 0.0

    if len(box1) != 4 or len(box2) != 4:
        return 0.0
    if box1[2] <= box1[0] or box1[3] <= box1[1] or box2[2] <= box2[0] or box2[3] <= box2[1]:
        return 0.0

    x1_inter = max(box1[0], box2[0])
    y1_inter = max(box1[1], box2[1])
    x2_inter = min(box1[2], box2[2])
    y2_inter = min(box1[3], box2[3])

    inter_area = max(0, x2_inter - x1_inter) * max(0, y2_inter - y1_inter)

    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union_area = box1_area + box2_area - inter_area

    iou = inter_area / union_area if union_area > 0 else 0.0

    return iou


def _parse_bbox_value(val):
    """Parse a bbox field that may already be a 4-element list/tuple or a coordinate string."""
    if isinstance(val, (list, tuple)):
        if len(val) == 4:
            try:
                coords = [int(round(float(c))) for c in val]
                if all(0 <= n <= 1000 for n in coords):
                    return coords
            except Exception:
                return None
        return None
    if isinstance(val, str):
        coords = extract_coordinates(val)
        if coords is not None:
            return coords
        # Also allow bare "x1, y1, x2, y2" without brackets
        m = re.search(
            r'^\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*$',
            val.strip(),
        )
        if m:
            coords = [int(round(float(x))) for x in m.groups()]
            if all(0 <= n <= 1000 for n in coords):
                return coords
    return None


def parse_vqa_with_position(predict_str):
    """Robustly extract {"answer": ..., "bbox": [x1, y1, x2, y2]} from model output.

    Handles markdown code fences, prose before/after JSON, inline `#` comments,
    multiple JSON drafts (prefers the final valid block), and both list and string
    representations of `bbox`.
    """
    if isinstance(predict_str, dict):
        return predict_str
    if not isinstance(predict_str, str) or not predict_str.strip():
        return {}

    s = predict_str.strip()
    s = re.sub(r"```(?:json|python|text)?\s*", "", s, flags=re.I)
    s = s.replace("```", "")

    parsed = None
    blocks = re.findall(r"\{[^{}]*\}", s, re.S)
    for blk in reversed(blocks):
        cleaned_lines = [
            re.sub(r'(?<=["\'\d\]\),])\s*#.*$', "", line)
            for line in blk.splitlines()
        ]
        blk_clean = "\n".join(cleaned_lines)
        for loader in (json.loads, ast.literal_eval):
            try:
                obj = loader(blk_clean)
                if isinstance(obj, dict) and any(
                    str(k).strip().lower() in ("answer", "bbox") for k in obj.keys()
                ):
                    parsed = obj
                    break
            except Exception:
                pass
        if parsed is not None:
            break

    result = {}
    if parsed is not None:
        lower_map = {str(k).strip().lower(): v for k, v in parsed.items()}
        if "answer" in lower_map and lower_map["answer"] is not None:
            result["answer"] = str(lower_map["answer"])
        if "bbox" in lower_map and lower_map["bbox"] is not None:
            coords = _parse_bbox_value(lower_map["bbox"])
            if coords is not None:
                result["bbox"] = coords

    if "answer" not in result:
        matches = list(re.finditer(r'["\']answer["\']\s*:\s*["\'](.*?)["\'](?:\s*[,}\n#])', s, re.S | re.I))
        if matches:
            result["answer"] = matches[-1].group(1)

    if "bbox" not in result:
        matches = list(re.finditer(
            r'["\']bbox["\']\s*:\s*["\']?\s*[\(\[]\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*[\)\]]',
            s,
            re.I,
        ))
        if matches:
            coords = [int(round(float(x))) for x in matches[-1].groups()]
            if all(0 <= n <= 1000 for n in coords):
                result["bbox"] = coords

    return result


def vqa_with_position_evaluation(predict, img_metas):

    if not isinstance(predict, dict):
        predict = parse_vqa_with_position(predict)

    lower_map = {str(k).strip().lower(): v for k, v in predict.items()}
    score_content, score_bbox = 0.0, 0.0
    if "answer" in lower_map and lower_map["answer"] is not None:
        score_content = vqa_evaluation(str(lower_map["answer"]), img_metas["answers"])
    if "bbox" in lower_map and lower_map["bbox"] is not None:
        gt_bbox = img_metas["bbox"]
        predict_bbox_list = _parse_bbox_value(lower_map["bbox"])
        if predict_bbox_list is not None:
            score_bbox = calculate_iou(predict_bbox_list, gt_bbox)
    return 0.5 * score_content + 0.5 * score_bbox


def extract_coordinates(text):
    # Regex pattern to match coordinates in either (x1, y1, x2, y2) or [x1, y1, x2, y2] format
    # Supports both integer and floating-point coordinates in [0, 1000].

    if not isinstance(text, str):
        return None

    pattern = r'[\(\[]\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*[\)\]]'

    matches = list(re.finditer(pattern, text))
    coords_list = []
    coords_set = set()
    for match in matches:

        x1, y1, x2, y2 = (int(round(float(g))) for g in match.groups())

        if all(0 <= n <= 1000 for n in [x1, y1, x2, y2]):
            coords = (x1, y1, x2, y2)

            if coords in coords_set:
                coords_list = [c for c in coords_list if c != coords]

            coords_list.append(coords)
            coords_set.add(coords)
    if coords_list:
        last_coords = coords_list[-1]
        return list(last_coords)
    else:
        return None


if __name__ == "__main__":

    print("Example for Text Grounding task.")
    box1 = [50, 50, 150, 150] 
    box2 = [60, 60, 140, 140] 
    iou_score = calculate_iou(box1, box2)
    print(f"IoU score: {iou_score}")

    print("Example for VQA with position task.")
    pred = {"content": "The content is Hello Buddies", "bbox": box1}
    gt = {"content": "Hello Buddies", "bbox": box2}

    vqa_score = vqa_evaluation(pred["content"], gt["content"])
    iou_score = calculate_iou(pred["bbox"], gt["bbox"])

    print(f"VQA score: {vqa_score}")
    print(f"IoU score: {iou_score}")

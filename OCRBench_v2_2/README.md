# OCRBench v2: An Improved Benchmark for Evaluating Large Multimodal Models on Visual Text Localization and Reasoning

[Project Page](https://github.com/Yuliang-Liu/MultimodalOCR) | [Paper](https://arxiv.org/abs/2501.00321) | [OCRBench v2 Leaderboard](https://99franklin.github.io/ocrbench_v2/) | [Data](https://huggingface.co/datasets/ling99/OCRBench_v2_2) | [Multi-Judge Comparison](./judge_leaderboards/README.md)

> 🚨 **Official Benchmark Upgrade: OCRBench v2 → OCRBench v2.2**  
> We have upgraded OCRBench v2 to **OCRBench v2.2**. By comparing predictions from 6 frontier SOTA models against ground truth via an LLM, we filtered out relatively simple samples and further removed potentially ambiguous cases during human GT re-verification (retaining **3,027 challenging samples**: **2,605 Public** and **422 Private**). In addition, we refined the evaluation metrics across tasks to more faithfully reflect model capabilities.

> 📢 **LLM Judge Update (`Qwen3.5-9B` as Default)**  
> To lower deployment cost and make local reproduction easier for the community, the official default LLM Judge is now **`Qwen3.5-9B`** (previously `Qwen3.8-27B`). Across all 14 evaluated models and all 4 splits, `Qwen3.5-9B` achieves **Pearson r ≥ 0.9996** (up to **0.9999**) with both `Qwen3.8-27B` and `Gemini-3.8-Flash`. See full cross-judge leaderboards and Pearson correlation analysis in [`judge_leaderboards/`](./judge_leaderboards/README.md).

Evaluation scripts, leaderboards, and reference examples for **OCRBench v2.2**.  
Implements the two-step evaluation pipeline (`eval.py` per-sample scoring → `get_score.py` capability & overall aggregation) (**8 English capabilities** and **5 Chinese capabilities**).

---

## Leaderboards (Default Judge: `Qwen3.5-9B`)

All scores are reported on a **0–100** scale (1 decimal place, aligned with the [OCRBench v2.2 Leaderboard](https://99franklin.github.io/ocrbench_v2/)). All 14 evaluated models are ranked together by **Average** (**bold blue** = best, <u>underline</u> = second best).
- **Public Split** (2,605 samples: 1,816 EN + 789 CN): **Task-equal weighted** within each capability (average per task first, then unweighted average across tasks within a capability, then unweighted average across capabilities).
- **Private Split** (422 samples: 297 EN + 125 CN): **Sample-equal weighted** within each capability (average over all samples within a capability, then unweighted average across capabilities).

### 1. Public Split — English

<p align="center">
  <img src="./assets/leaderboard_public_en.png" alt="OCRBench v2.2 Public English Leaderboard (Qwen3.5-9B)" width="100%">
</p>

### 2. Public Split — Chinese

<p align="center">
  <img src="./assets/leaderboard_public_cn.png" alt="OCRBench v2.2 Public Chinese Leaderboard (Qwen3.5-9B)" width="100%">
</p>

### 3. Private Split — English

<p align="center">
  <a href="https://99franklin.github.io/ocrbench_v2/">
    <img src="./assets/leaderboard_private_en.png" alt="OCRBench v2.2 Private English Leaderboard (Qwen3.5-9B)" width="100%">
  </a>
</p>

### 4. Private Split — Chinese

<p align="center">
  <a href="https://99franklin.github.io/ocrbench_v2/">
    <img src="./assets/leaderboard_private_cn.png" alt="OCRBench v2.2 Private Chinese Leaderboard (Qwen3.5-9B)" width="100%">
  </a>
</p>

> *Note*: All results above are evaluated with **`Qwen3.5-9B`** as the LLM Judge and `tectonic` for CDM. For alternative judge results (**`Qwen3.8-27B`** and **`Gemini-3.8-Flash`**) and their Pearson correlation (**r ≥ 0.9996** across all splits), please see [`judge_leaderboards/README.md`](./judge_leaderboards/README.md). Live LLM-as-a-Judge scores (`temperature=0`) may exhibit minor ±0.1–0.8 point fluctuations across runs due to vLLM floating-point nondeterminism.

---

## Directory Structure

```text
OCRBench_v2_2/
├── README.md                         # This guide (default judge: Qwen3.5-9B)
├── requirements.txt                  # Python dependencies
├── .gitignore                        # Ignores local runtime artifacts
├── assets/                           # Main leaderboard screenshots (Qwen3.5-9B)
├── judge_leaderboards/               # Alternative judges (Qwen3.8-27B, Gemini-3.8-Flash) & Pearson correlation
│   ├── README.md                     # 3-judge comparison, Pearson r tables & screenshots
│   ├── pearson_correlation.png       # Cross-judge Pearson correlation plot
│   ├── qwen3.8_27b/                  # Qwen3.8-27B leaderboard screenshots
│   └── gemini_3.8_flash/             # Gemini-3.8-Flash leaderboard screenshots
├── eval_scripts/
│   ├── eval.py                       # Step 1: Per-sample scoring entry point
│   ├── get_score.py                  # Step 2: Capability & overall score aggregation
│   ├── scoring_utils.py              # Reference preparation & single-sample scoring helper
│   ├── vqa_metric.py                 # VQA / Math / Classification / Counting metrics
│   ├── TEDS_metric.py                # Table / Document / Chart parsing & KIE metrics
│   ├── page_ocr_metric.py            # Full-page OCR, handwritten extraction & translation metrics
│   ├── cdm_metric.py                 # Visual-rendered CDM F1 for LaTeX formula recognition
│   ├── IoUscore_metric.py            # Text grounding & VQA with position IoU metrics
│   ├── spotting_metric.py            # Text spotting RRC evaluation wrapper
│   ├── llm_judge.py                  # OpenAI-compatible LLM-as-a-Judge client & local cache
│   └── spotting_eval/                # RRC spotting evaluation core
├── example_pred/                     # Example Public-split model predictions (2 representative models)
└── example_eval/                     # Corresponding per-sample scored outputs
```

---

## 1. Installation (Linux Recommended)

Python 3.10+ (3.11 recommended) with `tectonic` installed via `conda-forge`:

```bash
conda create -y -n ocrbench_v2_eval --override-channels -c conda-forge python=3.11 tectonic
conda activate ocrbench_v2_eval
pip install -r requirements.txt
```

- **Formula CDM (TeX & CJK Font)**: `cdm_metric.py` uses `tectonic` (or `xelatex`/`pdflatex` in `PATH`) and `pymupdf` to render LaTeX formulas; if unavailable, it falls back to normalized 1-NED. For Chinese formulas on Linux, ensure a CJK font is installed (e.g., `sudo apt-get install -y fonts-noto-cjk`; override via `CDM_CJK_FONT`). Note that `tectonic` downloads its TeX bundle on first run (~1–3 min).

---

## 2. LLM-as-a-Judge Setup

Open-ended VQA (`vqa_three_track_evaluation`) and `text translation cn` call an OpenAI-compatible endpoint (`eval_scripts/llm_judge.py`; official reference judge: **`Qwen3.5-9B`** via vLLM at `http://127.0.0.1:8002/v1`, `temperature=0`). Configure via environment variables if needed:

```bash
export LLM_JUDGE_BASE_URL="http://127.0.0.1:8002/v1"
export LLM_JUDGE_MODEL="Qwen3.5-9B"
export LLM_JUDGE_API_KEY="EMPTY"
```

LLM judge results are cached automatically in `cache/llm_judge_cache.jsonl`. Pass `--offline` to `eval.py` to run without a live LLM service and evaluate only the rule-based (programmatically scored) tasks.

> *Note*: If you prefer to reproduce the earlier **`Qwen3.8-27B`** or **`Gemini-3.8-Flash`** judge results, simply point `LLM_JUDGE_BASE_URL` and `LLM_JUDGE_MODEL` to the corresponding endpoint/model. See [`judge_leaderboards/README.md`](./judge_leaderboards/README.md) for full comparison results.

---

## 3. Prediction File Format

Each prediction JSON file (see `example_pred/*.json`) is a list of objects matching `OCRBench_v2_public.json`, with an added `"predict"` string field:

```json
[
  {
    "index": "0",
    "image_path": "EN_part/app/71217.jpg",
    "question": "What application is used to log in? ...",
    "answer": ["Facebook", "Facebook application"],
    "category": "APP agent en",
    "eval": "without eval",
    "bbox": "without bbox",
    "content": "without content",
    "split": "public",
    "predict": "Facebook"
  }
]
```

---

## 4. Usage

Run from the `OCRBench_v2_2/` directory:

```bash
# Step 1: Per-sample scoring
python -B eval_scripts/eval.py \
  --input_path example_pred/Qwen4-35B-A3B.json \
  --output_path example_eval/Qwen4-35B-A3B.json \
  --workers 8 \
  --llm_concurrency 8

# Step 2: Aggregate capability and Overall scores
python -B eval_scripts/get_score.py \
  --json_file example_eval/Qwen4-35B-A3B.json \
  --output_json example_eval/Qwen4-35B-A3B_summary.json
```

> To inspect scores directly from the provided `example_eval/` outputs without re-running Step 1, run Step 2 directly on any file in `example_eval/`. `get_score.py` defaults to task-equal weighting (`--weighting task`), matching the Public Split leaderboards above.

---

## Acknowledgement

- We sincerely thank the authors of **PolyOCR** ([*PolyOCR-Venus: Unified OCR Foundation Models for Text-Centric Visual Intelligence*](https://arxiv.org/abs/2609.37712)) for introducing **OCRBench v2.1**. The annotation refinements and evaluation metric improvements in **OCRBench v2.2** are built further upon the foundation of OCRBench v2.1.
- We also thank **[LynxTEDS](https://github.com/torvexlabs/lynxteds)** (`torvexlabs/lynxteds`) for providing the fast Cython tree-edit-distance kernel integrated into `eval_scripts/TEDS_metric.py`, which accelerates TEDS-based table evaluation.

## Copyright Statement

The data are collected from public datasets and community user contributions. This dataset is for research purposes only and not for commercial use. If you have any copyright concerns, please contact [ling_fu@hust.edu.cn](mailto:ling_fu@hust.edu.cn).

## Citation

```bibtex
@misc{fu2024ocrbenchv2improvedbenchmark,
    title={OCRBench v2: An Improved Benchmark for Evaluating Large Multimodal Models on Visual Text Localization and Reasoning}, 
    author={Ling Fu and Biao Yang and Zhebin Kuang and Jiajun Song and Yuzhe Li and Linghao Zhu and Qidi Luo and Xinyu Wang and Hao Lu and Mingxin Huang and Zhang Li and Guozhi Tang and Bin Shan and Chunhui Lin and Qi Liu and Binghong Wu and Hao Feng and Hao Liu and Can Huang and Jingqun Tang and Wei Chen and Lianwen Jin and Yuliang Liu and Xiang Bai},
    booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems Datasets and Benchmarks Track},
    year={2025}
}
```

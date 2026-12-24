# OCRBench v2: An Improved Benchmark for Evaluating Large Multimodal Models on Visual Text Localization and Reasoning

[Project Page](https://github.com/Yuliang-Liu/MultimodalOCR) | [Paper](https://arxiv.org/abs/2501.00321) | [OCRBench v2 Leaderboard](https://99franklin.github.io/ocrbench_v2/) | [Data](https://huggingface.co/datasets/ling99/OCRBench_v2_2)

> 🚨 **Official Benchmark Upgrade: OCRBench v2 → OCRBench v2.2**  
> We have upgraded OCRBench v2 to **OCRBench v2.2**. By comparing predictions from 6 frontier SOTA models against ground truth via an LLM, we filtered out relatively simple samples and further removed potentially ambiguous cases during human GT re-verification (retaining **3,027 challenging samples**: **2,605 Public** and **422 Private**). In addition, we refined the evaluation metrics across tasks to more faithfully reflect model capabilities.

Official evaluation scripts, leaderboards, and reference examples for **OCRBench v2.2** (updated GT & evaluation metrics).  
Implements the two-step evaluation pipeline (`eval.py` per-sample scoring → `get_score.py` capability & overall aggregation) across **30 OCR tasks** (**8 English capabilities** and **5 Chinese capabilities**).

---

## Leaderboards

All scores are reported on a **0–100** scale (1 decimal place, aligned with the [OCRBench v2.2 Leaderboard](https://99franklin.github.io/ocrbench_v2/)). All 14 evaluated models are ranked together by **Average** (**bold** = best, <u>underline</u> = second best).
- **Public Split** (2,605 samples: 1,816 EN + 789 CN): **Task-equal weighted** within each capability (average per task first, then unweighted average across tasks within a capability, then unweighted average across capabilities).
- **Private Split** (422 samples: 297 EN + 125 CN): **Sample-equal weighted** within each capability (average over all samples within a capability, then unweighted average across capabilities).
<p align="center">
  <em>Evaluated with <code>Qwen3.8-27B</code> LLM-as-a-Judge &amp; <code>tectonic</code> CDM (scale: 0–100). For full Private Split rankings, see the <a href="https://99franklin.github.io/ocrbench_v2/">Leaderboard</a>.</em>
</p>

<table align="center">
  <thead>
    <tr>
      <th rowspan="2" align="center">Rank</th>
      <th rowspan="2" align="left">Model</th>
      <th colspan="9" align="center">English (8 Capabilities, 1,816 samples)</th>
      <th colspan="6" align="center">Chinese (5 Capabilities, 789 samples)</th>
    </tr>
    <tr>
      <th align="center">Avg</th>
      <th align="center">Rec</th>
      <th align="center">Ref</th>
      <th align="center">Spot</th>
      <th align="center">Ext</th>
      <th align="center">Par</th>
      <th align="center">Cal</th>
      <th align="center">Und</th>
      <th align="center">Reas</th>
      <th align="center">Avg</th>
      <th align="center">Rec</th>
      <th align="center">Ext</th>
      <th align="center">Par</th>
      <th align="center">Und</th>
      <th align="center">Reas</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">1</td>
      <td><b>MiniCPM-V-4.7-35B-A3B</b> 🥇</td>
      <td align="center"><b>65.3</b></td>
      <td align="center"><u>75.8</u></td>
      <td align="center"><u>54.9</u></td>
      <td align="center"><u>46.7</u></td>
      <td align="center"><u>78.0</u></td>
      <td align="center"><b>90.5</b></td>
      <td align="center"><b>44.6</b></td>
      <td align="center"><u>73.4</u></td>
      <td align="center"><b>58.8</b></td>
      <td align="center">72.8</td>
      <td align="center">76.4</td>
      <td align="center">56.6</td>
      <td align="center"><u>88.7</u></td>
      <td align="center">79.2</td>
      <td align="center"><u>63.0</u></td>
    </tr>
    <tr>
      <td align="center">2</td>
      <td>Qwen4-35B-A3B 🥈</td>
      <td align="center"><u>64.0</u></td>
      <td align="center"><b>79.2</b></td>
      <td align="center"><b>57.1</b></td>
      <td align="center"><b>54.0</b></td>
      <td align="center"><b>81.4</b></td>
      <td align="center">85.6</td>
      <td align="center">36.9</td>
      <td align="center">66.4</td>
      <td align="center">50.9</td>
      <td align="center"><b>83.7</b></td>
      <td align="center"><b>83.3</b></td>
      <td align="center"><b>77.5</b></td>
      <td align="center">84.6</td>
      <td align="center"><b>95.8</b></td>
      <td align="center"><b>77.6</b></td>
    </tr>
    <tr>
      <td align="center">3</td>
      <td>Muse-Glimmer-1.5-30B 🥉</td>
      <td align="center">60.1</td>
      <td align="center">72.1</td>
      <td align="center">53.3</td>
      <td align="center">18.0</td>
      <td align="center">74.3</td>
      <td align="center"><u>86.9</u></td>
      <td align="center"><u>44.5</u></td>
      <td align="center"><b>78.9</b></td>
      <td align="center"><u>52.8</u></td>
      <td align="center"><u>75.9</u></td>
      <td align="center"><u>81.9</u></td>
      <td align="center">64.2</td>
      <td align="center"><b>90.4</b></td>
      <td align="center"><b>95.8</b></td>
      <td align="center">47.4</td>
    </tr>
    <tr>
      <td align="center">4</td>
      <td>SenseNova-Loop-9B</td>
      <td align="center">51.9</td>
      <td align="center">70.8</td>
      <td align="center">37.4</td>
      <td align="center">2.6</td>
      <td align="center">70.6</td>
      <td align="center">77.6</td>
      <td align="center">38.8</td>
      <td align="center">68.8</td>
      <td align="center">49.1</td>
      <td align="center">70.4</td>
      <td align="center">75.9</td>
      <td align="center"><u>69.0</u></td>
      <td align="center">80.4</td>
      <td align="center"><u>87.5</u></td>
      <td align="center">39.1</td>
    </tr>
    <tr>
      <td align="center">5</td>
      <td>Molmo3-8B</td>
      <td align="center">41.9</td>
      <td align="center">41.9</td>
      <td align="center">32.8</td>
      <td align="center">0.8</td>
      <td align="center">59.0</td>
      <td align="center">54.3</td>
      <td align="center">33.7</td>
      <td align="center">63.3</td>
      <td align="center">49.5</td>
      <td align="center">20.1</td>
      <td align="center">7.2</td>
      <td align="center">21.6</td>
      <td align="center">29.8</td>
      <td align="center">29.2</td>
      <td align="center">12.6</td>
    </tr>
    <tr>
      <td align="center">6</td>
      <td>Apertus-v1.5-8B</td>
      <td align="center">39.4</td>
      <td align="center">52.6</td>
      <td align="center">32.1</td>
      <td align="center">2.4</td>
      <td align="center">42.0</td>
      <td align="center">67.2</td>
      <td align="center">35.4</td>
      <td align="center">52.3</td>
      <td align="center">31.5</td>
      <td align="center">38.3</td>
      <td align="center">46.9</td>
      <td align="center">25.8</td>
      <td align="center">58.4</td>
      <td align="center">45.8</td>
      <td align="center">14.4</td>
    </tr>
  </tbody>
</table>

> *Note*: Evaluation contains `Qwen3.8-27B` as the LLM Judge and `tectonic` for CDM. Live LLM-as-a-Judge scores (`temperature=0`) may exhibit point fluctuations across runs due to vLLM floating-point nondeterminism.

---

## Directory Structure

```text
OCRBench_v2_2/
├── README.md                         # This guide
├── requirements.txt                  # Python dependencies
├── .gitignore                        # Ignores local runtime artifacts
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

Open-ended VQA (`vqa_three_track_evaluation`) and `text translation cn` call an OpenAI-compatible endpoint (`eval_scripts/llm_judge.py`; official reference judge: `Qwen3.8-27B` via vLLM at `http://127.0.0.1:8002/v1`, `temperature=0`). Configure via environment variables if needed:

```bash
export LLM_JUDGE_BASE_URL="http://127.0.0.1:8002/v1"
export LLM_JUDGE_MODEL="Qwen3.8-27B"
export LLM_JUDGE_API_KEY="EMPTY"
```

Results are cached automatically in `cache/llm_judge_cache.jsonl`. Pass `--offline` to `eval.py` to use deterministic rule-based fallback without a live LLM service.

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

We sincerely thank the authors of **PolyOCR** ([*PolyOCR-Venus: Unified OCR Foundation Models for Text-Centric Visual Intelligence*](https://arxiv.org/abs/2609.37712)) for introducing **OCRBench v2.1**. The annotation refinements and evaluation metric improvements in **OCRBench v2.2** are built further upon the foundation of OCRBench v2.1.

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

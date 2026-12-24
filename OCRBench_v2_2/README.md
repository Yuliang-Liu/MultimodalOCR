# OCRBench v2: An Improved Benchmark for Evaluating Large Multimodal Models on Visual Text Localization and Reasoning

[Project Page](https://github.com/Yuliang-Liu/MultimodalOCR) | [Paper](https://arxiv.org/abs/2501.00321) | [OCRBench v2 Leaderboard](https://huggingface.co/spaces/ling99/OCRBench-v2-leaderboard) | [Data](https://huggingface.co/datasets/ling99/OCRBench_v2_2)

> 🚨 **Official Benchmark Upgrade: OCRBench v2 → OCRBench v2.2**  
> We have upgraded OCRBench v2 to **OCRBench v2.2**. By comparing predictions from 6 frontier SOTA models against ground truth via an LLM, we filtered out relatively simple samples and further removed potentially ambiguous cases during human GT re-verification (retaining **3,027 challenging samples**: **2,605 Public** and **422 Private**). In addition, we refined the evaluation metrics across tasks to more faithfully reflect model capabilities.

Official evaluation scripts, leaderboards, and reference examples for **OCRBench v2.2** (updated GT & evaluation metrics).  
Implements the two-step evaluation pipeline (`eval.py` per-sample scoring → `get_score.py` capability & overall aggregation) across **30 OCR tasks** (**8 English capabilities** and **5 Chinese capabilities**).

---

## Leaderboards

All scores are reported on a **0–100** scale (1 decimal place, aligned with the [OCRBench v2.2 Leaderboard](https://99franklin.github.io/ocrbench_v2/)). All 14 evaluated models are ranked together by **Average** (**bold** = best, <u>underline</u> = second best).
- **Public Split** (2,605 samples: 1,816 EN + 789 CN): **Task-equal weighted** within each capability (average per task first, then unweighted average across tasks within a capability, then unweighted average across capabilities).
- **Private Split** (422 samples: 297 EN + 125 CN): **Sample-equal weighted** within each capability (average over all samples within a capability, then unweighted average across capabilities).

### 1. Public Split — English (8 Capabilities, 1,816 Samples, Task-Equal Weighted)

| Rank | Method | Open-source | Modality | LLM Size | Active | **Average ↓** | Recognition | Referring | Spotting | Extraction | Parsing | Calculation | Understanding | Reasoning |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 1 | **[Gemini-4-Carbon](https://deepmind.google/models/gemini/)** | No | Omni-modal | — | — | **87.3** | **92.9** | **71.8** | <u>74.6</u> | <u>91.9</u> | **95.8** | **93.0** | <u>87.0</u> | **91.7** |
| 🥈 2 | **[GPT-6.3-Astra](https://openai.com/)** | No | Omni-modal | — | — | **<u>85.4</u>** | 91.1 | <u>71.8</u> | 70.5 | 89.9 | 93.0 | <u>92.2</u> | 85.3 | <u>89.6</u> |
| 🥉 3 | **[Qwen4-Max](https://qwenlm.github.io/)** | No | VLM | 2.4T | 71B | **84.4** | <u>91.2</u> | 65.2 | **76.8** | **94.2** | 93.2 | 88.4 | 85.8 | 80.4 |
| 4 | [Kimi-K3.1-Pro](https://www.kimi.com/) | Yes | VLM | 2.8T | 104B | **82.0** | 89.0 | 64.9 | 68.4 | 87.2 | <u>95.1</u> | 89.2 | 78.8 | 83.5 |
| 5 | [Claude-Opus-5.5](https://www.anthropic.com/claude) | No | VLM | — | — | **81.9** | 90.8 | 59.2 | 62.1 | 89.7 | 91.2 | 86.6 | **87.9** | 87.5 |
| 6 | [GLM-5.4](https://z.ai/blog) | Yes | VLM | 754B | 42B | **74.6** | 87.8 | 50.5 | 46.5 | 85.9 | 89.3 | 86.0 | 73.2 | 77.2 |
| 7 | [MiniMax-M4](https://www.minimax.io/news) | Yes | VLM | 2.74T | 66B | **71.1** | 75.2 | 59.8 | 68.3 | 83.1 | 79.1 | 65.2 | 69.9 | 68.5 |
| 8 | [MiniCPM-V-4.7-35B-A3B](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B) | Yes | VLM | 35B | 3B | **66.7** | 80.4 | 53.5 | 46.8 | 85.5 | 90.1 | 41.0 | 70.0 | 66.2 |
| 9 | [Grok-4.7](https://x.ai/) | No | VLM | — | — | **65.6** | 79.3 | 34.1 | 18.9 | 83.2 | 88.8 | 81.5 | 68.6 | 70.6 |
| 10 | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Yes | VLM | 35B | 3.8B | **65.0** | 84.9 | 58.8 | 54.0 | 83.2 | 85.8 | 34.5 | 59.6 | 58.9 |
| 11 | [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | Yes | VLM | 30B | 30B | **62.1** | 80.0 | 47.5 | 18.0 | 84.3 | 90.2 | 42.4 | 75.2 | 59.0 |
| 12 | [SenseNova-Loop-9B](https://huggingface.co/sensenova/SenseNova-Loop-9B) | Yes | VLM | 9B | 9B | **53.2** | 74.2 | 28.0 | 2.6 | 80.3 | 78.8 | 37.8 | 65.0 | 59.0 |
| 13 | [Molmo3-8B](https://huggingface.co/allenai/Molmo3-8B) | Yes | VLM | 8B | 8B | **44.1** | 57.0 | 25.1 | 0.8 | 69.7 | 53.9 | 30.0 | 59.8 | 56.7 |
| 14 | [Apertus-v1.5-8B](https://arxiv.org/abs/2610.15542) | Yes | Omni-modal | 8B | 8B | **41.8** | 64.9 | 22.6 | 2.4 | 53.2 | 64.3 | 32.0 | 51.8 | 43.0 |

### 2. Public Split — Chinese (5 Capabilities, 789 Samples, Task-Equal Weighted)

| Rank | Method | Open-source | Modality | LLM Size | Active | **Average ↓** | Recognition | Extraction | Parsing | Understanding | Reasoning |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 1 | **[GPT-6.3-Astra](https://openai.com/)** | No | Omni-modal | — | — | **91.4** | <u>84.2</u> | <u>84.3</u> | **95.3** | **100.0** | <u>93.3</u> |
| 🥈 2 | **[Gemini-4-Carbon](https://deepmind.google/models/gemini/)** | No | Omni-modal | — | — | **<u>91.4</u>** | 83.9 | **89.4** | 93.3 | <u>95.8</u> | **94.4** |
| 🥉 3 | **[Qwen4-Max](https://qwenlm.github.io/)** | No | VLM | 2.4T | 71B | **87.6** | **86.1** | 78.7 | <u>94.7</u> | 91.7 | 86.9 |
| 4 | [Kimi-K3.1-Pro](https://www.kimi.com/) | Yes | VLM | 2.8T | 104B | **86.2** | 82.6 | 72.7 | 92.5 | <u>95.8</u> | 87.3 |
| 5 | [Claude-Opus-5.5](https://www.anthropic.com/claude) | No | VLM | — | — | **85.1** | 81.7 | 77.0 | 88.5 | 91.7 | 86.8 |
| 6 | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Yes | VLM | 35B | 3.8B | **81.5** | 83.2 | 76.4 | 84.9 | <u>95.8</u> | 67.2 |
| 7 | [Grok-4.7](https://x.ai/) | No | VLM | — | — | **81.0** | 82.0 | 70.7 | 92.9 | <u>95.8</u> | 63.8 |
| 8 | [GLM-5.4](https://z.ai/blog) | Yes | VLM | 754B | 42B | **78.4** | 77.9 | 53.2 | 89.2 | 91.7 | 80.0 |
| 9 | [MiniMax-M4](https://www.minimax.io/news) | Yes | VLM | 2.74T | 66B | **76.7** | 62.5 | 61.1 | 81.2 | <u>95.8</u> | 83.1 |
| 10 | [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | Yes | VLM | 30B | 30B | **73.2** | 81.9 | 57.5 | 89.2 | <u>95.8</u> | 41.8 |
| 11 | [MiniCPM-V-4.7-35B-A3B](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B) | Yes | VLM | 35B | 3B | **72.1** | 76.4 | 53.1 | 86.4 | 83.3 | 61.1 |
| 12 | [SenseNova-Loop-9B](https://huggingface.co/sensenova/SenseNova-Loop-9B) | Yes | VLM | 9B | 9B | **70.3** | 75.9 | 67.7 | 76.4 | 87.5 | 43.9 |
| 13 | [Apertus-v1.5-8B](https://arxiv.org/abs/2610.15542) | Yes | Omni-modal | 8B | 8B | **36.6** | 46.9 | 19.9 | 56.5 | 45.8 | 14.0 |
| 14 | [Molmo3-8B](https://huggingface.co/allenai/Molmo3-8B) | Yes | VLM | 8B | 8B | **20.0** | 7.2 | 16.4 | 29.4 | 29.2 | 17.9 |

### 3. Private Split — English (8 Capabilities, 297 Samples, Sample-Equal Weighted)

| Rank | Method | Open-source | Modality | LLM Size | Active | **Average ↓** | Recognition | Referring | Spotting | Extraction | Parsing | Calculation | Understanding | Reasoning |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 1 | **[GPT-6.3-Astra](https://openai.com/)** | No | Omni-modal | — | — | **88.9** | 92.0 | <u>73.1</u> | <u>80.3</u> | 88.5 | <u>89.6</u> | **95.7** | **94.7** | **96.9** |
| 🥈 2 | **[Gemini-4-Carbon](https://deepmind.google/models/gemini/)** | No | Omni-modal | — | — | **<u>82.9</u>** | **95.9** | 67.7 | 72.3 | **94.4** | **90.3** | <u>95.6</u> | 57.9 | <u>89.2</u> |
| 🥉 3 | **[Qwen4-Max](https://qwenlm.github.io/)** | No | VLM | 2.4T | 71B | **81.5** | 92.8 | 66.1 | **81.9** | 88.5 | 88.1 | 93.6 | 68.4 | 72.3 |
| 4 | [Kimi-K3.1-Pro](https://www.kimi.com/) | Yes | VLM | 2.8T | 104B | **80.9** | <u>94.6</u> | **73.8** | 79.7 | 74.6 | 86.9 | 92.7 | 68.4 | 76.9 |
| 5 | [Claude-Opus-5.5](https://www.anthropic.com/claude) | No | VLM | — | — | **79.0** | 85.4 | 55.3 | 71.2 | 92.7 | 88.6 | 84.9 | <u>73.7</u> | 80.0 |
| 6 | [GLM-5.4](https://z.ai/blog) | Yes | VLM | 754B | 42B | **72.9** | 92.2 | 64.5 | 66.1 | 76.2 | 86.2 | 84.6 | 57.9 | 55.4 |
| 7 | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Yes | VLM | 35B | 3.8B | **71.0** | 88.0 | 57.6 | 69.5 | <u>93.3</u> | 84.9 | 76.9 | 57.9 | 40.0 |
| 8 | [MiniMax-M4](https://www.minimax.io/news) | Yes | VLM | 2.74T | 66B | **68.4** | 76.0 | 67.4 | 60.6 | 79.8 | 76.1 | 68.7 | 63.2 | 55.4 |
| 9 | [Grok-4.7](https://x.ai/) | No | VLM | — | — | **64.9** | 79.0 | 42.9 | 23.8 | 91.7 | 86.1 | 84.7 | 63.2 | 47.7 |
| 10 | [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | Yes | VLM | 30B | 30B | **62.1** | 72.0 | 46.0 | 0.0 | 85.4 | 86.8 | 71.6 | 68.4 | 66.2 |
| 11 | [MiniCPM-V-4.7-35B-A3B](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B) | Yes | VLM | 35B | 3B | **60.1** | 80.8 | 40.8 | 6.4 | 71.5 | 80.3 | 73.1 | <u>73.7</u> | 53.9 |
| 12 | [SenseNova-Loop-9B](https://huggingface.co/sensenova/SenseNova-Loop-9B) | Yes | VLM | 9B | 9B | **54.2** | 70.8 | 37.1 | 1.3 | 76.7 | 80.3 | 71.3 | 57.9 | 38.5 |
| 13 | [Molmo3-8B](https://huggingface.co/allenai/Molmo3-8B) | Yes | VLM | 8B | 8B | **47.7** | 40.4 | 30.5 | 0.0 | 73.5 | 57.8 | 68.4 | 52.6 | 58.5 |
| 14 | [Apertus-v1.5-8B](https://arxiv.org/abs/2610.15542) | Yes | Omni-modal | 8B | 8B | **41.5** | 51.6 | 20.4 | 0.0 | 42.5 | 59.9 | 69.8 | 52.6 | 35.4 |

### 4. Private Split — Chinese (4 Capabilities, 125 Samples, Sample-Equal Weighted)

| Rank | Method | Open-source | Modality | LLM Size | Active | **Average ↓** | Recognition | Extraction | Parsing | Reasoning |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 1 | **[Gemini-4-Carbon](https://deepmind.google/models/gemini/)** | No | Omni-modal | — | — | **94.3** | **99.2** | 90.5 | 95.1 | **92.5** |
| 🥈 2 | **[GPT-6.3-Astra](https://openai.com/)** | No | Omni-modal | — | — | **<u>94.1</u>** | 94.8 | **95.2** | **96.9** | <u>89.5</u> |
| 🥉 3 | **[Kimi-K3.1-Pro](https://www.kimi.com/)** | Yes | VLM | 2.8T | 104B | **92.0** | 95.4 | 93.5 | 95.2 | 84.0 |
| 4 | [Qwen4-Max](https://qwenlm.github.io/) | No | VLM | 2.4T | 71B | **90.6** | <u>96.2</u> | <u>94.7</u> | <u>95.3</u> | 76.0 |
| 5 | [Claude-Opus-5.5](https://www.anthropic.com/claude) | No | VLM | — | — | **86.8** | 90.6 | 88.8 | 83.0 | 85.0 |
| 6 | [Grok-4.7](https://x.ai/) | No | VLM | — | — | **86.1** | 92.1 | 89.2 | 94.2 | 69.0 |
| 7 | [MiniMax-M4](https://www.minimax.io/news) | Yes | VLM | 2.74T | 66B | **76.6** | 77.9 | 74.0 | 84.9 | 69.5 |
| 8 | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Yes | VLM | 35B | 3.8B | **76.3** | 94.3 | 88.2 | 74.6 | 48.0 |
| 9 | [GLM-5.4](https://z.ai/blog) | Yes | VLM | 754B | 42B | **75.1** | 78.2 | 60.1 | 90.0 | 72.0 |
| 10 | [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | Yes | VLM | 30B | 30B | **73.7** | 81.5 | 81.6 | 93.3 | 38.5 |
| 11 | [SenseNova-Loop-9B](https://huggingface.co/sensenova/SenseNova-Loop-9B) | Yes | VLM | 9B | 9B | **67.9** | 71.3 | 80.3 | 86.6 | 33.5 |
| 12 | [MiniCPM-V-4.7-35B-A3B](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B) | Yes | VLM | 35B | 3B | **65.8** | 79.1 | 52.8 | 90.3 | 41.0 |
| 13 | [Apertus-v1.5-8B](https://arxiv.org/abs/2610.15542) | Yes | Omni-modal | 8B | 8B | **28.6** | 27.0 | 11.8 | 68.0 | 7.5 |
| 14 | [Molmo3-8B](https://huggingface.co/allenai/Molmo3-8B) | Yes | VLM | 8B | 8B | **11.7** | 3.4 | 8.1 | 31.3 | 4.0 |

> *Note*: Open-source results are evaluated with `Qwen3.8-27B` as the LLM Judge and `tectonic` for CDM. Live LLM-as-a-Judge scores (`temperature=0`) may exhibit minor ±0.1–0.8 point fluctuations across runs due to vLLM floating-point nondeterminism.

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

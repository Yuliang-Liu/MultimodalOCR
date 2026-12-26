# OCRBench v2.2 — Multi-Judge Leaderboards & Pearson Correlation

To make local evaluation easier and more accessible to deploy, the main **OCRBench v2.2** leaderboard uses **`Qwen3.5-9B`** as the default LLM-as-a-Judge.  
This folder archives the reference leaderboards evaluated with **`Qwen3.8-27B`** and **`Gemini-3.8-Flash`**, and reports the **Pearson correlation coefficient (`r`)** across all three judges over the same **14 models** on all **4 splits** (Public EN, Public CN, Private EN, Private CN).

← Back to [OCRBench v2.2 Main README](../README.md)

---

## 1. Cross-Judge Consistency (Pearson Correlation `r`)

All pairwise **Pearson correlation coefficients** across the four splits are **`r ≥ 0.9996`**, showing that the three judge versions produce highly consistent overall scores.

<p align="center">
  <img src="./pearson_correlation.png" alt="OCRBench v2.2 Cross-Judge Pearson Correlation" width="100%">
</p>

| Split | Weighting | `Qwen3.5-9B` vs `Qwen3.8-27B` | `Qwen3.5-9B` vs `Gemini-3.8-Flash` | `Qwen3.8-27B` vs `Gemini-3.8-Flash` |
| :--- | :--- | :---: | :---: | :---: |
| **Public EN** | Task-equal | **0.9999** | **0.9997** | **0.9997** |
| **Public CN** | Task-equal | **0.9998** | **0.9997** | **0.9997** |
| **Private EN** | Sample-equal | **0.9996** | **0.9996** | **0.9997** |
| **Private CN** | Sample-equal | **0.9999** | **0.9997** | **0.9998** |

---

## 2. Archived Reference Leaderboards

### A. `Qwen3.8-27B` Judge (Previous Default)

#### Public Split — English
<p align="center">
  <img src="./qwen3.8_27b/leaderboard_public_en.png" alt="OCRBench v2.2 Public English Leaderboard (Qwen3.8-27B)" width="100%">
</p>

#### Public Split — Chinese
<p align="center">
  <img src="./qwen3.8_27b/leaderboard_public_cn.png" alt="OCRBench v2.2 Public Chinese Leaderboard (Qwen3.8-27B)" width="100%">
</p>

#### Private Split — English
<p align="center">
  <img src="./qwen3.8_27b/leaderboard_private_en.png" alt="OCRBench v2.2 Private English Leaderboard (Qwen3.8-27B)" width="100%">
</p>

#### Private Split — Chinese
<p align="center">
  <img src="./qwen3.8_27b/leaderboard_private_cn.png" alt="OCRBench v2.2 Private Chinese Leaderboard (Qwen3.8-27B)" width="100%">
</p>

---

### B. `Gemini-3.8-Flash` Judge

#### Public Split — English
<p align="center">
  <img src="./gemini_3.8_flash/leaderboard_public_en.png" alt="OCRBench v2.2 Public English Leaderboard (Gemini-3.8-Flash)" width="100%">
</p>

#### Public Split — Chinese
<p align="center">
  <img src="./gemini_3.8_flash/leaderboard_public_cn.png" alt="OCRBench v2.2 Public Chinese Leaderboard (Gemini-3.8-Flash)" width="100%">
</p>

#### Private Split — English
<p align="center">
  <img src="./gemini_3.8_flash/leaderboard_private_en.png" alt="OCRBench v2.2 Private English Leaderboard (Gemini-3.8-Flash)" width="100%">
</p>

#### Private Split — Chinese
<p align="center">
  <img src="./gemini_3.8_flash/leaderboard_private_cn.png" alt="OCRBench v2.2 Private Chinese Leaderboard (Gemini-3.8-Flash)" width="100%">
</p>

---

### C. `Qwen3.5-9B` Judge (Current Default)

Displayed directly on the [main README](../README.md):
- [Public Split — English](../assets/leaderboard_public_en.png)
- [Public Split — Chinese](../assets/leaderboard_public_cn.png)
- [Private Split — English](../assets/leaderboard_private_en.png)
- [Private Split — Chinese](../assets/leaderboard_private_cn.png)

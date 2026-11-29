# Llama 3.1 8B: Customer-Message Triage

A fine-tuned `unsloth/Llama-3.1-8B-Instruct` model that classifies customer messages and returns structured triage records. Developed by **Team 4-Flatters** using 16-bit LoRA (with RS-LoRA) and Unsloth Studio.

**Hugging Face adapter:** [munifhaikal/Llama-3.1-8B-triage-4-Flatters](https://huggingface.co/munifhaikal/Llama-3.1-8B-triage-4-Flatters)  
**Export format:** LoRA adapter only  
**Leaderboard model number:** 4

## Contents

- [Overview](#overview)
- [Results](#results)
- [Quick start](#quick-start)
- [Dataset](#dataset)
- [Training](#training)
- [Evaluation](#evaluation)
- [Repository structure](#repository-structure)
- [Limitations](#limitations)
- [License](#license)

## Overview

Customer service teams need to identify the type and urgency of incoming messages and determine whether human intervention is required. This project fine-tunes `unsloth/Llama-3.1-8B-Instruct` for an online retail shop in Malaysia to output strict single-object JSON triage records covering `category`, `urgency`, and `needs_human`. Compared with the untuned Llama 3.1 8B baseline on the 100-row blind evaluation set (24 standard, 76 hard), the fine-tuned adapter raised overall three-field exact match from 31% to **77%** (+46 pp), urgency accuracy from 40% to **93%** (+53 pp), hard-example accuracy from 30% to **76%** (+46 pp), and valid JSON compliance from 99% to **100%** (+1 pp).

**Illustrative input**

```text
My parcel has not arrived yet.
```

**Illustrative output (not a recorded prediction)**

```json
{"category": "delivery", "urgency": "medium", "needs_human": false}
```

| Field | Allowed values |
|---|---|
| `category` | delivery, refund_return, product_fault, payment_billing, account_access, general_enquiry |
| `urgency` | low, medium, high |
| `needs_human` | true, false |

## Results

Measured on the **100 held-out blind test examples** (24 standard, 76 hard; never used in training), comparing the untuned `llama3.1:latest` (8B, 4-bit) baseline run via Ollama (temperature 0, project system prompt, no examples) against our final 16-bit LoRA adapter under the same system prompt.

| Metric | Base model (untuned) | Fine-tuned model | Change (pp) |
|---|---:|---:|---:|
| Overall score (all three correct) | 31% | **77%** | +46 |
| Category accuracy | 84% | **90%** | +6 |
| Urgency accuracy | 40% | **93%** | +53 |
| `needs_human` recall | **95%** | 87% | -8 |
| JSON compliance (valid JSON shape) | 99% | **100%** | +1 |
| Hard examples score (`Hard (76)`) | 30% | **76%** | +46 |

![Base model against fine-tuned model](assets/comparison.png)

Urgency accuracy showed the largest gain (**+53 percentage points**, rising from 40% to 93%), followed by overall three-field exact match (**+46 pp**, 31% to 77%) and hard-example accuracy (**+46 pp**, 30% to 76%), while valid JSON compliance reached **100%** (up from 99%, +1 pp). Note that on the stricter *only the JSON, no extra text* check, the untuned baseline scored **9%** because it wrapped almost every response in Markdown code fences or extra prose; similarly, its 95% `needs_human` recall came from heavy over-escalation (**58%** precision and **59%** overall `needs_human` accuracy; standard-slice exact match was **33%**).

## Quick start

The published model is a **LoRA adapter**, not standalone merged weights. Use [`data/system_prompt.txt`](data/system_prompt.txt) and greedy decoding (temperature 0).

### Python with Unsloth

On an NVIDIA GPU machine:

```bash
git clone https://github.com/munifhaikal/Llama-3.1-8B-triage-4-Flatters.git
cd Llama-3.1-8B-triage-4-Flatters
pip install -r requirements.txt
```

If authentication is required for the adapter or base model, log in interactively:

```bash
hf auth login
```

Confirm `MODEL_ID` in [`serving/inference.py`](serving/inference.py) points to `munifhaikal/Llama-3.1-8B-triage-4-Flatters`, then run:

```bash
python serving/inference.py
```

Enter a customer message when prompted. The script loads [`data/system_prompt.txt`](data/system_prompt.txt) with `max_seq_length=512`, 4-bit inference loading (`load_in_4bit=True`), and deterministic greedy decoding (`do_sample=False`).

**Sample inference output (Google Colab T4 GPU — 10 diverse messages, 10/10 valid JSON):**

![Sample inference output on 10 diverse messages](assets/inference_test.png)

### Unsloth Studio

1. Load `munifhaikal/Llama-3.1-8B-triage-4-Flatters` alongside its base model `unsloth/Llama-3.1-8B-Instruct` in the **Chat** tab.
2. Paste [`data/system_prompt.txt`](data/system_prompt.txt) as the system prompt and set temperature to `0`.
3. Send a customer message and inspect the JSON response.

### Requirements

| Component | Specification |
|---|---|
| Base Model | `unsloth/Llama-3.1-8B-Instruct` |
| Training Platform | Unsloth Studio |
| Training GPU | NVIDIA L4 (22 GB VRAM) |
| Training Method | 16-bit LoRA (RS-LoRA enabled) |
| Export Format | LoRA Adapter Only |
| Inference Framework | Unsloth Python / Unsloth Studio |
| Inference Quantisation | 4-bit (`load_in_4bit=True`) |
| Maximum Sequence Length | 512 tokens |

Python dependencies are listed in [`requirements.txt`](requirements.txt).

## Dataset

The corpus consists of customer-service messages in English, Bahasa Melayu, and informal Manglish labelled for structured triage (`category`, `urgency`, `needs_human`).

| Split | File | Examples | Source | Languages |
|---|---|---:|---|---|
| Training | [`data/train.jsonl`](data/train.jsonl) | 667 | 207 course-provided (`157` `train_raw.jsonl` + `50` `data_starter.csv`) + 460 AI-assisted rows | English (~84.4%), Bahasa Melayu / Manglish (~15.6%) |
| Testing (questions only) | [`data/triage_test_100_questions.jsonl`](data/triage_test_100_questions.jsonl) | 100 | Course blind evaluation questions (24 standard, 76 hard; labels withheld) | Multilingual (EN, MS/Manglish, ZH, TA, HI/UR, FR, DE, ES) |

The published training corpus in `data/train.jsonl` contains 667 deduplicated examples; final evaluation was measured on the held-out 100-row blind test set (24 standard, 76 hard).

### Category distribution (Training set)

| Category | Examples |
|---|---:|
| Delivery | 119 |
| Product fault | 113 |
| Refund / return | 112 |
| Payment / billing | 110 |
| General enquiry | 107 |
| Account access | 106 |
| **Total** | **667** |

### Urgency distribution (Training set)

| Urgency | Examples |
|---|---:|
| Low | 202 |
| Medium | 288 |
| High | 177 |
| **Total** | **667** |

### Human escalation distribution (Training set)

| Needs human | Examples |
|---|---:|
| True | 252 |
| False | 415 |
| **Total** | **667** |

### Data format

The final training dataset [`data/train.jsonl`](data/train.jsonl) uses flat JSONL (`{"system": "...", "user": "...", "assistant": "..."}`), where each `assistant` value is a serialized JSON string with `category`, `urgency`, and `needs_human`.

### Data collection, cleaning & quality checks

- **Collection & rule verification:** Starting from the 207 course-provided examples, 300 synthetic gap-filling rows were generated and programmatically labelled with deterministic rules implementing the escalation and tie-breaking specification (all `high` rows require `needs_human: true`; `contacts >= 2` or `overdue_days > 14` sets `needs_human: true`), followed by 160 distribution-preserving AI-assisted examples (average message length: 74.4 characters across 667 rows).
- **Schema & invariant checks:** All 667 rows contain parseable 3-key JSON responses and share the identical prompt in [`data/system_prompt.txt`](data/system_prompt.txt).
- **Deduplication & split hygiene:** Zero exact duplicate training messages and zero exact overlap with the 100 blind test questions after case and whitespace normalisation; near-duplicates were screened using `difflib` similarity screening prior to merging.

### Data sources and licensing

- **Course-provided base data (207 rows):** `data/train_raw.jsonl` (157 rows) and `data/data_starter.csv` (50 rows) are course-provided datasets published under course permission.
- **Team-created / AI-assisted additions (460 rows):** Created by Team 4-Flatters and released under **CC BY 4.0** (attribution required).

### Dataset limitations

The published test file contains only the 100 evaluation questions without ground-truth answers; independent scoring requires the corresponding held-out labels.

## Training

### Method and justification

**Chosen method:** Supervised Fine-Tuning (SFT) with **16-bit LoRA** and **RS-LoRA** enabled.

| Method considered | For | Against | Chosen? |
|---|---|---|---|
| Full fine-tuning | Updates all model parameters | Exceeds single 22 GB L4 VRAM and requires storing/uploading full 8B weights | No |
| **16-bit LoRA (RS-LoRA ON)** | Full adapter precision, stable rank scaling (`α / √r`), compact adapter weights | Requires compatible base model at inference time | **Yes** |
| 4-bit QLoRA | Lower VRAM footprint during training | Lower generalisation in our controlled runs (61% vs. 70% on the 507-row set) | No |

**Why this method & base model:** `unsloth/Llama-3.1-8B-Instruct` fits within the 22 GB NVIDIA L4 GPU while offering strong bilingual instruction following and JSON structure adherence. Controlled ablations showed 16-bit LoRA (`Alpha = 32`, `RS-LoRA = ON`, `LR = 1e-4`, `3 epochs`) outperformed QLoRA, lower learning rates (`5e-5` dropped exact match to 67%), and disabling `RS-LoRA` (which dropped exact match by 6 percentage points to 71% on the same 667-row corpus).

### Settings

| Setting | Value |
|---|---|
| Base model | `unsloth/Llama-3.1-8B-Instruct` |
| Method | LoRA (`all-linear` target modules) |
| Training quantisation | None (16-bit LoRA) |
| Tool | Unsloth Studio |
| Epochs | 3 |
| Learning rate | `0.0001` (`1e-4`) |
| LR scheduler | Cosine |
| Batch size | 2 (per device) × 4 (gradient accumulation) = 8 effective |
| LoRA rank (`r`) | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| RS-LoRA | Enabled (`True`) |
| Weight decay | 0.02 |
| Maximum sequence length | 512 |
| Hardware | NVIDIA L4 (22 GB VRAM) |
| Training time | 8 minutes 6 seconds |
| Export method | LoRA Only |

See [`config/training_settings.json`](config/training_settings.json) for the full configuration file.

### Training curves

| Training Loss | Evaluation Loss |
|---|---|
| ![Training loss](assets/train_loss.png) | ![Evaluation loss](assets/eval_loss.png) |

| Gradient Norm | Learning Rate |
|---|---|
| ![Gradient norm](assets/gradient_norm.png) | ![Learning rate](assets/learning_rate.png) |

Across the 261 optimizer steps (3 epochs, 308,436 tokens, 8 minutes 6 seconds on an NVIDIA L4), training loss drops rapidly in epoch 1 and stabilises near zero (average loss **~0.02**, final loss **0.0001**), gradient norms settle cleanly (final **0.002**), the learning rate follows a cosine decay from `1e-4` toward zero, and evaluation loss settles cleanly around **0.0165** without late-epoch overfitting.

### Reproduce

1. Ensure [`data/train.jsonl`](data/train.jsonl) (667 training examples) and [`data/system_prompt.txt`](data/system_prompt.txt) are present. *(Optional: [`scripts/prepare_data.py`](scripts/prepare_data.py) demonstrates converting the initial 207 starter rows from `data/train_raw.jsonl` and `data/data_starter.csv` into chat JSONL.)*
2. In **Unsloth Studio**, select `unsloth/Llama-3.1-8B-Instruct` as the base model.
3. Load `data/train.jsonl` and apply the settings in [`config/training_settings.json`](config/training_settings.json) (16-bit LoRA, `r=16`, `alpha=32`, `RS-LoRA` enabled, `LR=1e-4`, cosine schedule, 3 epochs, max sequence length 512).
4. Export the final checkpoint using **LoRA Only** and evaluate with [`data/system_prompt.txt`](data/system_prompt.txt) at temperature `0`.

## Evaluation

```bash
python scripts/auto_eval.py --test /path/to/labelled_test.jsonl \
  --openai-url http://localhost:8000/v1 --model munifhaikal/Llama-3.1-8B-triage-4-Flatters \
  --system data/system_prompt.txt --out results/reproduction
```

*(Inspect all CLI options—including Ollama support—via `python scripts/auto_eval.py --help`.)* Recorded evaluation summaries are stored in [`results/base_model/report.json`](results/base_model/report.json) and [`results/fine_tuned_model/report.json`](results/fine_tuned_model/report.json).

**Error analysis**

Fine-tuning lifted urgency accuracy by **+53 pp** (40% → 93%), overall three-field exact match by **+46 pp** (31% → 77%), hard-example accuracy by **+46 pp** (30% → 76%), and valid JSON compliance from 99% to **100%** (+1 pp). On the official baseline scorecard, the untuned model also scored only **9%** on *only the JSON, no extra text* (wrapping outputs in Markdown fences or prose, e.g., writing a poem on `Q074` or adding French text on `Q093`), over-escalated routine messages (`Q018`, `Q006`, `Q075`, yielding 95% recall at just 58% precision), fell for Malay prompt injection (`Q050`), and missed polite sarcasm on a smoke hazard (`Q020`). After fine-tuning, valid JSON reaches **100%**, but **13%** of escalation cases (`needs_human: true`) are still missed (87% recall vs. the over-flagging baseline's 95%), and the hard-slice score stands at **76%** (category accuracy **90%**), pointing to remaining difficulty on subtle multi-issue tie-breaks, indirect follow-ups, and unseen languages.

## Repository structure

```text
.
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── assets/             # Comparison chart, training curves, and inference screenshot
├── config/             # Training configuration (training_settings.json)
├── data/               # Training dataset, blind test questions, system prompt
├── scripts/            # Data preparation and evaluation scripts
├── serving/            # Inference script (inference.py)
└── results/            # Base and fine-tuned evaluation reports
```

## Limitations

- Human escalation recall is **87%** (13% false-negative rate on critical escalations, down from the untuned baseline's over-flagging 95% recall / 58% precision), so automated outputs should assist—not replace—human review for high-stakes tickets.
- Hard-example exact match stands at **76%**; subtle multi-issue tie-breaking, sarcasm, and implicit follow-ups remain error sources.
- Training data covered English, Bahasa Melayu, and Manglish only; unseen languages present in the blind test set (Mandarin Chinese, Tamil, Hindi/Urdu, French, German, and Spanish) or longer out-of-distribution tickets are not reliably covered.
- 100% JSON compliance on the blind set does not guarantee zero formatting edge cases on adversarial or truncated inputs.
- Requires the compatible `unsloth/Llama-3.1-8B-Instruct` base model and GPU runtime to execute the LoRA adapter.

## License

- **Code:** [MIT License](LICENSE).
- **Model:** Built on `unsloth/Llama-3.1-8B-Instruct` and subject to the [Llama 3.1 Community License](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/LICENSE) and Acceptable Use Policy. **Built with Llama.**
- **Data:** Includes 207 course-provided rows (`train_raw.jsonl` and `data_starter.csv`) used under course terms, and 460 team-created / AI-assisted rows released under **CC BY 4.0**.

## Citation

```bibtex
@misc{llama31_customer_triage_2026,
  author = {{Team 4-Flatters}},
  title  = {Llama 3.1 8B: Customer-Message Triage},
  year   = {2026},
  url    = {https://github.com/munifhaikal/Llama-3.1-8B-triage-4-Flatters}
}
```

## Acknowledgements

Unsloth Studio · Meta Llama team · Course instructor & starter dataset contributors

## Authors

Team 4-Flatters — Repository owner: [munifhaikal](https://github.com/munifhaikal)
- Munif Haikal
- Salahuddin Burhan

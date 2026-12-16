# Deep Learning Framework for Vietnamese Speech Quality Assessment and Temporal Fault Localization

**Capstone Project Repository — IT3320E: Introduction to Deep Learning (20261), SoICT, Hanoi University of Science and Technology (HUST)**

An end-to-end deep learning system for **No-Reference Vietnamese Speech Quality Assessment (MOS Regression)** and **20 ms Temporal Fault Localization** (`noise`, `distortion`, `unnatural_pause`), complete with an **Interactive Web Demo**, **Gradio App**, and **Docker Containerization**.

- **Award**: **Third Place (`Third Rank`) — VLSP 2026 Speech Quality Assessment Shared Task** *(12th International Workshop on VLSP, Ho Chi Minh City)*
- **Live Interactive Web Demo (Hugging Face Space)**: https://huggingface.co/spaces/PhuocICT/vietnamese-sqa-dl20261
- **Trained PyTorch Model Checkpoints (`.pt`)**: https://huggingface.co/PhuocICT/vietnamese-sqa-dl20261-checkpoints

---

## 1. Team Members & Contributions (6 Members)

| Member | Student ID | Core Deep Learning & Engineering Ownership |
| :--- | :---: | :--- |
| **Phạm Đức Phước** *(Leader)* | `20235988` | Cross-Backbone Dual-Stream architecture; 2048-d `DualBackboneConformer` & 25-epoch `Conformer Peak` training (Run 4 top ensemble); system integration. |
| **Nguyễn Tiến Đạt** | `20239715` | Clean Vietnamese speech curation (`VIVOS`, `Common Voice 27.0`, neural TTS + `DNSMOS P.835`); 2,000-clip degradation engine & `WavLM`/`XLS-R` feature caching. |
| **Lê Hoàng Kiên** | `20235958` | `Dilated TCN + BiLSTM` (`FaultFrameHead`) baseline training; `QualiSpeech` prior audit; 125-clip speaker-disjoint Vietnamese validation benchmark & 20 ms evaluator. |
| **Nguyễn Trần Minh Nhật** | `20235986` | Multi-Scale `Conformer-Pro` ($k \in \{5,15,31\}$ + Boundary BCE) & `Decoupled Tri-Branch` decoders with `Focal + Soft-IoU + Presence` loss; ablations & Two-Tier Hysteresis tuning. |
| **Nguyễn Huy Diễn** | `20235910` | Multi-backbone `BiLSTM + ASP` MOS models (`XLS-R-300M`, `HuBERT-Large`, Frozen `WavLM`) + `SLSQP` blending; ASR error diagnostics & Gradio demo (`app_gradio.py`). |
| **Nguyễn Đức Thắng** | `20235998` | Transformer `LoRA` ($r=16, \alpha=32$) Q/V injection & `WavLM-Large LoRA` MOS fine-tuning; multi-task ASR-entropy diagnostics; `Dockerfile`, `docker-compose.yml` & 142 `pytest` tests. |

---

## 2. System Architecture & Benchmark Summary

- **Utterance-Level MOS Head (`40%` metric weight)**: BiLSTM ($d_h = 128$) + Attention-weighted Statistics Pooling ($\mathbf{e} = [\boldsymbol{\mu} \,\|\, \boldsymbol{\sigma}] \in \mathbb{R}^{512}$) + bounded MLP ($[1.0, 5.0]$). Blending LoRA `WavLM-Large` ($0.247$), Frozen `WavLM-Large` ($0.364$), and LoRA `XLS-R-300M` ($0.389$) via SLSQP achieves **$\text{PCC}_{\text{MOS}} = 0.703139$** zero-shot on 302 blind Vietnamese test clips.
- **Temporal Fault Localization Decoders (`60%` metric weight)**: Compares 5 deep temporal architectures trained on 2,000 synthetic Vietnamese clips (`9,270.4 s`) under $\mathcal{L}_{\text{Focal}} + 0.5\mathcal{L}_{\text{Soft-IoU}} + 0.2\mathcal{L}_{\text{Presence}}$, reaching **Final Score = `0.530785`** ($\text{F1}_{\text{macro}} = 0.5239$, $\text{IoU}_{\text{macro}} = 0.3078$) on blind evaluation.

| Configuration | Decoder Ensemble | Vietnamese Dev Score | Blind Test $\text{F1}_{\text{mac}}$ | Blind Test $\text{IoU}_{\text{mac}}$ | Blind Final Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Run 1 | `1.00` English Dilated TCN + BiLSTM | `0.5300` | `0.4942` | `0.3033` | `0.520512` |
| Run 2 | `0.70` Conformer (10ep) + `0.30` Decoupled | `0.7955` | `0.4898` | `0.3002` | `0.518264` |
| Run 3 | `0.60` Peak + `0.20` Conformer-Pro + `0.20` Decoupled | `0.8064` | **`0.5266`** | `0.2941` | `0.527468` |
| **Run 4 (Best)** | **`0.60` Dual Conformer (2048-d) + `0.40` Peak (25ep)** | `0.8180` | `0.5239` | **`0.3078`** | **`0.530785`** |
| Run 5 | `0.50` Dual + `0.25` Peak + `0.15` Pro + `0.10` Decoupled | **`0.8229`** | `0.5087` | `0.3012` | `0.524251` |

---

## 3. Quickstart: Gradio Demo & Docker Deployment

### Option A: Launch via Docker Compose (Recommended)
```bash
docker compose up --build
```
Open **`http://localhost:7860`** in your browser to upload or record 16 kHz Vietnamese speech, inspect MOS predictions, view aligned Waveform / Spectrogram / 20 ms Fault Posterior timelines, and tune Two-Tier Hysteresis thresholds interactively.

### Option B: Run Locally with Python 3.11+
```bash
pip install -r requirements.txt
pip install gradio pytest

# 1. Run the 142-case automated unit test suite
pytest

# 2. Launch the Interactive Gradio Web Demo
python app_gradio.py
```

"""Interactive Gradio Demo for Vietnamese Speech Quality Assessment & Temporal Fault Localization.

Course: IT3320E - Introduction to Deep Learning (20261) - SoICT, HUST
Run locally:
    pip install gradio
    python app_gradio.py
Or via Docker:
    docker compose up --build
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import zipfile
from math import gcd
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, stft

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
for p in (ROOT, SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from sqa.frame_grid import MODEL_GRID
from sqa.postprocess import PostProcessConfig, predict_fault_type, serialize_intervals

FAULT_TYPES = ("noise", "distortion", "unnatural_pause")
FAULT_COLORS = {
    "noise": "#0284C7",
    "distortion": "#DC2626",
    "unnatural_pause": "#D97706",
}
FAULT_LABELS = {
    "noise": "Background Noise",
    "distortion": "Signal Distortion",
    "unnatural_pause": "Unnatural Pause",
}

ARCH_CHOICES = [
    "Run 4 (Best): 0.60 Dual Conformer (2048-d) + 0.40 Conformer Peak",
    "Run 5: 0.50 Dual + 0.25 Peak + 0.15 Conformer-Pro + 0.10 Decoupled",
    "Run 3: 0.60 Conformer Peak + 0.20 Conformer-Pro + 0.20 Decoupled",
    "Standalone: Cross-Backbone Dual Conformer (2048-d WavLM + XLS-R)",
    "Standalone: WavLM Conformer Peak (1024-d, 25 epochs)",
    "Standalone: Multi-Scale Conformer-Pro (k = 5, 15, 31)",
    "Standalone: Decoupled Tri-Branch (CNN + Dilated TCN + BiLSTM)",
]

_NEURAL_CACHE: dict[str, Any] = {"loaded": False, "available": False}
_NEURAL_LOCK = threading.Lock()


def load_mono_16k(audio_path: str | Path, target_sr: int = 16000) -> tuple[np.ndarray, float]:
    wav, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = np.mean(wav, axis=1)
    wav = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    raw_duration = max(float(len(wav)) / max(float(sr), 1.0), 0.02)
    if len(wav) > 0 and sr != target_sr:
        g = gcd(int(sr), target_sr)
        wav = resample_poly(wav, target_sr // g, int(sr) // g).astype(np.float32)
    min_samples = int(0.25 * target_sr)
    if len(wav) < min_samples:
        wav = np.pad(wav, (0, min_samples - len(wav)), mode="constant").astype(np.float32)
    duration = max(raw_duration, float(len(wav)) / float(target_sr))
    return wav.astype(np.float32), duration


def _safe_torch_load(ckpt_path: Path):
    import torch
    try:
        return torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(ckpt_path, map_location="cpu", weights_only=False)


def _try_load_neural_engine() -> dict[str, Any]:
    if _NEURAL_CACHE["loaded"]:
        return _NEURAL_CACHE
    with _NEURAL_LOCK:
        if _NEURAL_CACHE["loaded"]:
            return _NEURAL_CACHE
        try:
            return _load_neural_engine_locked()
        finally:
            _NEURAL_CACHE["loaded"] = True


def _load_neural_engine_locked() -> dict[str, Any]:
    try:
        import torch
        from transformers import AutoModel, WavLMModel
        from sqa.lora import attach_manual_lora, patch_wavlm_attention
        from sqa.model import UtmosNisqaQualityHead, normalize_waveform
        from scripts.train_conformer_fault_head import ConformerFaultHead
        from scripts.train_conformer_pro import ConformerProFaultHead
        from scripts.train_decoupled_fault_head import DecoupledFaultHead
        from scripts.train_dual_backbone_conformer import DualBackboneConformerHead

        out_dir = ROOT / "outputs" / "fault_head_v5"
        dual_ckpt = out_dir / "best_dual_backbone_conformer.pt"
        peak_ckpt = out_dir / "best_conformer_25ep.pt"
        pro_ckpt = out_dir / "best_conformer_pro.pt"
        dec_ckpt = out_dir / "best_decoupled_fault_head.pt"
        zip_ckpt = ROOT / "checkpoints_official_runs_2_to_5.zip"

        if (not dual_ckpt.exists() or not peak_ckpt.exists()) and zip_ckpt.exists():
            try:
                out_dir.mkdir(parents=True, exist_ok=True)
                target_extract = out_dir
                with zipfile.ZipFile(zip_ckpt, "r") as zf:
                    zf.extractall(target_extract)
            except OSError:
                target_extract = Path(tempfile.gettempdir()) / "sqa_fault_head_v5"
                target_extract.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zip_ckpt, "r") as zf:
                    zf.extractall(target_extract)
                dual_ckpt = target_extract / "best_dual_backbone_conformer.pt"
                peak_ckpt = target_extract / "best_conformer_25ep.pt"
                pro_ckpt = target_extract / "best_conformer_pro.pt"
                dec_ckpt = target_extract / "best_decoupled_fault_head.pt"

        if not (dual_ckpt.exists() and peak_ckpt.exists()):
            return _NEURAL_CACHE

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        m_dual = DualBackboneConformerHead(2048, 256, 2).eval().to(device)
        m_dual.load_state_dict(_safe_torch_load(dual_ckpt))

        m_peak = ConformerFaultHead(1024, 256, 2).eval().to(device)
        m_peak.load_state_dict(_safe_torch_load(peak_ckpt))

        m_pro = None
        if pro_ckpt.exists():
            m_pro = ConformerProFaultHead(1024, 256, 2).eval().to(device)
            m_pro.load_state_dict(_safe_torch_load(pro_ckpt))

        m_dec = None
        if dec_ckpt.exists():
            m_dec = DecoupledFaultHead(1024, 128).eval().to(device)
            m_dec.load_state_dict(_safe_torch_load(dec_ckpt))

        def _load_backbone(cls, model_id: str):
            try:
                return cls.from_pretrained(model_id, local_files_only=True).eval().to(device)
            except Exception:
                return cls.from_pretrained(model_id).eval().to(device)

        wavlm_bb = _load_backbone(WavLMModel, "microsoft/wavlm-large")
        for p in wavlm_bb.parameters():
            p.requires_grad = False
        xlsr_bb = _load_backbone(AutoModel, "facebook/wav2vec2-xls-r-300m")
        for p in xlsr_bb.parameters():
            p.requires_grad = False

        # Save original frozen attention methods, then also prepare LoRA + UtmosNisqa MOS head
        orig_attn_fns = [layer.attention.torch_multi_head_self_attention for layer in wavlm_bb.encoder.layers]
        lora_attn_fns = None
        q_head = None

        mos_ckpt_path = ROOT / "checkpoints" / "wavlm_utmos_nisqa_lora_trainval_best.pt"
        if mos_ckpt_path.exists():
            m_ck = _safe_torch_load(mos_ckpt_path)
            r = int(m_ck.get("lora_r", 16))
            alpha = float(m_ck.get("lora_alpha", 32.0))
            attach_manual_lora(wavlm_bb, r=r, alpha=alpha)
            wavlm_bb.load_state_dict(m_ck["lora_state_dict"], strict=False)
            patch_wavlm_attention(wavlm_bb)
            lora_attn_fns = [layer.attention.torch_multi_head_self_attention for layer in wavlm_bb.encoder.layers]
            # Restore frozen default
            for layer, fn in zip(wavlm_bb.encoder.layers, orig_attn_fns):
                layer.attention.torch_multi_head_self_attention = fn

            q_kw = m_ck.get("quality_head_kwargs", {"bilstm_hidden": 128, "dropout": 0.1, "use_fault_features": False})
            qh = UtmosNisqaQualityHead(hidden_size=1024, **q_kw).eval().to(device)
            qh.load_state_dict(m_ck["quality_head_state_dict"], strict=True)
            q_head = qh

        _NEURAL_CACHE.update({
            "available": True,
            "device": device,
            "m_dual": m_dual,
            "m_peak": m_peak,
            "m_pro": m_pro,
            "m_dec": m_dec,
            "wavlm_bb": wavlm_bb,
            "xlsr_bb": xlsr_bb,
            "orig_attn_fns": orig_attn_fns,
            "lora_attn_fns": lora_attn_fns,
            "q_head": q_head,
            "normalize_waveform": normalize_waveform,
        })
    except Exception as exc:
        print(f"[Gradio] Neural load warning: {exc}")
        _NEURAL_CACHE["available"] = False
    return _NEURAL_CACHE


def _dsp_fallback_inference(wav: np.ndarray, sr: int = 16000) -> tuple[float, np.ndarray]:
    """Fast 20 ms spectral-acoustic fallback when 2.4 GB SSL weights are offline."""
    hop = int(0.02 * sr)
    win = int(0.025 * sr)
    n_frames = max(1, (len(wav) - win) // hop + 1)
    probs = np.zeros((n_frames, 3), dtype=np.float32)

    _, _, zxx = stft(wav, fs=sr, nperseg=win, noverlap=win - hop, boundary=None)
    mag = np.abs(zxx) + 1e-8
    t_len = min(n_frames, mag.shape[1])

    rms = np.zeros(n_frames, dtype=np.float32)
    clip_ratio = np.zeros(n_frames, dtype=np.float32)
    peak = max(float(np.max(np.abs(wav))), 1e-4)
    for i in range(n_frames):
        seg = wav[i * hop : i * hop + win]
        if len(seg) == 0:
            continue
        rms[i] = float(np.sqrt(np.mean(seg ** 2) + 1e-10))
        clip_ratio[i] = float(np.mean(np.abs(seg) > 0.92 * peak))

    geo_mean = np.exp(np.mean(np.log(mag[:, :t_len]), axis=0))
    arith_mean = np.mean(mag[:, :t_len], axis=0)
    flatness = np.clip(geo_mean / (arith_mean + 1e-8), 0.0, 1.0)

    hf_idx = int(mag.shape[0] * 0.45)
    hf_ratio = np.sum(mag[hf_idx:, :t_len], axis=0) / (np.sum(mag[:, :t_len], axis=0) + 1e-8)

    active_rms = np.percentile(rms, 80) + 1e-6
    rel_db = 20.0 * np.log10(rms / active_rms + 1e-6)

    probs[:t_len, 0] = np.clip(1.35 * flatness + 0.45 * hf_ratio, 0.02, 0.96)
    probs[:t_len, 1] = np.clip(3.2 * clip_ratio[:t_len] + 0.85 * hf_ratio * (rms[:t_len] > 0.35 * active_rms), 0.02, 0.98)

    mid_mask = np.ones(n_frames, dtype=np.float32)
    margin = min(12, n_frames // 5)
    if margin > 0:
        mid_mask[:margin] = 0.0
        mid_mask[-margin:] = 0.0
    pause_raw = ((rel_db < -26.0).astype(np.float32)) * mid_mask
    kernel = np.ones(7, dtype=np.float32) / 7.0
    probs[:, 2] = np.clip(np.convolve(pause_raw, kernel, mode="same") * 0.85, 0.01, 0.95)

    mos_est = float(np.clip(
        4.45
        - 1.35 * float(np.mean(probs[:, 1] > 0.45))
        - 0.95 * float(np.mean(probs[:, 0] > 0.45))
        - 0.80 * float(np.mean(probs[:, 2] > 0.40)),
        1.0,
        5.0,
    ))
    return mos_est, probs


def run_sqa_pipeline(
    audio_path: str,
    arch_choice: str = ARCH_CHOICES[0],
    show_gt: bool = True,
    tau_high_noise: float = 0.50,
    tau_low_noise: float = 0.20,
    tau_high_dist: float = 0.55,
    tau_low_dist: float = 0.25,
    tau_high_pause: float = 0.40,
    tau_low_pause: float = 0.15,
    merge_gap: float = 0.04,
) -> tuple[str, plt.Figure, str]:
    plt.close("all")
    if not audio_path or not Path(audio_path).exists():
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.text(0.5, 0.5, "Please upload, record, or click a sample 16 kHz Vietnamese speech clip (.wav)", ha="center", va="center", fontsize=12)
        ax.axis("off")
        return "### Waiting for audio input...", fig, "{}"

    try:
        wav, dur = load_mono_16k(audio_path, target_sr=16000)
    except Exception as exc:
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.text(0.5, 0.5, f"Could not decode audio file: {exc}", ha="center", va="center", fontsize=11, color="#DC2626")
        ax.axis("off")
        return f"### Audio Decode Error: `{exc}`", fig, "{}"
    fname = Path(audio_path).name

    engine = _try_load_neural_engine()
    lora_mos: float | None = None

    if engine.get("available"):
        import torch
        device = engine["device"]
        wavlm_bb = engine["wavlm_bb"]
        with torch.no_grad():
            # 1) Frozen WavLM + XLS-R pass for Temporal Fault Localization Decoders
            for layer, fn in zip(wavlm_bb.encoder.layers, engine["orig_attn_fns"]):
                layer.attention.torch_multi_head_self_attention = fn

            wav_t = torch.from_numpy(wav).float().to(device)[None]
            mask = torch.ones_like(wav_t, dtype=torch.long)
            wav_norm = engine["normalize_waveform"](wav_t, mask)

            h_wavlm = wavlm_bb(wav_norm, attention_mask=mask).last_hidden_state
            h_xlsr = engine["xlsr_bb"](wav_t).last_hidden_state
            min_t = min(h_wavlm.shape[1], h_xlsr.shape[1])
            h_wavlm, h_xlsr = h_wavlm[:, :min_t, :], h_xlsr[:, :min_t, :]
            h_fused = torch.cat([h_wavlm, h_xlsr], dim=-1)
            vmask = torch.ones((1, min_t), dtype=torch.bool, device=device)

            p_dual = torch.sigmoid(engine["m_dual"](h_fused, valid_mask=vmask))[0].cpu().numpy()
            p_peak = torch.sigmoid(engine["m_peak"](h_wavlm, valid_mask=vmask))[0].cpu().numpy()
            p_pro = torch.sigmoid(engine["m_pro"](h_wavlm, valid_mask=vmask))[0].cpu().numpy() if engine["m_pro"] is not None else p_peak
            p_dec = torch.sigmoid(engine["m_dec"](h_wavlm, valid_mask=vmask))[0].cpu().numpy() if engine["m_dec"] is not None else p_peak

            if arch_choice.startswith("Run 4"):
                probs = 0.60 * p_dual + 0.40 * p_peak
            elif arch_choice.startswith("Run 5"):
                probs = 0.50 * p_dual + 0.25 * p_peak + 0.15 * p_pro + 0.10 * p_dec
            elif arch_choice.startswith("Run 3"):
                probs = 0.60 * p_peak + 0.20 * p_pro + 0.20 * p_dec
            elif "Dual Conformer" in arch_choice:
                probs = p_dual
            elif "Conformer Peak" in arch_choice:
                probs = p_peak
            elif "Conformer-Pro" in arch_choice:
                probs = p_pro
            else:
                probs = p_dec

            # 2) LoRA WavLM + UtmosNisqa BiLSTM-ASP pass for live MOS regression
            if engine["q_head"] is not None and engine["lora_attn_fns"] is not None:
                for layer, fn in zip(wavlm_bb.encoder.layers, engine["lora_attn_fns"]):
                    layer.attention.torch_multi_head_self_attention = fn
                h_lora = wavlm_bb(wav_norm, attention_mask=mask).last_hidden_state[:, :min_t, :]
                f_tensor = torch.from_numpy(probs).float().to(device)[None]
                lora_mos = float(engine["q_head"](h_lora, vmask, fault_probs=f_tensor).item())
                for layer, fn in zip(wavlm_bb.encoder.layers, engine["orig_attn_fns"]):
                    layer.attention.torch_multi_head_self_attention = fn
                mos_score = lora_mos
            else:
                mos_score, _ = _dsp_fallback_inference(wav)

        mode_tag = f"Live Neural Inference on `{device.type.upper()}` — `{arch_choice}`"
    else:
        mode_tag = "Fast Spectral-Acoustic Fallback Engine (Offline Container Mode)"
        mos_score, probs = _dsp_fallback_inference(wav)

    # Check if SLSQP Tri-Ensemble MOS & Ground Truth exist (for benchmark clips)
    tri_mos: float | None = None
    sub_v11 = ROOT / "submissions" / "submission_v11.json"
    if sub_v11.exists():
        try:
            items = json.loads(sub_v11.read_text(encoding="utf-8"))
            match = next((x for x in items if x["file_id"] == fname), None)
            if match is not None:
                tri_mos = float(match["quality_score"])
                mos_score = tri_mos
        except Exception:
            pass

    gt_entry: dict[str, Any] | None = None
    if show_gt:
        for gt_candidate in (
            ROOT / "data" / "private_test_ground_truth.json",
            ROOT / "samples" / "samples_ground_truth.json",
        ):
            if gt_candidate.exists():
                try:
                    gt_items = json.loads(gt_candidate.read_text(encoding="utf-8"))
                    gt_entry = next((x for x in gt_items if x["file_id"] == fname), None)
                    if gt_entry is not None:
                        break
                except Exception:
                    gt_entry = None

    cfgs = {
        "noise": PostProcessConfig(
            tau_frame=float(tau_high_noise),
            tau_low=min(float(tau_low_noise), max(0.01, float(tau_high_noise) - 0.01)),
            use_hysteresis=True,
            min_duration=0.08,
            merge_gap=float(merge_gap),
        ),
        "distortion": PostProcessConfig(
            tau_frame=float(tau_high_dist),
            tau_low=min(float(tau_low_dist), max(0.01, float(tau_high_dist) - 0.01)),
            use_hysteresis=True,
            min_duration=0.00,
            merge_gap=float(merge_gap),
        ),
        "unnatural_pause": PostProcessConfig(
            tau_frame=float(tau_high_pause),
            tau_low=min(float(tau_low_pause), max(0.01, float(tau_high_pause) - 0.01)),
            use_hysteresis=True,
            min_duration=0.04,
            merge_gap=float(merge_gap),
        ),
    }

    faults: dict[str, list[list[float]]] = {}
    for idx, ft in enumerate(FAULT_TYPES):
        ivs, _, _, _ = predict_fault_type(probs[:, idx], MODEL_GRID, dur, cfgs[ft])
        raw_ivs = serialize_intervals(ivs, round_digits=2, duration=dur)
        faults[ft] = [[round(float(s), 2), round(float(e), 2)] for s, e in raw_ivs]

    if mos_score >= 3.9:
        tier = "Good / Clean Speech"
    elif mos_score >= 3.1:
        tier = "Fair / Mild-to-Moderate Degradation"
    elif mos_score >= 2.3:
        tier = "Poor / Noticeable Degradation"
    else:
        tier = "Bad / Severe Degradation"

    mos_detail = f"**{mos_score:.4f} / 5.00** ({tier})"
    if tri_mos is not None and lora_mos is not None:
        mos_detail += f" — *SLSQP Tri-Ensemble: `{tri_mos:.4f}` | Live WavLM-LoRA ASP: `{lora_mos:.4f}`*"
    if gt_entry is not None and gt_entry.get("quality_score") is not None:
        mos_detail += f" | **Ground-Truth MOS: `{float(gt_entry['quality_score']):.3f}`**"

    summary_md = (
        f"### Utterance Perceptual Quality (MOS): {mos_detail}\n"
        f"- **Audio File**: `{fname}` (`{dur:.2f} s`, `16 kHz mono`) | **Engine**: {mode_tag}\n"
        f"- **Predicted Fault Spans**: Noise `{faults['noise']}` | "
        f"Distortion `{faults['distortion']}` | "
        f"Unnatural Pause `{faults['unnatural_pause']}`"
    )
    if gt_entry is not None:
        gtf = gt_entry["faults"]
        summary_md += (
            f"\n- **Ground-Truth Spans**: Noise `{gtf['noise']}` | "
            f"Distortion `{gtf['distortion']}` | "
            f"Unnatural Pause `{gtf['unnatural_pause']}`"
        )

    # 3-panel Matplotlib Visualization
    fig, axes = plt.subplots(3, 1, figsize=(11.2, 6.8), sharex=True, gridspec_kw={"height_ratios": [1.15, 1.05, 1.35]})
    t_wav = np.linspace(0.0, dur, num=len(wav))
    axes[0].plot(t_wav, wav, color="#334155", linewidth=0.55)
    axes[0].set_ylabel("Amplitude")
    title_str = f"Waveform & Localized Fault Intervals — {fname} (Pred MOS = {mos_score:.2f}"
    if gt_entry is not None and gt_entry.get("quality_score") is not None:
        title_str += f", GT MOS = {float(gt_entry['quality_score']):.2f}"
    title_str += ")"
    axes[0].set_title(title_str, fontweight="bold", fontsize=10.5)
    axes[0].grid(True, alpha=0.25)

    for ft in FAULT_TYPES:
        for s, e in faults[ft]:
            axes[0].axvspan(s, e, color=FAULT_COLORS[ft], alpha=0.25, label=f"Pred {FAULT_LABELS[ft]}")
        if gt_entry is not None:
            for s, e in gt_entry["faults"].get(ft, []):
                axes[0].axvspan(s, e, ymin=0.86, ymax=1.0, color=FAULT_COLORS[ft], alpha=0.85, label=f"GT {FAULT_LABELS[ft]}")

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        uniq = dict(zip(labels, handles))
        axes[0].legend(uniq.values(), uniq.keys(), loc="upper right", fontsize=7.8, ncol=2)

    f_bins, t_spec, zxx = stft(wav, fs=16000, nperseg=400, noverlap=240)
    spec_db = 20.0 * np.log10(np.abs(zxx) + 1e-6)
    axes[1].pcolormesh(t_spec, f_bins / 1000.0, spec_db, shading="auto", cmap="magma")
    axes[1].set_ylabel("Freq (kHz)")
    axes[1].set_title("Short-Time Fourier Spectrogram (0–8 kHz)", fontsize=10)

    t_frames = np.arange(probs.shape[0]) * MODEL_GRID.frame_hop_sec + MODEL_GRID.offset_sec
    for idx, ft in enumerate(FAULT_TYPES):
        axes[2].plot(t_frames, probs[:, idx], color=FAULT_COLORS[ft], linewidth=1.6, label=FAULT_LABELS[ft])
    axes[2].axhline(tau_high_dist, color="#475569", linestyle="--", linewidth=0.9, label="tau_high (Dist)")
    axes[2].axhline(tau_low_dist, color="#94A3B8", linestyle=":", linewidth=0.9, label="tau_low (Dist)")
    axes[2].set_ylim(-0.03, 1.03)
    axes[2].set_ylabel("Posterior")
    axes[2].set_xlabel("Time (seconds)")
    axes[2].set_title("20 ms Frame-Level Fault Posteriors & Two-Tier Hysteresis Thresholds", fontsize=10)
    axes[2].legend(loc="upper right", ncol=3, fontsize=8)
    axes[2].grid(True, alpha=0.25)
    axes[2].set_xlim(0.0, max(dur, 0.5))

    plt.tight_layout()

    payload: dict[str, Any] = {
        "file_id": fname,
        "architecture": arch_choice,
        "duration_sec": round(dur, 3),
        "quality_score": round(mos_score, 4),
        "faults": faults,
    }
    if lora_mos is not None:
        payload["live_wavlm_lora_asp_mos"] = round(lora_mos, 4)
    if gt_entry is not None:
        payload["ground_truth"] = {
            "quality_score": gt_entry.get("quality_score"),
            "faults": gt_entry["faults"],
        }
    return summary_md, fig, json.dumps(payload, indent=2, ensure_ascii=False)


def build_gradio_interface():
    import gradio as gr

    audio_dir = ROOT / "data" / "private_test" / "audio"
    curated = ["pt_00027.wav", "pt_00229.wav", "pt_00014.wav", "pt_00413.wav", "pt_00738.wav"]
    sample_files: list[str] = []
    if audio_dir.exists():
        for name in curated:
            p = audio_dir / name
            if p.exists():
                sample_files.append(str(p))

    bundled_dir = ROOT / "samples"
    bundled_curated = [
        "vi_test_v1_000001.wav",
        "vi_test_v1_000000.wav",
        "vi_test_v1_000002.wav",
        "vi_test_v1_000010.wav",
    ]
    if bundled_dir.exists():
        for name in bundled_curated:
            p = bundled_dir / name
            if p.exists():
                sample_files.append(str(p))

    with gr.Blocks(title="Vietnamese SQA & Fault Localization — IT3320E (DL 20261)") as demo:
        gr.Markdown(
            "# Vietnamese Speech Quality Assessment & 20 ms Temporal Fault Localization\n"
            "**Capstone Project — IT3320E: Introduction to Deep Learning (20261), SoICT, HUST**  \n"
            "Compare **Cross-Backbone Dual Conformer (`WavLM-Large + XLS-R-300M`)**, **Conformer Peak**, "
            "**Multi-Scale Conformer-Pro**, and **Decoupled Tri-Branch** decoders alongside **LoRA WavLM + BiLSTM-ASP MOS Regression**."
        )

        with gr.Row():
            with gr.Column(scale=1):
                audio_in = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Input 16 kHz Vietnamese Speech (.wav)")
                arch_dd = gr.Dropdown(choices=ARCH_CHOICES, value=ARCH_CHOICES[0], label="Deep Learning Decoder / Ensemble Architecture")
                gt_chk = gr.Checkbox(value=True, label="Overlay Ground-Truth Bars (when evaluating benchmark clips)")
                with gr.Accordion("Two-Tier Hysteresis Post-Processing Calibration", open=False):
                    th_n = gr.Slider(0.15, 0.85, value=0.50, step=0.05, label="Noise tau_high")
                    tl_n = gr.Slider(0.05, 0.50, value=0.20, step=0.05, label="Noise tau_low")
                    th_d = gr.Slider(0.15, 0.85, value=0.55, step=0.05, label="Distortion tau_high")
                    tl_d = gr.Slider(0.05, 0.50, value=0.25, step=0.05, label="Distortion tau_low")
                    th_p = gr.Slider(0.15, 0.85, value=0.40, step=0.05, label="Unnatural Pause tau_high")
                    tl_p = gr.Slider(0.05, 0.50, value=0.15, step=0.05, label="Unnatural Pause tau_low")
                    mg = gr.Slider(0.00, 0.20, value=0.04, step=0.02, label="Merge Gap g_merge (s)")
                run_btn = gr.Button("Analyze Speech Quality & Localize Faults", variant="primary")
                if sample_files:
                    gr.Examples(
                        examples=[[s] for s in sample_files],
                        inputs=[audio_in],
                        label="Showcase Vietnamese Clips (pt_00027: Distortion 88.4% IoU | pt_00229: Clean MOS 4.64 | vi_test_v1_*: Bundled Dev Clips)",
                    )

            with gr.Column(scale=2):
                out_md = gr.Markdown(label="Quality Assessment Summary")
                out_plot = gr.Plot(label="Temporal Fault Localization Timeline (Top Stripe = Ground Truth)")
                out_json = gr.Code(language="json", label="Structured SQA JSON Output")

        run_btn.click(
            fn=run_sqa_pipeline,
            inputs=[audio_in, arch_dd, gt_chk, th_n, tl_n, th_d, tl_d, th_p, tl_p, mg],
            outputs=[out_md, out_plot, out_json],
        )
    return demo


if __name__ == "__main__":
    print("Starting background pre-load of neural backbones & checkpoints...")
    threading.Thread(target=_try_load_neural_engine, daemon=True).start()
    app = build_gradio_interface()
    default_host = "0.0.0.0" if "SPACE_ID" in os.environ else "127.0.0.1"
    host = os.environ.get("GRADIO_SERVER_NAME", default_host)
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    app.launch(server_name=host, server_port=port)

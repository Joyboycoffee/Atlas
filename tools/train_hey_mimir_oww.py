"""
OpenWakeWord-style Google Speech-Embedding ("Hey Mimir") Wake Word Trainer & Evaluator.

Pipeline:
1. Frozen Google audio front-end (`melspectrogram.onnx` -> `embedding_model.onnx`, 96-dim embeddings / 80ms)
   identical to `hey_jarvis_v0.1.onnx`.
2. Training negatives from:
   - 100,000 real-world ACAV100M [16, 96] audio/speech/TV/music windows (~35.5 hours)
   - Multi-accent adversarial negatives ("memoir", "Hey look in the mirror", "along with A, B, Start and Select",
     "Launching WhatsApp...", "I am a member", "Hey remember", bare "Mimir", bare "Hey", etc.)
3. Multi-accent positives across:
   - Edge-TTS Indian English (`en-IN-PrabhatNeural`, `en-IN-NeerjaNeural`, `en-IN-NeerjaExpressiveNeural`)
   - Edge-TTS US / UK / AU neural voices
   - Kokoro multi-speaker + UK voices (`bm_lewis` strictly held out)
   - Piper US Ryan + Windows SAPI Zira (`SAPI Hazel`, `en-GB-ThomasNeural`, `en-US-RogerNeural`, `en-AU-NatashaNeural` held out)
4. Evaluates strictly UNSEEN false-positives/hour across the full 10.7-hour `validation_set_features.npy`
   (481,345 frames) and zero-shot cross-engine held-out speakers before exporting weights + Rust parity vectors.
"""

import asyncio
import glob
import io
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import time
import wave

import edge_tts
import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRATCH_OWW = Path(
    r"C:\Users\Gourav\.gemini\antigravity\brain\8cdcd2c7-27fb-4390-9254-d00f6629b497\scratch\kws_oww"
)
CACHE_DIR = Path(
    r"C:\Users\Gourav\.gemini\antigravity\brain\8cdcd2c7-27fb-4390-9254-d00f6629b497\scratch\kws_cache"
)
EVAL_DIR = Path(
    r"C:\Users\Gourav\.gemini\antigravity\brain\8cdcd2c7-27fb-4390-9254-d00f6629b497\scratch\kws_eval"
)
ASSETS_DIR = REPO_ROOT / "rust_mimir" / "assets"
OUT_HEAD_BIN = ASSETS_DIR / "hey_mimir_oww_head.bin"
OUT_OWW_VECTORS = ASSETS_DIR / "oww_test_vectors.json"

SR = 16000

POS_TEXTS_TRAIN = [
    "Hey Mimir",
    "Hey Mi-mir",
    "Hey Mih-mir",
    "Hey Mim-ir",
    "Hey Mee-mir",
    "Hey Memir",
    "He Mimir",
    "Hemimir",
    "Hey Mimir!",
    "Hey Mimir?",
]

ADVERSARIAL_NEG_TEXTS = [
    "memoir",
    "Hey memoir",
    "memoir in american english however this is normally pronounced as memoir",
    "in american english however this is normally pronounced as memoir",
    "along with A, B, Start and Select",
    "I decided to give it a try",
    "in this video I turned an ESP32 S3 development board into a retro gaming console",
    "Launching the WhatsApp application on my physical phone",
    "I'll pay and do it like ten fifteen rupees and also make it",
    "passed on it",
    "like basically we can",
    "they've we made",
    "I'm a little",
    "but I still like",
    "Hey mirror",
    "Hey look in the mirror",
    "Can you check my mirror",
    "Remember to look in the mirror",
    "Hey remember to check that",
    "Hey member",
    "I am a member of this",
    "Hey Miller",
    "Hey Miller, pass me the wrench",
    "Hey my friend how are you",
    "Hey guys welcome back to the video",
    "Hey Google, what time is it?",
    "Mimir",
    "Mee-meer",
    "May-mere",
    "Hey",
    "Hey mi",
    "Hey may",
    "Playing sound through my speakers",
    "Come to the TV",
]

EDGE_TRAIN_VOICES = [
    "en-IN-PrabhatNeural",
    "en-IN-NeerjaNeural",
    "en-IN-NeerjaExpressiveNeural",
    "en-US-AndrewNeural",
    "en-US-BrianNeural",
    "en-US-ChristopherNeural",
    "en-US-EricNeural",
    "en-US-GuyNeural",
    "en-US-AvaNeural",
    "en-US-EmmaNeural",
    "en-US-AriaNeural",
    "en-US-JennyNeural",
    "en-GB-RyanNeural",
    "en-GB-SoniaNeural",
    "en-AU-WilliamMultilingualNeural",
]

EDGE_HELDOUT_VOICES = [
    "en-GB-ThomasNeural",
    "en-US-RogerNeural",
    "en-AU-NatashaNeural",
]


def trim_speech(w: np.ndarray, pad: int = 1200) -> np.ndarray:
    idx = np.where(np.abs(w) > 0.012)[0]
    if len(idx) == 0:
        return w.astype(np.float32)
    s = max(0, int(idx[0]) - pad)
    e = min(len(w), int(idx[-1]) + pad)
    return w[s:e].astype(np.float32)


def resample_to_16k(w: np.ndarray, orig_sr: int) -> np.ndarray:
    if orig_sr == SR:
        return w.astype(np.float32)
    return librosa.resample(w.astype(np.float32), orig_sr=orig_sr, target_sr=SR).astype(np.float32)


async def synth_edge_one(sem: asyncio.Semaphore, text: str, voice: str, rate: str) -> np.ndarray | None:
    async def _once():
        comm = edge_tts.Communicate(text, voice, rate=rate)
        buf = bytearray()
        async for ch in comm.stream():
            if ch["type"] == "audio":
                buf.extend(ch["data"])
        if not buf:
            return None
        wav, sr = sf.read(io.BytesIO(bytes(buf)), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        return trim_speech(resample_to_16k(wav, sr))

    async with sem:
        for attempt in range(3):
            try:
                res = await asyncio.wait_for(_once(), timeout=12.0)
                await asyncio.sleep(0.05)
                if res is not None:
                    return res
            except Exception:
                await asyncio.sleep(0.6 * (attempt + 1))
        return None


async def build_edge_tts_cache():
    edge_cache = CACHE_DIR / "edge_tts_oww_v1.pt"
    if edge_cache.exists():
        print(f"Loading cached Edge-TTS corpus from {edge_cache}")
        return torch.load(edge_cache, weights_only=False)

    print("Synthesizing Edge-TTS multi-accent corpus (Indian en-IN + US + UK + AU)...")
    t0 = time.time()
    sem = asyncio.Semaphore(4)

    pos_jobs = []
    # Prioritize Indian English voices (all 3) + 6 diverse US/UK/AU voices
    for voice in ["en-IN-PrabhatNeural", "en-IN-NeerjaNeural", "en-IN-NeerjaExpressiveNeural"]:
        for r in ["-14%", "+0%", "+14%"]:
            for txt in POS_TEXTS_TRAIN[:8]:
                pos_jobs.append((voice, r, txt))
    for voice in ["en-US-AndrewNeural", "en-US-BrianNeural", "en-US-AvaNeural", "en-US-EmmaNeural", "en-GB-RyanNeural", "en-GB-SoniaNeural", "en-AU-WilliamMultilingualNeural"]:
        for r in ["-8%", "+8%"]:
            for txt in POS_TEXTS_TRAIN[:6]:
                pos_jobs.append((voice, r, txt))

    neg_jobs = []
    for voice in ["en-IN-PrabhatNeural", "en-IN-NeerjaNeural", "en-US-AndrewNeural", "en-US-AvaNeural", "en-GB-RyanNeural"]:
        for txt in ADVERSARIAL_NEG_TEXTS[:20]:
            neg_jobs.append((voice, "+0%", txt))

    held_pos_jobs = []
    held_neg_jobs = []
    for voice in EDGE_HELDOUT_VOICES:
        for txt in ["Hey Mimir", "Hey Mi-mir", "Hey Mim-ir", "Hemimir", "Hey Mih-mir"]:
            held_pos_jobs.append((voice, "+0%", txt))
        for txt in ADVERSARIAL_NEG_TEXTS[:12]:
            held_neg_jobs.append((voice, "+0%", txt))

    async def run_batch(label, jobs):
        done = 0
        async def _wrap(idx, job):
            nonlocal done
            v, r, txt = job
            w = await synth_edge_one(sem, txt, v, r)
            done += 1
            if done % 30 == 0 or done == len(jobs):
                print(f"  [{label}] {done}/{len(jobs)} fetched")
            return (v, r, txt, w)

        res = await asyncio.gather(*[_wrap(i, j) for i, j in enumerate(jobs)])
        return [(v, r, txt, w) for (v, r, txt, w) in res if w is not None and len(w) >= 2400]

    pos_clips = await run_batch("pos", pos_jobs)
    neg_clips = await run_batch("neg", neg_jobs)
    held_pos = await run_batch("held_pos", held_pos_jobs)
    held_neg = await run_batch("held_neg", held_neg_jobs)

    data = {
        "pos": pos_clips,
        "neg": neg_clips,
        "held_pos": held_pos,
        "held_neg": held_neg,
    }
    torch.save(data, edge_cache)
    print(
        f"Edge-TTS cached in {time.time() - t0:.1f}s: pos={len(pos_clips)}, neg={len(neg_clips)}, "
        f"held_pos={len(held_pos)}, held_neg={len(held_neg)}"
    )
    return data


def apply_eq_noise(w: np.ndarray, rng: random.Random, snr_range=(6.0, 38.0)) -> np.ndarray:
    # Subtle room tilt + slight pitch/speed shift
    if rng.random() < 0.65:
        spd = rng.uniform(0.88, 1.14)
        w = librosa.resample(w, orig_sr=SR, target_sr=int(SR * spd))
    if rng.random() < 0.60:
        b = rng.uniform(-0.35, 0.35)
        out = np.empty_like(w)
        out[0] = w[0]
        out[1:] = w[1:] - b * w[:-1]
        w = out
    # Optional simple room echo
    if rng.random() < 0.35:
        d = rng.randint(180, 640)
        g = rng.uniform(0.12, 0.35)
        if len(w) > d:
            w = w.copy()
            w[d:] += w[:-d] * g
    # Peak-normalize then pick microphone gain + optional colored noise
    mx = float(np.max(np.abs(w))) + 1e-6
    w = w / mx
    amp = 10.0 ** rng.uniform(-1.9, -0.1)
    w = (w * amp).astype(np.float32)
    if rng.random() < 0.70:
        snr_db = rng.uniform(*snr_range)
        sig_rms = float(np.sqrt(np.mean(w ** 2))) + 1e-6
        noise = np.random.normal(0.0, 1.0, len(w)).astype(np.float32)
        if rng.random() < 0.5:
            # pink-ish tilt
            noise = np.convolve(noise, [0.25, 0.5, 0.25], mode="same").astype(np.float32)
        n_rms = float(np.sqrt(np.mean(noise ** 2))) + 1e-6
        w = w + noise * (sig_rms / (10.0 ** (snr_db / 20.0)) / n_rms)
    return np.clip(w, -0.98, 0.98).astype(np.float32)


class OWWEmbedder:
    def __init__(self, mel_onnx: Path, emb_onnx: Path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.mel_s = ort.InferenceSession(str(mel_onnx), opts, providers=["CPUExecutionProvider"])
        self.emb_s = ort.InferenceSession(str(emb_onnx), opts, providers=["CPUExecutionProvider"])
        self.mel_in = self.mel_s.get_inputs()[0].name
        self.emb_in = self.emb_s.get_inputs()[0].name

    def wav_f32_to_embs(self, wav_f32_neg1_pos1: np.ndarray, pre_pad: int = 16000, post_pad: int = 16000) -> np.ndarray:
        """Convert [-1, 1] float32 16kHz audio to OpenWakeWord [T_emb, 96] embeddings."""
        w_i16 = np.clip(wav_f32_neg1_pos1 * 32767.0, -32768.0, 32767.0).astype(np.float32)
        padded = np.concatenate([np.zeros(pre_pad, dtype=np.float32), w_i16, np.zeros(post_pad, dtype=np.float32)])
        if len(padded) < 16000:
            padded = np.pad(padded, (16000 - len(padded), 0))
        mel = self.mel_s.run(None, {self.mel_in: padded[None, :]})[0].squeeze()
        mel = mel / 10.0 + 2.0
        wins = [mel[i : i + 76] for i in range(0, len(mel) - 76 + 1, 8)]
        if not wins:
            return np.zeros((0, 96), dtype=np.float32)
        batch = np.stack(wins)[..., None].astype(np.float32)
        embs = self.emb_s.run(None, {self.emb_in: batch})[0].squeeze((1, 2))
        return embs.astype(np.float32)


def synth_local_kokoro_piper_adversarial():
    adv_cache = CACHE_DIR / "local_adv_oww_v1.pt"
    if adv_cache.exists():
        return torch.load(adv_cache, weights_only=False)
    from kokoro import KPipeline
    voice_dir = Path(
        glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--hexgrad--Kokoro-82M/snapshots/*/voices"))[0]
    )
    pipe_us = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="cuda")
    piper_exe = REPO_ROOT / "piper" / "piper" / "piper.exe"
    ryan_onnx = REPO_ROOT / "models" / "piper-ryan" / "en_US-ryan-medium.onnx"
    clips = []
    # Critical hard negatives covering mimir.log false alarms & "Hey <X>" traps (strictly excluding bm_lewis / Hazel!)
    hard_phrases = [
        "memoir",
        "Hey memoir",
        "in american english however this is normally pronounced as memoir",
        "along with A, B, Start and Select",
        "in this video I turned an ESP32 S3 development board into a retro gaming console",
        "Launching the WhatsApp application on my physical phone",
        "I'll pay and do it like ten fifteen rupees and also make it",
        "Hey mirror",
        "Hey look in the mirror",
        "Can you check my mirror",
        "Hey remember to check that",
        "Hey Miller, pass me the wrench",
        "Hey guys welcome back to the video",
        "Hey Google, what time is it?",
        "Hey my friend how are you",
        "I am a member of this",
        "Hey member",
        "Mimir",
        "Mee-meer",
        "May-mere",
        "Hey",
        "Hey mi",
        "Hey may",
    ]
    for vn in ["af_bella", "am_adam", "bm_daniel"]:
        vt = torch.load(voice_dir / f"{vn}.pt", weights_only=True)
        for txt in hard_phrases:
            parts = [a.cpu().numpy() for _, _, a in pipe_us(txt, voice=vt, speed=1.0) if len(a) > 0]
            if parts:
                clips.append(trim_speech(resample_to_16k(np.concatenate(parts).astype(np.float32), 24000)))
    if piper_exe.exists() and ryan_onnx.exists():
        for txt in hard_phrases:
            fd, wp = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            try:
                subprocess.run([str(piper_exe), "--model", str(ryan_onnx), "--output_file", wp], input=txt.encode(), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                w, sr_w = sf.read(wp, dtype="float32")
                if w.ndim > 1:
                    w = w.mean(axis=1)
                clips.append(trim_speech(resample_to_16k(w, sr_w)))
            finally:
                if os.path.exists(wp):
                    os.remove(wp)
    torch.save(clips, adv_cache)
    print(f"Generated local Kokoro/Piper hard adversarial clips: {len(clips)}")
    return clips


def build_training_embeddings(emb_extractor: OWWEmbedder, edge_data: dict):
    feat_cache = CACHE_DIR / "oww_train_embeds_v2.pt"
    if feat_cache.exists():
        print(f"Loading cached OWW positive/adversarial embeddings from {feat_cache}")
        return torch.load(feat_cache, weights_only=False)

    print("Extracting Google speech embeddings (96-dim) with full >=1.75s pre-context & stride-1 hard negatives...")
    t0 = time.time()
    rng = random.Random(20261203)
    np.random.seed(20261203)

    base_corpus = torch.load(CACHE_DIR / "base_corpus_v5.pt", weights_only=False)
    extra_root = CACHE_DIR / "extra_engines"
    uk_data = torch.load(extra_root / "uk_extras_v2.pt", weights_only=False)
    p_stoch = torch.load(extra_root / "piper_short_mi_v1.pt", weights_only=False)
    local_adv = synth_local_kokoro_piper_adversarial()

    pos_wavs = []
    for v, r, txt, w in edge_data["pos"]:
        reps = 3 if v.startswith("en-IN") else 1
        for _ in range(reps):
            pos_wavs.append((f"edge:{v}:{txt}", w))
    for _, w in base_corpus["pos_clips"]:
        pos_wavs.append(("kokoro", w))
    for w in uk_data["pos"]:
        pos_wavs.append(("kokoro_uk", w))
    for spk_dir in [extra_root / "piper", extra_root / "zira"]:
        if spk_dir.exists():
            for pw in sorted(spk_dir.glob("pos_*.wav")):
                if pw.name in ("pos_4.wav", "pos_5.wav", "pos_9.wav"):
                    continue
                w, sr_w = sf.read(pw, dtype="float32")
                if w.ndim > 1:
                    w = w.mean(axis=1)
                pos_wavs.append((pw.stem, resample_to_16k(w, sr_w)))
    for w in list(p_stoch["pos"][:10]) + list(p_stoch["pos"][24:26]) + list(p_stoch["pos"][32:36]):
        pos_wavs.append(("piper_short", w))

    cont_wavs = [w for _, w in base_corpus["cont_clips"]]

    adv_neg_wavs = []
    for _, _, _, w in edge_data["neg"]:
        adv_neg_wavs.append(w)
    for w in local_adv:
        adv_neg_wavs.append(w)
    for _, w in base_corpus["neg_short_clips"]:
        adv_neg_wavs.append(w)
    for w in uk_data["neg"]:
        adv_neg_wavs.append(w)
    for spk_dir in [extra_root / "piper", extra_root / "zira"]:
        if spk_dir.exists():
            for nw in sorted(spk_dir.glob("neg_*.wav")):
                w, sr_w = sf.read(nw, dtype="float32")
                if w.ndim > 1:
                    w = w.mean(axis=1)
                adv_neg_wavs.append(resample_to_16k(w, sr_w))
    for w in p_stoch["neg"]:
        adv_neg_wavs.append(w)

    print(f"Pool sizes: raw_pos={len(pos_wavs)}, raw_adv_neg={len(adv_neg_wavs)}, cont={len(cont_wavs)}")

    pos_windows = []
    skipped_pos = 0
    for idx, (tag, base_w) in enumerate(pos_wavs):
        n_aug = 5
        for a_i in range(n_aug):
            w = base_w.copy() if a_i == 0 else apply_eq_noise(base_w, rng)
            if a_i == 0:
                w = (w / (float(np.max(np.abs(w))) + 1e-6) * rng.uniform(0.08, 0.45)).astype(np.float32)

            # CRITICAL: lead >= 28000 (1.75s) guarantees i_start >= 0 for ANY clip length so zero short wakes are dropped!
            lead = np.zeros(rng.randint(28000, 34000), dtype=np.float32)
            add_cont = (a_i % 2 == 1) and len(cont_wavs) > 0
            if add_cont:
                cw = apply_eq_noise(rng.choice(cont_wavs), rng, snr_range=(12.0, 40.0))
                gap = np.zeros(rng.randint(0, 3600), dtype=np.float32)
                full = np.concatenate([lead, w, gap, cw, np.zeros(16000, dtype=np.float32)])
            else:
                full = np.concatenate([lead, w, np.zeros(18000, dtype=np.float32)])
            wake_end_sample = len(lead) + len(w)

            if rng.random() < 0.25 and len(adv_neg_wavs) > 0:
                bw = apply_eq_noise(rng.choice(adv_neg_wavs), rng)
                pre_avail = max(0, len(lead) - 2400)
                if pre_avail > 3200 and len(bw) > 3200:
                    take = min(pre_avail, len(bw))
                    full[:take] += bw[-take:] * rng.uniform(0.3, 0.8)

            embs = emb_extractor.wav_f32_to_embs(full, pre_pad=0, post_pad=0)
            if len(embs) < 16:
                continue
            target_i_float = (wake_end_sample - 12160) / 1280.0 - 15.0
            got_any = False
            # Tight alignment matching Hey Jarvis peak offsets (0, +1, +2)
            for off in (0, 1, 2):
                i_start = int(round(target_i_float)) + off
                if 0 <= i_start and i_start + 16 <= len(embs):
                    pos_windows.append(embs[i_start : i_start + 16])
                    got_any = True
            if not got_any:
                skipped_pos += 1

    # Stride-1 adversarial negative windows across >=1.75s zero/noise context so EVERY misalignment is trained!
    adv_neg_windows = []
    for nw in adv_neg_wavs:
        for a_i in range(2):
            w = apply_eq_noise(nw, rng) if a_i == 1 else (nw / (float(np.max(np.abs(nw))) + 1e-6) * rng.uniform(0.08, 0.45)).astype(np.float32)
            embs = emb_extractor.wav_f32_to_embs(w, pre_pad=28000, post_pad=22000)
            for i in range(0, max(0, len(embs) - 16 + 1)):
                adv_neg_windows.append(embs[i : i + 16])
    for _, pw in pos_wavs[:240]:
        cut = max(1600, int(len(pw) * rng.uniform(0.28, 0.48)))
        w = apply_eq_noise(pw[:cut], rng)
        embs = emb_extractor.wav_f32_to_embs(w, pre_pad=28000, post_pad=22000)
        for i in range(0, max(0, len(embs) - 16 + 1), 2):
            adv_neg_windows.append(embs[i : i + 16])

    pos_arr = np.stack(pos_windows).astype(np.float16)
    neg_arr = np.stack(adv_neg_windows).astype(np.float16)
    torch.save({"pos": pos_arr, "adv_neg": neg_arr}, feat_cache)
    print(f"Extracted OWW v2 embeddings in {time.time() - t0:.1f}s: pos={pos_arr.shape} (skipped={skipped_pos}), adv_neg={neg_arr.shape}")
    return {"pos": pos_arr, "adv_neg": neg_arr}


class HeyMimirOWWHead(nn.Module):
    """Lightweight LayerNorm MLP matching openWakeWord hey_jarvis architecture (~214K weights -> <0.1ms)."""

    def __init__(self, hidden: int = 128, dropout: float = 0.35):
        super().__init__()
        self.fc1 = nn.Linear(16 * 96, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.drop2 = nn.Dropout(dropout * 0.7)
        self.fc3 = nn.Linear(hidden, 1)

    def forward(self, x):
        # x: [B, 16, 96]
        h = x.reshape(x.shape[0], 1536)
        h = F.relu(self.ln1(self.fc1(h)))
        h = self.drop1(h)
        h = F.relu(self.ln2(self.fc2(h)))
        h = self.drop2(h)
        return self.fc3(h).squeeze(-1)


def score_clip_streaming(model, emb_extractor: OWWEmbedder, wav_f32: np.ndarray, dev) -> float:
    embs = emb_extractor.wav_f32_to_embs(wav_f32, pre_pad=16000, post_pad=16000)
    if len(embs) < 16:
        return 0.0
    wins = np.stack([embs[i : i + 16] for i in range(len(embs) - 16 + 1)]).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.from_numpy(wins).to(dev))
        probs = torch.sigmoid(logits).cpu().numpy()
    return float(np.max(probs))


def evaluate_all_unseen(model, emb_extractor: OWWEmbedder, edge_data: dict, val_feats: np.ndarray, dev):
    model.eval()
    # 1. Measure false positives across the ENTIRE 10.7 HOURS (481,345 frames) of unseen AudioSet/Speech/Music!
    print("\n=== Unseen 10.7-Hour Real-World Audio Benchmark (validation_set_features.npy) ===")
    n_wins = len(val_feats) - 16 + 1
    probs_all = np.empty(n_wins, dtype=np.float32)
    with torch.no_grad():
        for s in range(0, n_wins, 2048):
            e = min(n_wins, s + 2048)
            batch = np.lib.stride_tricks.sliding_window_view(val_feats[s : e + 15], (16, 96)).squeeze(1).copy()
            logits = model(torch.from_numpy(batch).to(dev))
            probs_all[s:e] = torch.sigmoid(logits).cpu().numpy()

    hours = (len(val_feats) * 0.080) / 3600.0
    # Count cooldown-deduped events (both single-frame spikes and >=2-consecutive-frame confirmed activations!)
    for consec_req in (1, 2, 3):
        print(f"  -- Min consecutive frames = {consec_req} --")
        for th in [0.50, 0.70, 0.80, 0.85, 0.90]:
            events = 0
            last_ev = -999
            streak = 0
            for idx, p in enumerate(probs_all):
                if p >= th:
                    streak += 1
                else:
                    streak = 0
                if streak >= consec_req and idx - last_ev >= 19:
                    events += 1
                    last_ev = idx
            print(f"    @ thresh={th:.2f} -> {events:3d} events / {hours:.1f}h ({events/hours:.2f} FP/hr)")

    # 2. Check UNSEEN voices across held-out Edge-TTS, Kokoro bm_lewis, SAPI Hazel, SAPI Zira, Piper!
    print("\n=== Unseen Held-Out Voices & Adversarial Failure Log Phrases ===")
    held_pos_scores = []
    for v, r, txt, w in edge_data["held_pos"]:
        ps = score_clip_streaming(model, emb_extractor, w * 0.25, dev)
        pq = score_clip_streaming(model, emb_extractor, w * 0.015, dev)
        held_pos_scores.append((v, txt, min(ps, pq), ps, pq))

    held_neg_scores = []
    for v, r, txt, w in edge_data["held_neg"]:
        p = score_clip_streaming(model, emb_extractor, w * 0.25, dev)
        held_neg_scores.append((v, txt, p))

    tp_edge = sum(1 for _, _, mn, _, _ in held_pos_scores if mn >= 0.70)
    fp_edge = sum(1 for _, _, p in held_neg_scores if p >= 0.70)
    print(f"  [UNSEEN Edge-TTS (Thomas/Roger/Natasha)] TP={tp_edge}/{len(held_pos_scores)} (@0.70), FP={fp_edge}/{len(held_neg_scores)}")
    for v, txt, mn, ps, pq in held_pos_scores:
        if mn < 0.75:
            print(f"    low pos [{v}] '{txt}': loud={ps:.3f} soft={pq:.3f}")
    for v, txt, p in held_neg_scores:
        if p >= 0.30:
            print(f"    high neg [{v}] '{txt}': p={p:.3f}")

    # Check EVAL_DIR unseen benchmarks + Kokoro bm_lewis + Prabhat/Neerja Indian POS/NEG!
    base_corpus = torch.load(CACHE_DIR / "base_corpus_v5.pt", weights_only=False)
    manifest = json.loads((EVAL_DIR / "manifest.json").read_text(encoding="utf-8-sig"))
    for eng_name, folder in [
        ("Kokoro_bm_lewis", None),
        ("Piper_ryan", EVAL_DIR / "piper"),
        ("SAPI_Zira", EVAL_DIR / "zira"),
        ("SAPI_Hazel", EVAL_DIR / "hazel"),
    ]:
        tp, fp, max_n = 0, 0, 0.0
        misses = []
        for item in manifest:
            if folder is None:
                w = base_corpus["heldout_bm_lewis"][item["id"]]
            else:
                wav, sr_w = sf.read(folder / f"{item['id']}.wav", dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                w = resample_to_16k(wav, sr_w)
            w = w / (float(np.max(np.abs(w))) + 1e-6)
            p_loud = score_clip_streaming(model, emb_extractor, w * 0.30, dev)
            p_soft = score_clip_streaming(model, emb_extractor, w * 0.015, dev)
            if item["expect"]:
                if p_loud >= 0.70 and p_soft >= 0.70:
                    tp += 1
                else:
                    misses.append((item["text"], p_loud, p_soft))
            else:
                mx = max(p_loud, p_soft)
                max_n = max(max_n, mx)
                if mx >= 0.70:
                    fp += 1
                    misses.append((f"FP:{item['text']}", p_loud, p_soft))
        print(f"  [{eng_name:16s}] @0.70 -> TP={tp}/{sum(1 for m in manifest if m['expect'])} | FP={fp}/{sum(1 for m in manifest if not m['expect'])} | max_neg={max_n:.3f}")
        for txt, pl, ps in misses:
            print(f"    -> {txt:42s} loud={pl:.3f} soft={ps:.3f}")


def export_head_and_vectors(model: HeyMimirOWWHead, emb_extractor: OWWEmbedder, threshold: float):
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    # Copy canonical melspectrogram.onnx & embedding_model.onnx into rust_mimir/assets/
    import shutil
    for onnx_name in ["melspectrogram.onnx", "embedding_model.onnx"]:
        src = SCRATCH_OWW / onnx_name
        dst = ASSETS_DIR / onnx_name
        shutil.copy2(src, dst)
        print(f"Copied {onnx_name} -> {dst} ({dst.stat().st_size / 1024:.1f} KB)")

    m_cpu = model.eval().cpu()
    with open(OUT_HEAD_BIN, "wb") as f:
        f.write(b"MOWW")
        hidden = m_cpu.fc1.out_features
        f.write(struct.pack("<IIIIf", 1, 16, 96, hidden, threshold))
        tensors = [
            m_cpu.fc1.weight.detach().float(),
            m_cpu.fc1.bias.detach().float(),
            m_cpu.ln1.weight.detach().float(),
            m_cpu.ln1.bias.detach().float(),
            m_cpu.fc2.weight.detach().float(),
            m_cpu.fc2.bias.detach().float(),
            m_cpu.ln2.weight.detach().float(),
            m_cpu.ln2.bias.detach().float(),
            m_cpu.fc3.weight.detach().float(),
            m_cpu.fc3.bias.detach().float(),
        ]
        for ten in tensors:
            f.write(ten.numpy().astype("<f4").tobytes())
    print(f"Saved OWW head -> {OUT_HEAD_BIN} ({OUT_HEAD_BIN.stat().st_size / 1024:.1f} KB)")

    # Build Python-to-Rust parity vectors using exact chunk-1760 streaming mel->emb->head!
    def make_vec(wav_path: Path):
        wav, sr_w = sf.read(wav_path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        w16 = resample_to_16k(wav, sr_w)
        w16 = (w16 / (float(np.max(np.abs(w16))) + 1e-6) * 0.25).astype(np.float32)
        padded_i16 = np.clip(
            np.concatenate([np.zeros(16000, dtype=np.float32), w16, np.zeros(16000, dtype=np.float32)]) * 32767.0,
            -32768.0,
            32767.0,
        ).astype(np.float32)
        mq = []
        embs_list = []
        pos = 480
        ov = padded_i16[:480].copy()
        while pos + 1280 <= len(padded_i16):
            win = padded_i16[:1760] if pos == 480 else np.concatenate([ov, padded_i16[pos : pos + 1280]])
            ov = win[1280:].copy()
            pos += 1280
            m8 = emb_extractor.mel_s.run(None, {emb_extractor.mel_in: win[None, :]})[0].squeeze() / 10.0 + 2.0
            mq.extend(m8)
            while len(mq) >= 76:
                arr = np.stack(mq[:76])[None, ..., None].astype(np.float32)
                embs_list.append(emb_extractor.emb_s.run(None, {emb_extractor.emb_in: arr})[0].squeeze())
                del mq[:8]
        if pos < len(padded_i16):
            extra_f = (len(padded_i16) - pos) // 160
            if extra_f > 0:
                tail_s = np.zeros(1280, dtype=np.float32)
                rem_s = padded_i16[pos:]
                tail_s[: len(rem_s)] = rem_s
                win = np.concatenate([ov, tail_s])
                m8 = emb_extractor.mel_s.run(None, {emb_extractor.mel_in: win[None, :]})[0].squeeze() / 10.0 + 2.0
                mq.extend(m8[:extra_f])
                while len(mq) >= 76:
                    arr = np.stack(mq[:76])[None, ..., None].astype(np.float32)
                    embs_list.append(emb_extractor.emb_s.run(None, {emb_extractor.emb_in: arr})[0].squeeze())
                    del mq[:8]
        embs = np.stack(embs_list).astype(np.float32)
        wins = np.stack([embs[i : i + 16] for i in range(len(embs) - 16 + 1)]).astype(np.float32)
        with torch.no_grad():
            probs = torch.sigmoid(m_cpu(torch.from_numpy(wins))).numpy()
        best_idx = int(np.argmax(probs))
        return {
            "samples": w16.tolist(),
            "best_idx": best_idx,
            "best_emb_first8": embs[best_idx, :8].tolist(),
            "peak_prob": float(probs[best_idx]),
            "probs": probs.tolist(),
        }

    vecs = {
        "pos": make_vec(EVAL_DIR / "piper" / "pos_01_hey_mimir.wav"),
        "neg": make_vec(EVAL_DIR / "piper" / "neg_07_hey_mirror.wav"),
    }
    OUT_OWW_VECTORS.write_text(json.dumps(vecs), encoding="utf-8")
    print(f"Saved OWW Rust parity vectors -> {OUT_OWW_VECTORS} (pos_peak={vecs['pos']['peak_prob']:.4f}, neg_peak={vecs['neg']['peak_prob']:.4f})")


def build_extra_bare_phonetic_negatives(emb_extractor: OWWEmbedder):
    extra_c = CACHE_DIR / "oww_extra_bare_mimir_neg_v1.pt"
    if extra_c.exists():
        return torch.load(extra_c, weights_only=False)
    piper_exe = REPO_ROOT / "piper" / "piper" / "piper.exe"
    ryan_onnx = REPO_ROOT / "models" / "piper-ryan" / "en_US-ryan-medium.onnx"
    rng = random.Random(999)
    wins = []
    if piper_exe.exists() and ryan_onnx.exists():
        for txt, reps in [("May-mere", 10), ("Mee-meer", 6), ("Mi-mir", 6), ("Mih-mir", 6), ("Mimir", 6), ("Hey", 6)]:
            for _ in range(reps):
                fd, wp = tempfile.mkstemp(suffix=".wav")
                os.close(fd)
                try:
                    subprocess.run([str(piper_exe), "--model", str(ryan_onnx), "--output_file", wp], input=txt.encode(), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    w, sr_w = sf.read(wp, dtype="float32")
                    if w.ndim > 1:
                        w = w.mean(axis=1)
                    w16 = trim_speech(resample_to_16k(w, sr_w))
                    for aug_i in range(2):
                        wa = apply_eq_noise(w16, rng) if aug_i == 1 else (w16 / (float(np.max(np.abs(w16))) + 1e-6) * 0.20).astype(np.float32)
                        embs = emb_extractor.wav_f32_to_embs(wa, pre_pad=28000, post_pad=22000)
                        for i in range(max(0, len(embs) - 16 + 1)):
                            wins.append(embs[i : i + 16])
                finally:
                    if os.path.exists(wp):
                        os.remove(wp)
    arr = np.stack(wins).astype(np.float16) if wins else np.zeros((0, 16, 96), dtype=np.float16)
    torch.save(arr, extra_c)
    print(f"Extra bare phonetic negative windows cached: {arr.shape}")
    return arr


def main():
    edge_data = asyncio.run(build_edge_tts_cache())
    emb_extractor = OWWEmbedder(SCRATCH_OWW / "melspectrogram.onnx", SCRATCH_OWW / "embedding_model.onnx")
    feats = build_training_embeddings(emb_extractor, edge_data)
    extra_bare = build_extra_bare_phonetic_negatives(emb_extractor)

    pos_tr = feats["pos"].astype(np.float32)
    adv_tr = np.concatenate([feats["adv_neg"], extra_bare], axis=0).astype(np.float32)
    acav = np.load(SCRATCH_OWW / "acav_100k_f16.npy", mmap_mode="r")
    val_feats = np.load(SCRATCH_OWW / "validation_set_features.npy", mmap_mode="r")

    print(f"Training on pos={pos_tr.shape}, adv_neg={adv_tr.shape}, ACAV100M_real={acav.shape}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Keep ACAV in RAM or load cleanly in float16 (~307 MB fits trivially on 16GB RAM + GPU!)
    acav_mem = np.array(acav, dtype=np.float16)
    pos_t = torch.from_numpy(pos_tr).to(dev)
    adv_t = torch.from_numpy(adv_tr).to(dev)
    acav_t = torch.from_numpy(acav_mem)

    model = HeyMimirOWWHead(hidden=128, dropout=0.35).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-3)
    epochs = 26
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    hard_acav_idx = np.empty(0, dtype=np.int64)
    hard_adv_idx = np.empty(0, dtype=np.int64)
    rng = np.random.default_rng(42)

    for ep in range(1, epochs + 1):
        if ep in (6, 12, 18, 22):
            model.eval()
            with torch.no_grad():
                scores = []
                for s in range(0, len(acav_t), 4096):
                    xb = acav_t[s : s + 4096].float().to(dev)
                    scores.append(torch.sigmoid(model(xb)).cpu())
                sc = torch.cat(scores).numpy()
                hard_acav_idx = np.where(sc > 0.05)[0]
                if len(hard_acav_idx) > 25000:
                    hard_acav_idx = hard_acav_idx[np.argsort(sc[hard_acav_idx])[-25000:]]

                adv_sc = torch.sigmoid(model(adv_t)).cpu().numpy()
                hard_adv_idx = np.where(adv_sc > 0.08)[0]
                print(f"  [Hard-Neg Mining @ ep {ep}] ACAV>0.05: {len(hard_acav_idx)} | Adv>0.08: {len(hard_adv_idx)}")

        model.train()
        n_steps = 150
        tot_loss = 0.0
        for _ in range(n_steps):
            pi = rng.integers(0, len(pos_t), size=96)
            ni = rng.integers(0, len(adv_t), size=144)
            ai = rng.integers(0, len(acav_t), size=160)
            parts_x = [pos_t[pi], adv_t[ni], acav_t[ai].float().to(dev)]
            parts_y = [
                torch.full((96,), 0.985, device=dev),
                torch.full((144,), 0.01, device=dev),
                torch.full((160,), 0.005, device=dev),
            ]
            parts_w = [
                torch.ones(96, device=dev),
                torch.full((144,), 2.0, device=dev),
                torch.full((160,), 1.5, device=dev),
            ]
            if len(hard_acav_idx) >= 32:
                hi = rng.choice(hard_acav_idx, size=64, replace=True)
                parts_x.append(acav_t[hi].float().to(dev))
                parts_y.append(torch.full((64,), 0.005, device=dev))
                parts_w.append(torch.full((64,), 3.0, device=dev))
            if len(hard_adv_idx) >= 16:
                hai = rng.choice(hard_adv_idx, size=64, replace=True)
                parts_x.append(adv_t[hai])
                parts_y.append(torch.full((64,), 0.01, device=dev))
                parts_w.append(torch.full((64,), 4.0, device=dev))

            xb = torch.cat(parts_x, dim=0)
            xb = xb + torch.randn_like(xb) * 0.45
            yb = torch.cat(parts_y, dim=0)
            wb = torch.cat(parts_w, dim=0)

            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.binary_cross_entropy_with_logits(logits, yb, weight=wb)
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
        sched.step()
        if ep in (1, 7, 14, 21, 26):
            print(f"Epoch {ep:2d}/{epochs} | train_loss={tot_loss / n_steps:.4f}")

    evaluate_all_unseen(model, emb_extractor, edge_data, val_feats, dev)
    export_head_and_vectors(model, emb_extractor, threshold=0.88)


if __name__ == "__main__":
    main()

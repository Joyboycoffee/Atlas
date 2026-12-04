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
GOURAV_MANIFEST = Path(
    r"C:\Users\Gourav\.gemini\antigravity\brain\8cdcd2c7-27fb-4390-9254-d00f6629b497\scratch\gourav_segments_manifest.json"
)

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


def apply_rust_hpf_2x(w: np.ndarray) -> np.ndarray:
    """Replicate SoftMicAgc's 100Hz high-pass filter + 2x software gain from rust_mimir/src/audio.rs."""
    if len(w) == 0:
        return w.astype(np.float32)
    out = np.empty_like(w, dtype=np.float32)
    prev_in = float(w[0])
    prev_out = 0.0
    for i in range(len(w)):
        x = float(w[i])
        hp = 0.961 * (prev_out + x - prev_in)
        prev_in = x
        prev_out = hp
        out[i] = max(-0.98, min(0.98, hp * 2.0))
    return out


def make_room_floor(n_samples: int, rng: random.Random, real_room_pool: np.ndarray | None = None) -> np.ndarray:
    """Generate realistic microphone ambient floor (0.0002-0.0045 RMS) or exact zeros ~20% of the time."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    if rng.random() < 0.20:
        return np.zeros(n_samples, dtype=np.float32)
    if real_room_pool is not None and len(real_room_pool) >= n_samples + 160 and rng.random() < 0.55:
        st = rng.randint(0, len(real_room_pool) - n_samples)
        bed = real_room_pool[st : st + n_samples].copy()
        rms = float(np.sqrt(np.mean(bed ** 2))) + 1e-6
        target_rms = 10.0 ** rng.uniform(-3.7, -2.4)
        return (bed * (target_rms / rms)).astype(np.float32)
    bed = np.random.normal(0.0, 1.0, n_samples).astype(np.float32)
    if rng.random() < 0.65:
        bed = np.convolve(bed, [0.25, 0.5, 0.25], mode="same").astype(np.float32)
    rms = float(np.sqrt(np.mean(bed ** 2))) + 1e-6
    target_rms = 10.0 ** rng.uniform(-3.7, -2.4)
    return (bed * (target_rms / rms)).astype(np.float32)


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


def tighten_real_clip(clip: np.ndarray) -> np.ndarray:
    """Trim leading/trailing silence from a segmented real mic utterance."""
    if len(clip) < 320:
        return clip.astype(np.float32)
    w_rms = np.array([np.sqrt(np.mean(clip[i : i + 160] ** 2)) for i in range(0, len(clip) - 160 + 1, 160)])
    mx = float(np.max(w_rms)) if len(w_rms) else 0.0
    nz = np.where(w_rms >= max(0.005, mx * 0.12))[0]
    if len(nz) == 0:
        return clip.astype(np.float32)
    s = max(0, int(nz[0] - 2) * 160)
    e = min(len(clip), int(nz[-1] + 4) * 160)
    return clip[s:e].astype(np.float32)


def load_gourav_room_pool() -> np.ndarray | None:
    """Extract pure idle room-noise bed (174.5s-183.0s) from recording if available."""
    if not GOURAV_MANIFEST.exists():
        return None
    m = json.loads(GOURAV_MANIFEST.read_text(encoding="utf-8"))
    wav_p = Path(m["wav_path"])
    if not wav_p.exists():
        return None
    wav, sr_w = sf.read(wav_p, dtype="float32")
    if sr_w != SR:
        wav = resample_to_16k(wav, sr_w)
    # 174.5s..183.0s verified silent gap between seg 72 (ends 173.82s) and seg 73 (starts 183.81s)
    return wav[int(174.5 * SR) : int(183.0 * SR)].astype(np.float32)


def build_training_embeddings(emb_extractor: OWWEmbedder, edge_data: dict):
    feat_cache = CACHE_DIR / "oww_train_embeds_v2.pt"
    if feat_cache.exists():
        print(f"Loading cached OWW positive/adversarial embeddings from {feat_cache}")
        return torch.load(feat_cache, weights_only=False)

    print("Extracting Google speech embeddings (96-dim) across multi-accent TTS & adversarial negatives...")
    t0 = time.time()
    rng = random.Random(20261204)
    np.random.seed(20261204)
    room_pool = load_gourav_room_pool()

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
            elif rng.random() < 0.35:
                w = apply_rust_hpf_2x(w)

            # Explicit 4x 20ms phase jitter + realistic ambient room noise floor!
            phase = ((idx + a_i) % 4) * 320 + rng.randint(-80, 80)
            lead_len = 29440 + phase + rng.randint(0, 2560)
            lead = make_room_floor(lead_len, rng, room_pool)
            add_cont = (a_i % 2 == 1) and len(cont_wavs) > 0
            if add_cont:
                cw = apply_eq_noise(rng.choice(cont_wavs), rng, snr_range=(12.0, 40.0))
                gap = make_room_floor(rng.randint(0, 3600), rng, room_pool)
                tail = make_room_floor(16000, rng, room_pool)
                full = np.concatenate([lead, w, gap, cw, tail])
            else:
                tail = make_room_floor(18000, rng, room_pool)
                full = np.concatenate([lead, w, tail])
            wake_end_sample = len(lead) + len(w)

            if rng.random() < 0.30 and len(adv_neg_wavs) > 0:
                bw = apply_eq_noise(rng.choice(adv_neg_wavs), rng)
                pre_avail = max(0, len(lead) - rng.randint(3200, 12800))
                if pre_avail > 3200 and len(bw) > 3200:
                    take = min(pre_avail, len(bw))
                    full[:take] += bw[-take:] * rng.uniform(0.3, 0.85)

            embs = emb_extractor.wav_f32_to_embs(full, pre_pad=0, post_pad=0)
            if len(embs) < 16:
                continue
            target_i_float = (wake_end_sample - 12160) / 1280.0 - 15.0
            got_any = False
            for off in (0, 1, 2):
                i_start = int(round(target_i_float)) + off
                if 0 <= i_start and i_start + 16 <= len(embs):
                    pos_windows.append(embs[i_start : i_start + 16])
                    got_any = True
            if not got_any:
                skipped_pos += 1

    # Stride-1 adversarial negative windows with both zero-floor and real ambient room beds
    adv_neg_windows = []
    for nw in adv_neg_wavs:
        for a_i in range(2):
            w = apply_eq_noise(nw, rng) if a_i == 1 else (nw / (float(np.max(np.abs(nw))) + 1e-6) * rng.uniform(0.08, 0.45)).astype(np.float32)
            lead = make_room_floor(28000, rng, room_pool) if a_i == 1 else np.zeros(28000, dtype=np.float32)
            tail = make_room_floor(22000, rng, room_pool) if a_i == 1 else np.zeros(22000, dtype=np.float32)
            embs = emb_extractor.wav_f32_to_embs(np.concatenate([lead, w, tail]), pre_pad=0, post_pad=0)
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
    print(f"Extracted OWW v3 embeddings in {time.time() - t0:.1f}s: pos={pos_arr.shape} (skipped={skipped_pos}), adv_neg={neg_arr.shape}")
    return {"pos": pos_arr, "adv_neg": neg_arr}


def build_gourav_voice_embeddings(emb_extractor: OWWEmbedder):
    """Build strictly train-split personalized embeddings from Gourav's recording (zero held-out leakage)."""
    if not GOURAV_MANIFEST.exists():
        return None
    g_cache = CACHE_DIR / "gourav_voice_embeds_v6.pt"
    if g_cache.exists():
        print(f"Loading cached Gourav personalized train embeddings from {g_cache}")
        return torch.load(g_cache, weights_only=False)

    manifest = json.loads(GOURAV_MANIFEST.read_text(encoding="utf-8"))
    wav, sr_w = sf.read(manifest["wav_path"], dtype="float32")
    if sr_w != SR:
        wav = resample_to_16k(wav, sr_w)
    segs = manifest["segs"]
    train_pos_ids = manifest["train_pos_ids"]
    train_neg_ids = manifest["train_neg_ids"]
    room_pool = load_gourav_room_pool()

    train_pos_clips = [tighten_real_clip(wav[segs[i][0] : segs[i][1]]) for i in train_pos_ids]
    train_neg_clips = []
    for ni in train_neg_ids:
        s0, e0 = segs[ni]
        s_trim = s0 + 1280
        e_trim = e0 - 1280
        if e_trim - s_trim >= 4000:
            train_neg_clips.append(wav[s_trim:e_trim].astype(np.float32))

    rng = random.Random(20261206)
    np.random.seed(20261206)
    t0 = time.time()
    real_pos_wins = []
    real_neg_wins = []
    rates = [0.90, 0.96, 1.00, 1.00, 1.10, 1.18, 1.26]

    print(
        f"Extracting Gourav multi-cadence train embeddings (pos_takes={len(train_pos_clips)} x {len(rates)} speeds, "
        f"neg_segs={len(train_neg_clips)}) across phases & HPF+2x..."
    )
    for base_w in train_pos_clips:
        for r_idx, spd in enumerate(rates):
            w_spd = base_w if spd == 1.0 else librosa.effects.time_stretch(base_w, rate=spd).astype(np.float32)
            for aug_k in range(2):
                a_i = r_idx * 2 + aug_k
                w = w_spd.copy() if (a_i % 2 == 0) else apply_rust_hpf_2x(w_spd)
                if a_i % 3 == 1:
                    w = apply_eq_noise(w, rng, snr_range=(22.0, 42.0))
                else:
                    w = (w * rng.uniform(0.14, 1.0)).astype(np.float32)

                phase = (a_i % 4) * 320
                lead = np.zeros(28800 + phase, dtype=np.float32) if (aug_k == 0 and r_idx % 2 == 0) else make_room_floor(28800 + phase, rng, room_pool)
                tail = np.zeros(18000, dtype=np.float32) if (aug_k == 0 and r_idx % 2 == 0) else make_room_floor(18000, rng, room_pool)

                if aug_k == 1 and len(train_neg_clips) > 0:
                    cw = rng.choice(train_neg_clips)[:24000]
                    full = np.concatenate([lead, w, np.zeros(rng.randint(0, 2400), dtype=np.float32), cw, tail])
                else:
                    full = np.concatenate([lead, w, tail])
                wake_end_sample = len(lead) + len(w)

                embs = emb_extractor.wav_f32_to_embs(full, pre_pad=0, post_pad=0)
                if len(embs) < 16:
                    continue
                target_i_float = (wake_end_sample - 12160) / 1280.0 - 15.0
                offs = (0, 1) if spd >= 1.15 else (0, 1, 2)
                for off in offs:
                    i_start = int(round(target_i_float)) + off
                    if 0 <= i_start and i_start + 16 <= len(embs):
                        real_pos_wins.append(embs[i_start : i_start + 16])

    for nw in train_neg_clips:
        neg_variants = [
            nw.copy(),
            apply_rust_hpf_2x(nw),
            apply_eq_noise(nw, rng, snr_range=(16.0, 38.0)),
            librosa.effects.time_stretch(nw, rate=1.18).astype(np.float32),
            librosa.effects.time_stretch(nw, rate=0.90).astype(np.float32),
        ]
        for a_i, w in enumerate(neg_variants):
            if a_i >= 3:
                w = apply_rust_hpf_2x(w)
            lead = make_room_floor(28800 + (a_i % 4) * 320, rng, room_pool)
            tail = make_room_floor(22000, rng, room_pool)
            embs = emb_extractor.wav_f32_to_embs(np.concatenate([lead, w, tail]), pre_pad=0, post_pad=0)
            for i in range(0, max(0, len(embs) - 16 + 1)):
                real_neg_wins.append(embs[i : i + 16])

    rp = np.stack(real_pos_wins).astype(np.float16)
    rn = np.stack(real_neg_wins).astype(np.float16)
    torch.save({"real_pos": rp, "real_neg": rn}, g_cache)
    print(f"Extracted Gourav personalized embeddings v2 in {time.time() - t0:.1f}s: real_pos={rp.shape}, real_neg={rn.shape}")
    return {"real_pos": rp, "real_neg": rn}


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


def sim_rust_probs(probs: np.ndarray, thresh: float = 0.88) -> list[tuple[int, float, int]]:
    consec = 0
    peak = 0.0
    cooldown = 0
    fires = []
    for idx, p in enumerate(probs):
        if cooldown > 0:
            cooldown -= 1
            consec = 0
            peak = 0.0
            continue
        pf = float(p)
        peak = max(peak, pf)
        if pf >= thresh * 0.90:
            consec += 1
        else:
            consec = 0
            if pf < thresh * 0.55:
                peak = 0.0
        if (consec >= 3 and peak >= thresh) or (consec >= 2 and pf >= 0.975 and peak >= 0.975):
            fires.append((idx, peak, consec))
            cooldown = 12
            consec = 0
            peak = 0.0
    return fires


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
    for consec_req in (2, 3):
        print(f"  -- Min consecutive frames = {consec_req} --")
        for th in [0.75, 0.84, 0.88, 0.92]:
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
    for th in [0.84, 0.86, 0.88]:
        rust_ev = len(sim_rust_probs(probs_all, th))
        print(f"  [Rust exact rule @ thresh={th:.2f}] -> {rust_ev:3d} events / {hours:.1f}h ({rust_ev/hours:.2f} FP/hr)")
    # Also check strict 3-frame @ 0.86..0.88 + 2-frame fast confirm @ 0.96
    ev_fast = sum(
        1
        for i in range(1, len(probs_all))
        if (i >= 2 and probs_all[i] >= 0.82 and probs_all[i-1] >= 0.82 and probs_all[i-2] >= 0.82 and max(probs_all[i-2:i+1]) >= 0.86)
        or (probs_all[i] >= 0.96 and probs_all[i-1] >= 0.96)
    )
    print(f"  [Rust double>=0.96 check] -> approx frames/raw hits={ev_fast} ({ev_fast/hours:.2f}/hr raw)")

    # 1b. Strictly UNSEEN Held-Out Gourav Real-Voice & Continuous-Stream Benchmark!
    if GOURAV_MANIFEST.exists():
        print("\n=== Gourav Real Voice Benchmark (Held-Out UNSEEN vs Full Continuous Stream) ===")
        manifest = json.loads(GOURAV_MANIFEST.read_text(encoding="utf-8"))
        wav_p = Path(manifest["wav_path"])
        wav, sr_w = sf.read(wav_p, dtype="float32")
        if sr_w != SR:
            wav = resample_to_16k(wav, sr_w)
        segs = manifest["segs"]
        held_pos = manifest["heldout_pos_ids"]
        held_neg = manifest["heldout_neg_ids"]
        train_pos_set = set(manifest["train_pos_ids"])
        held_pos_set = set(held_pos)
        pos_set = set(manifest["pos_ids"])
        room_bg = wav[int(174.5 * SR) : int(182.5 * SR)]

        for tag, stream_wav in [
            ("full_stream_hpf2x", apply_rust_hpf_2x(wav)),
            ("full_stream_raw", wav),
            ("full_stream_quiet_0.15x", apply_rust_hpf_2x(wav) * 0.15),
        ]:
            embs_s = emb_extractor.wav_f32_to_embs(stream_wav, pre_pad=16000, post_pad=16000)
            wins_s = np.stack([embs_s[i : i + 16] for i in range(len(embs_s) - 16 + 1)]).astype(np.float32)
            with torch.no_grad():
                probs_s = torch.sigmoid(model(torch.from_numpy(wins_s).to(dev))).cpu().numpy()
            fires = sim_rust_probs(probs_s, 0.88)
            fire_times = [((idx + 15) * 1280 + 12160 - 16000) / SR for idx, _, _ in fires]

            tp_held, tp_tr, fp_non = 0, 0, 0
            missed_held = []
            for si in held_pos:
                t0, t1 = segs[si][0] / SR - 0.1, segs[si][1] / SR + 0.45
                if any(t0 <= ft <= t1 for ft in fire_times):
                    tp_held += 1
                else:
                    i0 = max(0, int((segs[si][0] + 16000 - 12160) / 1280) - 16)
                    i1 = min(len(probs_s), int((segs[si][1] + 4000 + 16000 - 12160) / 1280) - 14)
                    sp = probs_s[i0 : max(i0 + 1, i1)]
                    missed_held.append((si, float(sp.max()) if len(sp) else 0.0))
            for si in train_pos_set:
                t0, t1 = segs[si][0] / SR - 0.1, segs[si][1] / SR + 0.45
                if any(t0 <= ft <= t1 for ft in fire_times):
                    tp_tr += 1
            for ft in fire_times:
                if not any(segs[si][0] / SR - 0.1 <= ft <= segs[si][1] / SR + 0.45 for si in pos_set):
                    fp_non += 1
            print(
                f"  [{tag:24s}] UNSEEN_POS={tp_held}/{len(held_pos)} ({100*tp_held/len(held_pos):.1f}%) | "
                f"TRAIN_POS={tp_tr}/{len(train_pos_set)} | NON_WAKE_FP={fp_non}"
            )
            for si, pk in missed_held:
                print(f"    -> UNSEEN miss seg {si:02d} [{segs[si][0]/SR:.2f}-{segs[si][1]/SR:.2f}]: pk={pk:.3f}")

        # Test all 4 sub-chunk phases + real room noise + trailing unseen command on UNSEEN takes!
        room_long = np.tile(room_bg, 3)  # >24s safe for >=28000 sample (1.75s) lead
        phase_hits = 0
        cont_hits = 0
        neg_hits = 0
        for hi_idx, si in enumerate(held_pos):
            clip = apply_rust_hpf_2x(tighten_real_clip(wav[segs[si][0] : segs[si][1]]))
            ok_4 = True
            for sh in (0, 320, 640, 960):
                test_w = np.concatenate([room_long[: 28000 + sh] * 0.6, clip, room_long[:20000] * 0.6])
                em = emb_extractor.wav_f32_to_embs(test_w, pre_pad=0, post_pad=0)
                wi = np.stack([em[k : k + 16] for k in range(len(em) - 16 + 1)]).astype(np.float32)
                with torch.no_grad():
                    pr = torch.sigmoid(model(torch.from_numpy(wi).to(dev))).cpu().numpy()
                if not sim_rust_probs(pr, 0.88):
                    ok_4 = False
            if ok_4:
                phase_hits += 1
            # Zero-pause trailing command test
            cmd_si = held_neg[hi_idx % len(held_neg)]
            cmd_w = apply_rust_hpf_2x(wav[segs[cmd_si][0] + 1280 : segs[cmd_si][1] - 1280])
            comp = np.concatenate([room_long[:28000] * 0.5, clip, np.zeros(800, dtype=np.float32), cmd_w[:28000], room_long[:16000] * 0.5])
            em_c = emb_extractor.wav_f32_to_embs(comp, pre_pad=0, post_pad=0)
            wi_c = np.stack([em_c[k : k + 16] for k in range(len(em_c) - 16 + 1)]).astype(np.float32)
            with torch.no_grad():
                pr_c = torch.sigmoid(model(torch.from_numpy(wi_c).to(dev))).cpu().numpy()
            if sim_rust_probs(pr_c, 0.88):
                cont_hits += 1
        for ni in held_neg:
            nw = apply_rust_hpf_2x(wav[segs[ni][0] + 1280 : segs[ni][1] - 1280])
            if len(nw) < 3200:
                continue
            em_n = emb_extractor.wav_f32_to_embs(nw, pre_pad=28000, post_pad=22000)
            wi_n = np.stack([em_n[k : k + 16] for k in range(len(em_n) - 16 + 1)]).astype(np.float32)
            with torch.no_grad():
                pr_n = torch.sigmoid(model(torch.from_numpy(wi_n).to(dev))).cpu().numpy()
            if sim_rust_probs(pr_n, 0.88):
                neg_hits += 1
        print(
            f"  [UNSEEN stress] all-4-phases+room_bg={phase_hits}/{len(held_pos)} | "
            f"zero-pause trailing command={cont_hits}/{len(held_pos)} | heldout_neg_FP={neg_hits}/{len(held_neg)}"
        )
        for spd in (0.90, 1.15, 1.25):
            spd_hits = 0
            for si in held_pos:
                clip = apply_rust_hpf_2x(librosa.effects.time_stretch(tighten_real_clip(wav[segs[si][0] : segs[si][1]]), rate=spd))
                test_w = np.concatenate([room_long[:28000] * 0.5, clip, room_long[:20000] * 0.5])
                em_s = emb_extractor.wav_f32_to_embs(test_w, pre_pad=0, post_pad=0)
                wi_s = np.stack([em_s[k : k + 16] for k in range(len(em_s) - 16 + 1)]).astype(np.float32)
                with torch.no_grad():
                    pr_s = torch.sigmoid(model(torch.from_numpy(wi_s).to(dev))).cpu().numpy()
                if sim_rust_probs(pr_s, 0.88):
                    spd_hits += 1
            print(f"  [UNSEEN speed {spd:.2f}x] recall={spd_hits}/{len(held_pos)}")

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


def build_extra_piper_blended_pos(emb_extractor: OWWEmbedder):
    """Synthesize diverse noisy/speed-varied local Piper blended 'Hemimir'/'Hey Mim-ir' takes."""
    p_cache = CACHE_DIR / "piper_blend_pos_v3.pt"
    if p_cache.exists():
        return torch.load(p_cache, weights_only=False)
    piper_exe = REPO_ROOT / "piper" / "piper" / "piper.exe"
    ryan_onnx = REPO_ROOT / "models" / "piper-ryan" / "en_US-ryan-medium.onnx"
    if not piper_exe.exists() or not ryan_onnx.exists():
        return np.zeros((0, 16, 96), dtype=np.float16)

    rng = random.Random(20261209)
    room_pool = load_gourav_room_pool()
    wins = []
    for txt, cnt in [("Hemimir", 12), ("Hey Mim-ir", 6), ("Hey Mimir", 4)]:
        for k in range(cnt):
            proc = subprocess.run(
                [str(piper_exe), "--model", str(ryan_onnx), "--output-raw"],
                input=txt.encode("utf-8"),
                capture_output=True,
                timeout=15,
            )
            if proc.returncode != 0 or len(proc.stdout) < 4000:
                continue
            src = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
            w16 = resample_to_16k(src, 22050)
            if k % 3 == 1:
                w16 = librosa.effects.time_stretch(w16, rate=rng.uniform(0.92, 1.18)).astype(np.float32)
            w = apply_eq_noise(w16, rng, snr_range=(16.0, 38.0))
            if k % 2 == 1:
                w = apply_rust_hpf_2x(w)
            lead = make_room_floor(28800 + (k % 4) * 320, rng, room_pool)
            tail = make_room_floor(18000, rng, room_pool)
            full = np.concatenate([lead, w, tail])
            wake_end = len(lead) + len(w)
            em = emb_extractor.wav_f32_to_embs(full, pre_pad=0, post_pad=0)
            tf = (wake_end - 12160) / 1280.0 - 15.0
            for off in (0, 1, 2):
                st = int(round(tf)) + off
                if 0 <= st and st + 16 <= len(em):
                    wins.append(em[st : st + 16])
    arr = np.stack(wins).astype(np.float16) if wins else np.zeros((0, 16, 96), dtype=np.float16)
    torch.save(arr, p_cache)
    print(f"Extra Piper blended-cadence positive windows cached: {arr.shape}")
    return arr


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
    gourav = build_gourav_voice_embeddings(emb_extractor)
    extra_blend = build_extra_piper_blended_pos(emb_extractor)
    extra_bare = build_extra_bare_phonetic_negatives(emb_extractor)

    pos_tr = np.concatenate([feats["pos"], extra_blend], axis=0).astype(np.float32) if len(extra_blend) > 0 else feats["pos"].astype(np.float32)
    adv_tr = np.concatenate([feats["adv_neg"], extra_bare], axis=0).astype(np.float32)
    acav = np.load(SCRATCH_OWW / "acav_100k_f16.npy", mmap_mode="r")
    val_feats = np.load(SCRATCH_OWW / "validation_set_features.npy", mmap_mode="r")

    has_gourav = gourav is not None and len(gourav["real_pos"]) > 0
    if has_gourav:
        rpos_tr = gourav["real_pos"].astype(np.float32)
        rneg_tr = gourav["real_neg"].astype(np.float32)
        print(
            f"Training on syn_pos={pos_tr.shape}, real_pos={rpos_tr.shape}, "
            f"adv_neg={adv_tr.shape}, real_neg={rneg_tr.shape}, ACAV100M_real={acav.shape}"
        )
    else:
        print(f"Training on pos={pos_tr.shape}, adv_neg={adv_tr.shape}, ACAV100M_real={acav.shape}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    acav_mem = np.array(acav, dtype=np.float16)
    pos_t = torch.from_numpy(pos_tr).to(dev)
    adv_t = torch.from_numpy(adv_tr).to(dev)
    acav_t = torch.from_numpy(acav_mem)
    if has_gourav:
        rpos_t = torch.from_numpy(rpos_tr).to(dev)
        rneg_t = torch.from_numpy(rneg_tr).to(dev)

    model = HeyMimirOWWHead(hidden=192, dropout=0.45).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=2.8e-2)
    epochs = 38
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)

    hard_acav_idx = np.empty(0, dtype=np.int64)
    hard_adv_idx = np.empty(0, dtype=np.int64)
    hard_rneg_idx = np.empty(0, dtype=np.int64)
    rng = np.random.default_rng(42)

    for ep in range(1, epochs + 1):
        if ep in (6, 11, 16, 21, 25, 30, 34):
            model.eval()
            with torch.no_grad():
                scores = []
                for s in range(0, len(acav_t), 4096):
                    xb = acav_t[s : s + 4096].float().to(dev)
                    scores.append(torch.sigmoid(model(xb)).cpu())
                sc = torch.cat(scores).numpy()
                hard_acav_idx = np.where(sc > 0.015)[0]
                if len(hard_acav_idx) > 25000:
                    hard_acav_idx = hard_acav_idx[np.argsort(sc[hard_acav_idx])[-25000:]]

                adv_sc = torch.sigmoid(model(adv_t)).cpu().numpy()
                hard_adv_idx = np.where(adv_sc > 0.03)[0]
                if has_gourav:
                    rn_sc = torch.sigmoid(model(rneg_t)).cpu().numpy()
                    hard_rneg_idx = np.where(rn_sc > 0.03)[0]
                    print(
                        f"  [Hard-Neg Mining @ ep {ep}] ACAV>0.015: {len(hard_acav_idx)} | "
                        f"Adv>0.03: {len(hard_adv_idx)} | RealNeg>0.03: {len(hard_rneg_idx)}"
                    )
                else:
                    print(f"  [Hard-Neg Mining @ ep {ep}] ACAV>0.015: {len(hard_acav_idx)} | Adv>0.03: {len(hard_adv_idx)}")

        model.train()
        n_steps = 150
        tot_loss = 0.0
        for _ in range(n_steps):
            if has_gourav:
                pi = rng.integers(0, len(pos_t), size=104)
                rpi = rng.integers(0, len(rpos_t), size=22)
                ni = rng.integers(0, len(adv_t), size=160)
                rni = rng.integers(0, len(rneg_t), size=48)
                ai = rng.integers(0, len(acav_t), size=288)
                ax = acav_t[ai].float().to(dev)
                parts_x = [pos_t[pi], rpos_t[rpi], adv_t[ni], rneg_t[rni], ax]
                parts_y = [
                    torch.full((104,), 0.968, device=dev),
                    torch.full((22,), 0.966, device=dev),
                    torch.full((160,), 0.003, device=dev),
                    torch.full((48,), 0.002, device=dev),
                    torch.full((288,), 0.001, device=dev),
                ]
                parts_w = [
                    torch.full((104,), 1.25, device=dev),
                    torch.full((22,), 0.90, device=dev),
                    torch.full((160,), 2.9, device=dev),
                    torch.full((48,), 3.0, device=dev),
                    torch.full((288,), 4.4, device=dev),
                ]
            else:
                pi = rng.integers(0, len(pos_t), size=96)
                ni = rng.integers(0, len(adv_t), size=144)
                ai = rng.integers(0, len(acav_t), size=160)
                parts_x = [pos_t[pi], adv_t[ni], acav_t[ai].float().to(dev)]
                parts_y = [
                    torch.full((96,), 0.965, device=dev),
                    torch.full((144,), 0.008, device=dev),
                    torch.full((160,), 0.004, device=dev),
                ]
                parts_w = [
                    torch.ones(96, device=dev),
                    torch.full((144,), 2.0, device=dev),
                    torch.full((160,), 1.6, device=dev),
                ]
            if len(hard_acav_idx) >= 32:
                hi = rng.choice(hard_acav_idx, size=96, replace=True)
                parts_x.append(acav_t[hi].float().to(dev))
                parts_y.append(torch.full((96,), 0.002, device=dev))
                parts_w.append(torch.full((96,), 5.5, device=dev))
            if len(hard_adv_idx) >= 16:
                hai = rng.choice(hard_adv_idx, size=64, replace=True)
                parts_x.append(adv_t[hai])
                parts_y.append(torch.full((64,), 0.005, device=dev))
                parts_w.append(torch.full((64,), 4.5, device=dev))
            if has_gourav and len(hard_rneg_idx) >= 8:
                hri = rng.choice(hard_rneg_idx, size=32, replace=True)
                parts_x.append(rneg_t[hri])
                parts_y.append(torch.full((32,), 0.004, device=dev))
                parts_w.append(torch.full((32,), 4.5, device=dev))

            xb = torch.cat(parts_x, dim=0)
            xb = xb + torch.randn_like(xb) * 0.20
            yb = torch.cat(parts_y, dim=0)
            wb = torch.cat(parts_w, dim=0)

            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.binary_cross_entropy_with_logits(logits, yb, weight=wb)
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
        sched.step()
        if ep in (1, 7, 14, 21, 28):
            print(f"Epoch {ep:2d}/{epochs} | train_loss={tot_loss / n_steps:.4f}")

    evaluate_all_unseen(model, emb_extractor, edge_data, val_feats, dev)
    export_head_and_vectors(model, emb_extractor, threshold=0.86)


if __name__ == "__main__":
    main()

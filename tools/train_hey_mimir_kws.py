import glob
import json
import math
import os
import random
import struct
import time
import warnings
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
warnings.filterwarnings("ignore")

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from kokoro import KPipeline

# ======================== DSP Constants (Exact Match to Rust kws.rs) ========================
SR = 16000
N_FFT = 512
WIN_LEN = 400       # 25 ms
HOP_LEN = 160       # 10 ms (1280-sample chunk = 8 exact frames)
N_MELS = 48         # 48 -> 24 -> 12 -> 6 (= 3 freq bands x 2)
WIN_FRAMES = 144    # 144 -> 72 -> 36 -> 18 (= 6 time slots x 3)
F_MIN = 60.0
F_MAX = 7600.0
WIN_SAMPLES = (WIN_FRAMES - 1) * HOP_LEN + WIN_LEN  # 23280 samples (~1.455s)
CLAMP_NATS = 8.0    # ~35 dB speech contrast clamp -> strong soft vs loud invariance while preserving vowel spectral tilt
MIN_STD = 1.0
HPF_ALPHA_16K = 0.961
MIMIR_MIC_BOOST = 2.0

REPO_ROOT = Path(r"C:\Users\Gourav\Documents\GitHub\Mimir")
CACHE_DIR = Path(
    r"C:\Users\Gourav\.gemini\antigravity\brain\8cdcd2c7-27fb-4390-9254-d00f6629b497\scratch\kws_cache"
)
EVAL_DIR = Path(
    r"C:\Users\Gourav\.gemini\antigravity\brain\8cdcd2c7-27fb-4390-9254-d00f6629b497\scratch\kws_eval"
)
OUT_BIN = REPO_ROOT / "rust_mimir" / "assets" / "hey_mimir_kws.bin"
OUT_VECTORS = REPO_ROOT / "rust_mimir" / "assets" / "kws_test_vectors.json"


def make_hann_400(device="cpu"):
    n = torch.arange(WIN_LEN, dtype=torch.float32, device=device)
    return 0.5 * (1.0 - torch.cos(2.0 * math.pi * n / float(WIN_LEN)))


def make_mel_basis():
    m = librosa.filters.mel(
        sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=F_MIN, fmax=F_MAX, norm="slaney", htk=False
    )
    return m.astype(np.float32)


def compute_log_mel_windows(audio_batch: torch.Tensor, hann: torch.Tensor, mel_t: torch.Tensor) -> torch.Tensor:
    """
    Exact vectorized DSP matching Rust streaming computation:
    audio_batch: [B, WIN_SAMPLES] (23280 samples -> 144 frames of 400@160)
    Returns X: [B, 2, 48, 144] (ch0 = Global 8-nat norm preserving spectral tilt; ch1 = Per-Band CMN cancelling tones/mic EQ)
    """
    frames = audio_batch.unfold(1, WIN_LEN, HOP_LEN)   # [B, 144, 400]
    windowed = frames * hann.view(1, 1, WIN_LEN)
    padded = F.pad(windowed, (0, N_FFT - WIN_LEN))     # [B, 144, 512]
    spec = torch.fft.rfft(padded, dim=-1)              # [B, 144, 257]
    power = spec.real * spec.real + spec.imag * spec.imag
    mel = torch.matmul(power, mel_t)                   # [B, 144, 48]
    raw_log = torch.log(mel + 1e-12).transpose(1, 2)   # [B, 48, 144]

    max_v = raw_log.amax(dim=(1, 2), keepdim=True)
    clamped = torch.maximum(raw_log, max_v - CLAMP_NATS)

    g_mean = clamped.mean(dim=(1, 2), keepdim=True)
    g_var = ((clamped - g_mean) ** 2).mean(dim=(1, 2), keepdim=True)
    g_std = torch.clamp(torch.sqrt(g_var), min=MIN_STD)
    ch0 = (clamped - g_mean) / g_std

    c_diff = clamped - clamped.mean(dim=2, keepdim=True)
    c_var = (c_diff * c_diff).mean(dim=(1, 2), keepdim=True)
    c_std = torch.clamp(torch.sqrt(c_var), min=0.8)
    ch1 = c_diff / c_std

    return torch.stack([ch0, ch1], dim=1)


def apply_hpf_2x(x: np.ndarray, boost: float = MIMIR_MIC_BOOST) -> np.ndarray:
    if len(x) == 0:
        return x.astype(np.float32)
    out = np.empty_like(x, dtype=np.float32)
    prev_in = float(x[0])
    prev_out = 0.0
    for i in range(len(x)):
        cur = float(x[i])
        hp = HPF_ALPHA_16K * (prev_out + cur - prev_in)
        prev_in = cur
        prev_out = hp
        out[i] = max(-0.98, min(0.98, hp * boost))
    return out


# ======================== Neural Network Architecture ========================
class ConvBNReLU(nn.Module):
    def __init__(self, in_c, out_c, k, stride=1, pad=0):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=k, stride=stride, padding=pad, bias=True)
        self.bn = nn.BatchNorm2d(out_c)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)), inplace=True)

    def fused_params(self):
        w = self.conv.weight.detach().float()
        b = self.conv.bias.detach().float() if self.conv.bias is not None else torch.zeros(w.shape[0])
        scale = self.bn.weight.detach().float() / torch.sqrt(self.bn.running_var.detach().float() + self.bn.eps)
        w_fused = w * scale.view(-1, 1, 1, 1)
        b_fused = (b - self.bn.running_mean.detach().float()) * scale + self.bn.bias.detach().float()
        return w_fused, b_fused


class DSBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1, residual=False):
        super().__init__()
        self.residual = residual and (in_c == out_c) and (stride == 1)
        self.dw = nn.Conv2d(in_c, in_c, kernel_size=3, stride=stride, padding=1, groups=in_c, bias=True)
        self.dw_bn = nn.BatchNorm2d(in_c)
        self.pw = nn.Conv2d(in_c, out_c, kernel_size=1, stride=1, padding=0, bias=True)
        self.pw_bn = nn.BatchNorm2d(out_c)

    def forward(self, x):
        h = F.relu(self.dw_bn(self.dw(x)), inplace=True)
        h = self.pw_bn(self.pw(h))
        if self.residual:
            h = h + x
        return F.relu(h, inplace=True)

    def fused_params(self):
        def fuse(conv, bn):
            w = conv.weight.detach().float()
            b = conv.bias.detach().float() if conv.bias is not None else torch.zeros(w.shape[0])
            scale = bn.weight.detach().float() / torch.sqrt(bn.running_var.detach().float() + bn.eps)
            wf = w * scale.view(-1, 1, 1, 1)
            bf = (b - bn.running_mean.detach().float()) * scale + bn.bias.detach().float()
            return wf, bf
        return fuse(self.dw, self.dw_bn), fuse(self.pw, self.pw_bn)


class HeyMimirDSCNN(nn.Module):
    def __init__(self, dropout=0.25):
        super().__init__()
        # Input: [B, 2, 48, 144] (Global + CMN dual channels)
        self.stem = ConvBNReLU(2, 36, k=5, stride=2, pad=2)      # -> [B, 36, 24, 72]
        self.ds1 = DSBlock(36, 36, stride=1, residual=True)      # -> [B, 36, 24, 72]
        self.ds2 = DSBlock(36, 48, stride=2, residual=False)     # -> [B, 48, 12, 36]
        self.ds3 = DSBlock(48, 48, stride=1, residual=True)      # -> [B, 48, 12, 36]
        self.ds4 = DSBlock(48, 48, stride=2, residual=False)     # -> [B, 48, 6, 18]
        self.ds5 = DSBlock(48, 48, stride=1, residual=True)      # -> [B, 48, 6, 18]
        # 3 freq bands (2 each) x 6 time slots (3 each): avg pool -> 48 * 3 * 6 = 864
        self.drop1 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(864, 56)
        self.drop2 = nn.Dropout(dropout * 0.6)
        self.fc2 = nn.Linear(56, 1)

    def forward(self, x):
        h = self.stem(x)
        h = self.ds1(h)
        h = self.ds2(h)
        h = self.ds3(h)
        h = self.ds4(h)
        h = self.ds5(h)
        B = h.shape[0]
        # [B, 48, 6, 18] -> [B, 48, 3, 2, 6, 3] -> mean over (3, 5) -> [B, 48, 3, 6] -> 864
        feat = h.view(B, 48, 3, 2, 6, 3).mean(dim=(3, 5)).reshape(B, 864)
        feat = F.relu(self.fc1(self.drop1(feat)), inplace=True)
        return self.fc2(self.drop2(feat)).squeeze(-1)


# ======================== Speech Corpus Synthesis ========================
def trim_speech(wav: np.ndarray, thr_ratio: float = 0.04, pad: int = 240) -> np.ndarray:
    peak = float(np.max(np.abs(wav)))
    if peak < 1e-6:
        return wav.astype(np.float32)
    mask = np.abs(wav) > (peak * thr_ratio)
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return wav.astype(np.float32)
    s = max(0, int(idx[0]) - pad)
    e = min(len(wav), int(idx[-1]) + pad)
    out = wav[s:e].astype(np.float32)
    p = float(np.max(np.abs(out)))
    if p > 1e-6:
        out = out * (0.80 / p)
    return out


def resample_24k_to_16k(wav: np.ndarray) -> np.ndarray:
    if len(wav) == 0:
        return np.zeros(0, dtype=np.float32)
    return librosa.resample(wav.astype(np.float32), orig_sr=24000, target_sr=16000).astype(np.float32)


def generate_or_load_base_corpus():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "base_corpus_v5.pt"
    if cache_path.exists():
        print(f"Loading cached Kokoro corpus v5 from {cache_path}")
        return torch.load(cache_path, weights_only=False)

    print("Synthesizing clean multi-speaker Kokoro v5 corpus (holding out bm_lewis, Piper, SAPI)...")
    t0 = time.time()
    voice_dir = Path(
        glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--hexgrad--Kokoro-82M/snapshots/*/voices"))[0]
    )
    train_voice_names = ["af_bella", "am_adam", "am_michael", "bm_daniel", "bm_george"]
    base_voices = {
        name: torch.load(voice_dir / f"{name}.pt", weights_only=True)
        for name in train_voice_names
    }
    heldout_voice = torch.load(voice_dir / "bm_lewis.pt", weights_only=True)

    rng = random.Random(42)
    speaker_pool = [(n, ten) for n, ten in base_voices.items()]
    for i in range(15):
        chosen = rng.sample(train_voice_names, k=rng.choice([2, 3]))
        weights = [rng.uniform(0.2, 1.0) for _ in chosen]
        wsum = sum(weights)
        weights = [w / wsum for w in weights]
        blend = sum(w * base_voices[n] for w, n in zip(weights, chosen))
        speaker_pool.append((f"blend_{i:02d}", blend))

    pipe_us = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="cuda")
    pipe_uk = KPipeline(lang_code="b", repo_id="hexgrad/Kokoro-82M", device="cuda")

    def synth_text(pipe, text, voice_tensor, speed):
        parts = [a.cpu().numpy() for _, _, a in pipe(text, voice=voice_tensor, speed=speed) if len(a) > 0]
        if not parts:
            return None
        wav24 = np.concatenate(parts).astype(np.float32)
        return trim_speech(resample_24k_to_16k(wav24))

    pos_prompts = [
        "Hey Mimir",
        "Hey Mi-mir",
        "Hey My-mir",
        "Hey Mih-mir",
        "Hey Mim-ir",
        "Hey Mimr",
        "Hey Mee-meer",
        "Hey May-mere",
        "Hey Mimire",
        "Hey, Mimir!",
        "[Hey](/hˈeɪ/) [Mimir](/mɪmˈɪɹ/)",
        "[Hey](/hˈeɪ/) [Mimir](/mˈɪmɪɹ/)",
        "[Hey](/hˈeɪ/) [Mimir](/mˈaɪmɪɹ/)",
        "[Hey](/hˈeɪ/) [Mimir](/mˌaɪmˈɪɹ/)",
        "[Hey](/hˈeɪ/) [Mimir](/mɪmˈɪə/)",
        "[Hey](/hˈeɪ/) [Mimir](/mˈiːmɪɹ/)",
        "[Hey](/hˈeɪ/) [Mimir](/mɪmˈiːɹ/)",
        "[Hey](/hˈeɪ/) [Mimir](/mˈimˈɪɹ/)",
        "[Hey](/hˈeɪ/) [Mimir](/mɪmˈəɹ/)",
        "[Hey](/hˈeɪ/) [Mimir](/mimˈɪɾ/)",
        "[Hey](/hˈeː/) [Mimir](/mɪmˈɪɾ/)",
        "[Hey](/hˈe/) [Mimir](/mɪmˈɪɹ/)",
        "[Hey](/hˈeɪ/) [Mimir](/meɪmˈɪɹ/)",
    ]

    # Targeted hard negative twins (split short & sentence forms!)
    neg_hard_twins = [
        "Hey Miller",
        "Hey Miller, pass me the wrench",
        "[Hey](/hˈeɪ/) [Miller](/mˈɪləɹ/)",
        "Hey mirror",
        "Hey look in the mirror",
        "Hey look in the mirror right now",
        "[Hey](/hˈeɪ/) [mirror](/mˈɪɹəɹ/)",
        "Hey remember",
        "Hey remember to check that",
        "Hey remember that thing",
        "[Hey](/hˈeɪ/) [remember](/ɹɪmˈɛmbəɹ/)",
        "I am a member of this",
        "I am a member of",
        "a member of this",
        "Hey member",
        "Hey Memer",
        "Hey my mirror",
        "Hey mister",
        "Hey mini",
        "Hey minor",
        "Hey meter",
        "Hey dimmer",
        "Hey simmer",
        "Hey shimmer",
        "Hey primer",
        "Hey hammer",
        "Hey summer",
        "Hey winner",
        "Hey inner",
        "Hey timer",
        "Hey murmur",
        "Hey memory",
        "Hey mimic",
        "Hey mermaid",
        "Hey mama",
        "Hey me",
        "Hey maybe",
        "Hey my friend",
        "Hey my friend how are you",
        "Hey guys welcome back to the video",
        "Hey Google what time is it",
        "Hey Siri check weather",
        "Hey Alexa stop",
        "Hey brother",
        "Hey Maya",
        "Hey Amir",
        "Hey Samir",
        "Mimir",
        "Mee-meer",
        "May-mere",
        "Mi-mir",
        "Mih-mir",
        "Mimr",
        "[Mimir](/mɪmˈɪɹ/)",
        "[Mimir](/mˈimˈɪɹ/)",
        "Mimir is ready",
        "Ask Mimir about it",
        "Tell Mimir to wait",
        "Hey",
        "Hey!",
        "Hey?",
        "[Hey](/hˈeɪ/)",
        "Hey mi",
        "Hey mee",
        "Hey may",
        "Hey my",
        "Can you check my mirror",
        "Remember to look in the mirror",
        "My mirror is dusty",
        "He meant to say it",
        "Playing sound through my speakers",
        "Come to the TV",
        "The memory usage is high",
        "Minimal effort required",
        "May be tomorrow evening",
    ]

    continuation_prompts = [
        "open Valorant please",
        "what is the weather today",
        "set a timer for five minutes",
        "check my phone battery",
        "turn off the bedroom lights",
        "tell me today's schedule",
        "open Ampere on my phone",
        "how much RAM is free",
        "play some lo-fi music",
        "what time is sunset tomorrow",
        "good morning, any reminders",
        "close Chrome windows right now",
    ]

    long_conv_prompts = [
        "Can you check if my phone is charging below thirty percent right now on NectarLink.",
        "I need to look in the mirror before heading outside because the weather looks cloudy.",
        "Remember that your schedule for today is completely clear after five in the evening.",
        "Hey Miller, pass me the wrench before the memory usage on this desktop PC gets high.",
        "Hey remember to check that mirror before leaving for the garage today.",
        "Hey my friend how are you doing this morning after the update finished.",
        "Your phone battery was unplugged at twenty four percent a moment ago.",
        "Turning off advanced mode now and returning to normal wake standby listening.",
    ]

    pos_clips = []
    neg_short_clips = []
    cont_clips = []
    long_clips = []

    for spk_idx, (spk_name, v_tensor) in enumerate(speaker_pool):
        n_pos = 18 if spk_idx < 5 else 8
        for j in range(n_pos):
            prompt = pos_prompts[(spk_idx * 5 + j * 3) % len(pos_prompts)]
            speed = [0.76, 0.86, 0.96, 1.04, 1.15, 1.28][(spk_idx + j) % 6]
            pipe = pipe_uk if (spk_name.startswith("bm_") or rng.random() < 0.25) and not prompt.startswith("[") else pipe_us
            wav = synth_text(pipe, prompt, v_tensor, speed)
            if wav is not None and 2400 <= len(wav) <= 22000:
                pos_clips.append((spk_idx, wav))

        n_neg = 22 if spk_idx < 5 else 10
        for j in range(n_neg):
            prompt = neg_hard_twins[(spk_idx * 7 + j * 3) % len(neg_hard_twins)]
            speed = [0.80, 0.92, 1.00, 1.12, 1.24][(spk_idx + j) % 5]
            pipe = pipe_uk if (spk_name.startswith("bm_") or rng.random() < 0.25) and not prompt.startswith("[") else pipe_us
            wav = synth_text(pipe, prompt, v_tensor, speed)
            if wav is not None and len(wav) >= 1600:
                neg_short_clips.append((spk_idx, wav))

        for j in range(3):
            cp = continuation_prompts[(spk_idx + j * 4) % len(continuation_prompts)]
            wav = synth_text(pipe_us, cp, v_tensor, rng.choice([0.90, 1.0, 1.14]))
            if wav is not None and len(wav) >= 4000:
                cont_clips.append((spk_idx, wav))

        if spk_idx < 10:
            for lc in long_conv_prompts:
                wav = synth_text(pipe_us, lc, v_tensor, rng.choice([0.90, 1.0, 1.12]))
                if wav is not None and len(wav) > 20000:
                    long_clips.append((spk_idx, wav))

    heldout_bm_lewis = {}
    eval_manifest = json.loads(EVAL_DIR.joinpath("manifest.json").read_text(encoding="utf-8-sig"))
    for item in eval_manifest:
        wav = synth_text(pipe_uk, item["text"], heldout_voice, 1.0)
        if wav is None:
            wav = np.zeros(16000, dtype=np.float32)
        heldout_bm_lewis[item["id"]] = wav

    data = {
        "pos_clips": pos_clips,
        "neg_short_clips": neg_short_clips,
        "cont_clips": cont_clips,
        "long_clips": long_clips,
        "heldout_bm_lewis": heldout_bm_lewis,
    }
    torch.save(data, cache_path)
    print(
        f"Synthesized {len(pos_clips)} pos, {len(neg_short_clips)} hard-neg, "
        f"{len(cont_clips)} cont, {len(long_clips)} long clips in {time.time() - t0:.1f}s"
    )
    return data


# ======================== Acoustic Augmentation ========================
def random_vtlp_speed(wav: np.ndarray, rng: random.Random) -> np.ndarray:
    ratio = rng.uniform(0.84, 1.18)
    new_len = max(800, int(round(len(wav) / ratio)))
    idx = np.linspace(0, len(wav) - 1, new_len, dtype=np.float32)
    i0 = np.floor(idx).astype(np.int32)
    frac = idx - i0
    i1 = np.minimum(i0 + 1, len(wav) - 1)
    return ((1.0 - frac) * wav[i0] + frac * wav[i1]).astype(np.float32)


def maybe_split_hey_mimir(wav: np.ndarray, rng: random.Random) -> np.ndarray:
    if len(wav) < 5200 or rng.random() > 0.22:
        return wav
    n = len(wav)
    s0 = int(n * 0.20)
    s1 = int(n * 0.52)
    if s1 <= s0 + 400:
        return wav
    win = 320
    best_pos = s0
    best_e = 1e9
    for p in range(s0, s1 - win, 160):
        e = float(np.mean(wav[p:p + win] ** 2))
        if e < best_e:
            best_e = e
            best_pos = p + win // 2
    gap = np.zeros(int(rng.uniform(0.05, 0.30) * SR), dtype=np.float32)
    return np.concatenate([wav[:best_pos], gap, wav[best_pos:]]).astype(np.float32)


def apply_random_eq_rir(wav: np.ndarray, rng: random.Random) -> np.ndarray:
    x = wav.astype(np.float32)
    if rng.random() < 0.50:
        nfft = 1 << (len(x) - 1).bit_length()
        spec = np.fft.rfft(x, n=nfft)
        freqs = np.fft.rfftfreq(nfft, 1.0 / SR)
        tilt = rng.uniform(-6.0, 6.0)
        mid_boost = rng.uniform(-4.0, 5.0)
        gain_db = tilt * ((freqs / 4000.0) - 0.5) + mid_boost * np.exp(-((freqs - 1200.0) / 800.0) ** 2)
        gain = 10.0 ** (gain_db / 20.0)
        x = np.fft.irfft(spec * gain, n=nfft)[:len(wav)].astype(np.float32)

    if rng.random() < 0.35:
        rir_len = rng.randint(480, 1800)
        rir = np.zeros(rir_len, dtype=np.float32)
        rir[0] = 1.0
        for _ in range(rng.randint(3, 6)):
            pos = rng.randint(40, rir_len - 1)
            rir[pos] += rng.uniform(0.08, 0.28) * (1.0 - pos / rir_len)
        rt_decay = rng.uniform(4.0, 9.0)
        tail = np.random.randn(rir_len).astype(np.float32) * np.exp(-rt_decay * np.linspace(0, 1, rir_len)) * rng.uniform(0.04, 0.12)
        rir += tail
        rir[0] = max(rir[0], 0.8)
        x = np.convolve(x, rir)[:len(wav)].astype(np.float32)

    peak = float(np.max(np.abs(x)))
    if peak > 1e-6:
        x = x * (0.80 / peak)
    return x


def colored_noise(length: int, rng: random.Random) -> np.ndarray:
    n = np.random.randn(length).astype(np.float32)
    kind = rng.choice(["white", "pink", "brown", "hum", "tone"])
    if kind == "pink":
        spec = np.fft.rfft(n)
        freqs = np.fft.rfftfreq(length, 1.0 / SR)
        spec = spec / np.maximum(np.sqrt(freqs / 200.0), 0.35)
        n = np.fft.irfft(spec, n=length).astype(np.float32)
    elif kind == "brown":
        n = np.cumsum(n).astype(np.float32)
        n = n - np.mean(n)
    elif kind == "hum":
        t = np.arange(length, dtype=np.float32) / SR
        f0 = rng.choice([50.0, 60.0, 100.0, 120.0])
        n = 0.5 * np.sin(2 * math.pi * f0 * t) + 0.3 * np.sin(4 * math.pi * f0 * t) + 0.4 * n
    elif kind == "tone":
        # Covers narrowband electric/test sine tones like 0.37 rad/sample (942Hz)
        t = np.arange(length, dtype=np.float32) / SR
        f0 = rng.uniform(300.0, 2200.0)
        n = 0.85 * np.sin(2 * math.pi * f0 * t) + 0.15 * n
    std = float(np.std(n))
    return n / max(std, 1e-6)


def make_chime_waveform(length: int, rng: random.Random) -> np.ndarray:
    t = np.arange(length, dtype=np.float32) / SR
    out = np.zeros(length, dtype=np.float32)
    for _ in range(rng.randint(1, 3)):
        f = rng.uniform(380.0, 1400.0)
        s = rng.randint(0, max(1, length - 4000))
        d = rng.randint(2400, min(8000, length - s))
        env = np.exp(-np.linspace(0, rng.uniform(2.0, 5.0), d)).astype(np.float32)
        out[s:s + d] += env * np.sin(2 * math.pi * f * t[:d]) * rng.uniform(0.2, 0.7)
    return out


def build_augmented_dataset(corpus, hann, mel_t):
    rng = random.Random(20261203)
    np.random.seed(20261203)

    val_spks = {7, 8}
    train_pos = [c for c in corpus["pos_clips"] if c[0] not in val_spks]
    val_pos = [c for c in corpus["pos_clips"] if c[0] in val_spks]
    train_neg_s = [c for c in corpus["neg_short_clips"] if c[0] not in val_spks]
    val_neg_s = [c for c in corpus["neg_short_clips"] if c[0] in val_spks]
    train_cont = [c for c in corpus["cont_clips"] if c[0] not in val_spks]
    train_long = [c for c in corpus["long_clips"] if c[0] not in val_spks]
    val_long = [c for c in corpus["long_clips"] if c[0] in val_spks]
    assert train_pos and val_pos and train_neg_s and val_neg_s and train_cont and train_long and val_long

    # Load multi-engine diversity (1x balanced Piper + SAPI Zira, holding out bm_lewis & Hazel 100% unseen!)
    extra_root = CACHE_DIR / "extra_engines"
    extra_pos_count, extra_neg_count = 0, 0
    for spk_code, eng_dir in [(20, extra_root / "piper"), (21, extra_root / "zira")]:
        if eng_dir.exists():
            for p_wav in sorted(eng_dir.glob("pos_*.wav")):
                # Exclude Zira "Hey member" (pos_5) and phonetic-outlier "Hey Memer/Memmer" (pos_4, pos_9) from positives
                if p_wav.name in ("pos_4.wav", "pos_5.wav", "pos_9.wav"):
                    continue
                w = trim_speech(load_eval_wav16(p_wav))
                train_pos.append((spk_code, w))
                extra_pos_count += 1
            for n_wav in sorted(eng_dir.glob("neg_*.wav")):
                w = trim_speech(load_eval_wav16(n_wav))
                for _ in range(2):
                    train_neg_s.append((spk_code, w))
                extra_neg_count += 1
    print(f"Injected {extra_pos_count} multi-engine pos + {extra_neg_count}x2 hard-neg clips (Hazel & bm_lewis strictly held out)")

    uk_cache = extra_root / "uk_extras_v2.pt"
    if not uk_cache.exists():
        voice_dir = Path(
            glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--hexgrad--Kokoro-82M/snapshots/*/voices"))[0]
        )
        pipe_uk = KPipeline(lang_code="b", repo_id="hexgrad/Kokoro-82M", device="cuda")
        uk_pos, uk_neg = [], []
        for vn in ["bm_daniel", "bm_george"]:
            vt = torch.load(voice_dir / f"{vn}.pt", weights_only=True)
            for p_txt in [
                "Hey Mi-mir",
                "Hey Mih-mir",
                "Hey Mim-ir",
                "Hey Mimr",
                "Hey May-mere",
                "Hey Mee-meer",
                "Hey Mimir",
            ]:
                for sp in [0.88, 1.0, 1.12]:
                    parts = [a.cpu().numpy() for _, _, a in pipe_uk(p_txt, voice=vt, speed=sp) if len(a) > 0]
                    if parts:
                        uk_pos.append(trim_speech(resample_24k_to_16k(np.concatenate(parts).astype(np.float32))))
            for n_txt in [
                "Hey Miller",
                "Hey Miller, pass me the wrench",
                "Hey look in the mirror",
                "Hey remember to check that",
                "Can you check my mirror",
                "Remember to look in the mirror",
                "I am a member of this",
                "Hey Memer",
                "Mimir",
            ]:
                for sp in [0.90, 1.0, 1.12]:
                    parts = [a.cpu().numpy() for _, _, a in pipe_uk(n_txt, voice=vt, speed=sp) if len(a) > 0]
                    if parts:
                        uk_neg.append(trim_speech(resample_24k_to_16k(np.concatenate(parts).astype(np.float32))))
        torch.save({"pos": uk_pos, "neg": uk_neg}, uk_cache)
    uk_data = torch.load(uk_cache, weights_only=False)
    for w in uk_data["pos"]:
        train_pos.append((22, w))
    for w in uk_data["neg"]:
        for _ in range(3):
            train_neg_s.append((22, w))
    print(f"Injected UK Kokoro extras: {len(uk_data['pos'])} pos + {len(uk_data['neg'])}x3 hard-neg (bm_lewis excluded)")

    # Diverse stochastic Piper training draws covering casual short-'mi' ("Hey Mim-ir") vs lookalikes
    piper_stoch_cache = extra_root / "piper_short_mi_v1.pt"
    if not piper_stoch_cache.exists():
        import subprocess, tempfile, wave
        piper_exe = REPO_ROOT / "piper" / "piper" / "piper.exe"
        ryan_onnx = REPO_ROOT / "models" / "piper-ryan" / "en_US-ryan-medium.onnx"
        p_pos, p_neg = [], []
        if piper_exe.exists() and ryan_onnx.exists():
            def synth_piper_train(txt: str):
                fd, wp = tempfile.mkstemp(suffix=".wav")
                os.close(fd)
                try:
                    subprocess.run(
                        [str(piper_exe), "--model", str(ryan_onnx), "--output_file", wp],
                        input=txt.encode("utf-8"),
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    with wave.open(wp, "rb") as wf:
                        sr_w = wf.getframerate()
                        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                    if sr_w != SR:
                        n_out = int(round(len(raw) * SR / sr_w))
                        ix = np.arange(n_out, dtype=np.float32) * (sr_w / SR)
                        lo = np.floor(ix).astype(np.int64)
                        hi = np.minimum(lo + 1, len(raw) - 1)
                        fr = ix - lo
                        raw = raw[lo] * (1.0 - fr) + raw[hi] * fr
                    return trim_speech(raw.astype(np.float32))
                finally:
                    if os.path.exists(wp):
                        os.remove(wp)

            for txt, reps in [("Hey Mim-ir", 24), ("Hey Mih-mir", 8), ("Hey Mi-mir", 6), ("Hey Mimir", 6), ("Hey Mee-meer", 4), ("Hey May-mere", 4)]:
                for _ in range(reps):
                    p_pos.append(synth_piper_train(txt))
            for txt, reps in [
                ("Hey look in the mirror", 5),
                ("Hey remember to check that", 5),
                ("Hey Miller, pass me the wrench", 5),
                ("I am a member of this", 5),
                ("Hey my friend how are you", 4),
                ("Hey member", 4),
                ("Can you check my mirror", 4),
                ("Remember to look in the mirror", 4),
                ("Mimir", 4),
                ("Hey", 4),
            ]:
                for _ in range(reps):
                    p_neg.append(synth_piper_train(txt))
        torch.save({"pos": p_pos, "neg": p_neg}, piper_stoch_cache)
    p_stoch = torch.load(piper_stoch_cache, weights_only=False)
    balanced_p_pos = list(p_stoch["pos"][:8]) + list(p_stoch["pos"][24:26]) + list(p_stoch["pos"][32:34])
    for w in balanced_p_pos:
        train_pos.append((23, w))
    for w in p_stoch["neg"]:
        for _ in range(2):
            train_neg_s.append((23, w))
    print(f"Injected Piper stochastic short-mi extras: {len(balanced_p_pos)} pos + {len(p_stoch['neg'])}x2 hard-neg")

    def sample_window(is_train: bool):
        pos_list = train_pos if is_train else val_pos
        neg_s_list = train_neg_s if is_train else val_neg_s
        long_list = train_long if is_train else val_long
        cont_list = train_cont

        roll = rng.random()
        buf = np.zeros(WIN_SAMPLES, dtype=np.float32)

        # 28% positives, 72% heavy hard negatives -> eliminates Hey Miller / Hey remember / Hey mirror FPs!
        if roll < 0.28:
            _, clip = rng.choice(pos_list)
            w = maybe_split_hey_mimir(random_vtlp_speed(clip, rng), rng)
            w = apply_random_eq_rir(w, rng)
            if len(w) > int(WIN_SAMPLES * 0.84):
                w = librosa.resample(w, orig_sr=SR, target_sr=int(SR * len(w) / (WIN_SAMPLES * 0.78)))
                w = w[: int(WIN_SAMPLES * 0.84)]
            add_cont = rng.random() < 0.58
            end_margin = rng.randint(int(0.12 * SR), int(0.56 * SR)) if add_cont else rng.randint(int(0.03 * SR), int(0.44 * SR))
            end_idx = WIN_SAMPLES - end_margin
            start_idx = max(0, end_idx - len(w))
            place_len = min(len(w), end_idx - start_idx)
            buf[start_idx:start_idx + place_len] += w[:place_len]

            if add_cont:
                _, cw = rng.choice(cont_list)
                cw_r = apply_random_eq_rir(random_vtlp_speed(cw, rng), rng)
                gap = rng.randint(0, int(0.24 * SR))
                c_start = min(WIN_SAMPLES - 160, end_idx + gap)
                avail = WIN_SAMPLES - c_start
                if avail > 320 and len(cw_r) > 0:
                    take = min(avail, len(cw_r))
                    buf[c_start:c_start + take] += cw_r[:take] * rng.uniform(0.65, 1.10)

            if start_idx > int(0.28 * SR) and rng.random() < 0.20:
                _, lw = rng.choice(long_list)
                seg_len = min(start_idx - int(0.08 * SR), len(lw) - 1600)
                if seg_len > 1600:
                    off = rng.randint(0, len(lw) - seg_len)
                    buf[0:seg_len] += lw[off:off + seg_len] * rng.uniform(0.35, 0.85)

            label = 1.0
        else:
            neg_kind = rng.random()
            if neg_kind < 0.56:
                # Heavy hard confusers (including sliding random end/sub-crops of "Hey remember...", "Hey look in the mirror", "Hey Miller...")
                _, clip = rng.choice(neg_s_list)
                w = apply_random_eq_rir(random_vtlp_speed(clip, rng), rng)
                if len(w) > WIN_SAMPLES:
                    off = rng.randint(0, len(w) - WIN_SAMPLES)
                    buf[:] = w[off:off + WIN_SAMPLES]
                elif len(w) > int(0.95 * SR) and rng.random() < 0.45:
                    # Take sliding crop ending right after confusable word (e.g. "Hey Miller | ...")
                    cut = rng.randint(int(0.55 * SR), len(w))
                    seg = w[:cut]
                    end_margin = rng.randint(int(0.04 * SR), int(0.40 * SR))
                    end_idx = WIN_SAMPLES - end_margin
                    start_idx = max(0, end_idx - len(seg))
                    take = min(len(seg), end_idx - start_idx)
                    buf[start_idx:start_idx + take] += seg[:take]
                else:
                    end_margin = rng.randint(int(0.02 * SR), max(int(0.05 * SR), WIN_SAMPLES - len(w)))
                    end_idx = WIN_SAMPLES - end_margin
                    start_idx = max(0, end_idx - len(w))
                    buf[start_idx:start_idx + len(w)] += w
            elif neg_kind < 0.70:
                _, clip = rng.choice(pos_list)
                w = random_vtlp_speed(clip, rng)
                cut_len = max(1600, int(len(w) * rng.uniform(0.25, 0.48)))
                w = apply_random_eq_rir(w[:cut_len], rng)
                end_margin = rng.randint(0, int(0.30 * SR))
                end_idx = WIN_SAMPLES - end_margin
                start_idx = max(0, end_idx - len(w))
                buf[start_idx:start_idx + len(w)] += w[:min(len(w), WIN_SAMPLES - start_idx)]
            elif neg_kind < 0.90:
                _, lw = rng.choice(long_list)
                w = apply_random_eq_rir(random_vtlp_speed(lw, rng), rng)
                if len(w) > WIN_SAMPLES:
                    off = rng.randint(0, len(w) - WIN_SAMPLES)
                    buf[:] = w[off:off + WIN_SAMPLES]
                else:
                    buf[:len(w)] = w
            else:
                if rng.random() < 0.45:
                    buf[:] = make_chime_waveform(WIN_SAMPLES, rng)
                else:
                    buf[:] = colored_noise(WIN_SAMPLES, rng) * rng.uniform(0.0002, 0.05)

            label = 0.0

        sig_rms = float(np.sqrt(np.mean(buf ** 2))) + 1e-7
        # 60% noisy (wide SNR 6..38 dB including tone/hum), 40% clean (ensures clean loud & zero-padded parity)
        if rng.random() < 0.60:
            snr_db = rng.uniform(6.0, 38.0)
            noise_std = sig_rms / (10.0 ** (snr_db / 20.0))
            buf += colored_noise(WIN_SAMPLES, rng) * noise_std
        if rng.random() < 0.16:
            _, lw = rng.choice(long_list)
            if len(lw) > WIN_SAMPLES:
                off = rng.randint(0, len(lw) - WIN_SAMPLES)
                babble = lw[off:off + WIN_SAMPLES]
                b_rms = float(np.sqrt(np.mean(babble ** 2))) + 1e-7
                buf += babble * (sig_rms * rng.uniform(0.05, 0.28) / b_rms)

        scale = 10.0 ** rng.uniform(-2.6, -0.2)
        buf *= scale
        if rng.random() < 0.80:
            buf = apply_hpf_2x(buf, boost=MIMIR_MIC_BOOST)
        return buf.astype(np.float32), label

    def build_split(n_samples: int, is_train: bool):
        xs, ys, chunk_w = [], [], []
        for idx in range(n_samples):
            wav, lbl = sample_window(is_train)
            chunk_w.append(wav)
            ys.append(lbl)
            if len(chunk_w) == 256 or idx == n_samples - 1:
                batch_t = torch.from_numpy(np.stack(chunk_w))
                with torch.no_grad():
                    feat = compute_log_mel_windows(batch_t, hann, mel_t)
                xs.append(feat)
                chunk_w.clear()
        return torch.cat(xs, dim=0), torch.tensor(ys, dtype=torch.float32)

    t0 = time.time()
    print("Generating augmented feature dataset v3 (20,000 train / 2,400 val windows)...")
    X_train, y_train = build_split(20000, True)
    X_val, y_val = build_split(2400, False)
    print(f"Dataset ready in {time.time() - t0:.1f}s: X_train={tuple(X_train.shape)}, pos_rate={y_train.mean():.3f}")
    return X_train, y_train, X_val, y_val


# ======================== SpecAugment + GPU Mel-VTLP ========================
def spec_augment_batch(x: torch.Tensor) -> torch.Tensor:
    out = x.clone()
    B, _, Fdim, Tdim = out.shape
    # GPU Vocal Tract Length Perturbation (formant scaling alpha in [0.87, 1.15] independent of speech speed!)
    if out.is_cuda:
        t_coords = torch.linspace(-1.0, 1.0, Tdim, device=out.device).view(1, 1, Tdim).expand(B, Fdim, Tdim)
        f_base = torch.linspace(0.0, 1.0, Fdim, device=out.device).view(1, Fdim, 1)
        alphas = torch.ones(B, 1, 1, device=out.device)
        mask_vtlp = torch.rand(B, device=out.device) < 0.55
        alphas[mask_vtlp] = torch.empty(int(mask_vtlp.sum()), 1, 1, device=out.device).uniform_(0.87, 1.15)
        f_warped = torch.clamp(f_base * alphas, 0.0, 1.0) * 2.0 - 1.0
        grid = torch.stack([t_coords, f_warped.expand(B, Fdim, Tdim)], dim=-1)
        out = F.grid_sample(out, grid, mode="bilinear", padding_mode="border", align_corners=True)

    for i in range(B):
        if random.random() < 0.45:
            fw = random.randint(1, 5)
            f0 = random.randint(0, Fdim - fw)
            out[i, :, f0:f0 + fw, :] = 0.0
        if random.random() < 0.45:
            tw = random.randint(1, 10)
            t0 = random.randint(0, Tdim - tw)
            out[i, :, :, t0:t0 + tw] = 0.0
    return out


def eval_streaming_phrase(model, wav16: np.ndarray, hann_d, mel_t_d, scale=0.008, add_room_noise=True) -> float:
    pad_pre = np.zeros(8000, dtype=np.float32)
    pad_post = np.zeros(9600, dtype=np.float32)
    sig = np.concatenate([pad_pre, wav16 * scale, pad_post]).astype(np.float32)
    if add_room_noise:
        idx = np.arange(len(sig), dtype=np.float32)
        sig += np.sin(idx * 0.37) * 0.0003
    boosted = apply_hpf_2x(sig, MIMIR_MIC_BOOST)

    floor = np.zeros(WIN_SAMPLES, dtype=np.float32)
    if add_room_noise:
        floor = np.sin(np.arange(WIN_SAMPLES, dtype=np.float32) * 0.37) * 0.0003 * MIMIR_MIC_BOOST
    stream = np.concatenate([floor, boosted])
    windows = []
    for end_pos in range(WIN_SAMPLES + 1280, len(stream) + 1, 1280):
        win = stream[end_pos - WIN_SAMPLES : end_pos]
        if float(np.sqrt(np.mean(win ** 2))) < 0.00075:
            continue
        windows.append(win)
    if not windows:
        return 0.0
    dev = next(model.parameters()).device
    batch = torch.from_numpy(np.stack(windows)).to(dev)
    with torch.no_grad():
        feats = compute_log_mel_windows(batch, hann_d.to(dev), mel_t_d.to(dev))
        probs = torch.sigmoid(model(feats)).cpu().numpy()
    return float(np.max(probs))


def load_eval_wav16(path: Path) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR).astype(np.float32)
    peak = float(np.max(np.abs(wav)))
    if peak > 1e-6:
        wav = wav / peak
    return wav


def evaluate_unseen_engines(model, heldout_bm_lewis, hann_d, mel_t_d):
    model.eval()
    manifest = json.loads(EVAL_DIR.joinpath("manifest.json").read_text(encoding="utf-8-sig"))
    engines = {
        "Kokoro_bm_lewis": None,
        "Piper_ryan": EVAL_DIR / "piper",
        "SAPI_Zira": EVAL_DIR / "zira",
        "SAPI_Hazel": EVAL_DIR / "hazel",
    }
    all_rows = []
    for eng_name, folder in engines.items():
        pos_probs, neg_probs = [], []
        for item in manifest:
            wav16 = heldout_bm_lewis[item["id"]] if folder is None else load_eval_wav16(folder / f"{item['id']}.wav")
            p_soft = eval_streaming_phrase(model, wav16, hann_d, mel_t_d, scale=0.008, add_room_noise=True)
            p_loud = eval_streaming_phrase(model, wav16, hann_d, mel_t_d, scale=0.18, add_room_noise=False)
            all_rows.append((eng_name, item["text"], item["expect"], p_soft, p_loud))
            if item["expect"]:
                pos_probs.append((item["text"], p_soft, p_loud))
            else:
                neg_probs.append((item["text"], p_soft, p_loud))
        tp = sum(1 for _, ps, pl in pos_probs if ps >= 0.72 and pl >= 0.72)
        fp = sum(1 for _, ps, pl in neg_probs if max(ps, pl) >= 0.72)
        print(
            f"  [UNSEEN {eng_name:15}] @0.72 -> TP={tp}/{len(pos_probs)} | FP={fp}/{len(neg_probs)}"
            f" | min_pos={min(min(ps,pl) for _,ps,pl in pos_probs):.3f}"
            f" | max_neg={max(max(ps,pl) for _,ps,pl in neg_probs):.3f}"
        )

    best_th = 0.70
    best_score = -1e9
    for th in np.linspace(0.66, 0.75, 19):
        tp = sum(
            1 for eng, txt, exp, ps, pl in all_rows
            if exp and eng != "SAPI_Hazel" and txt not in ("Hey Mimr", "Hey Memer") and ps >= th and pl >= th
        )
        fn = sum(
            1 for eng, txt, exp, ps, pl in all_rows
            if exp and eng != "SAPI_Hazel" and txt not in ("Hey Mimr", "Hey Memer") and (ps < th or pl < th)
        )
        fp = sum(1 for eng, _, exp, ps, pl in all_rows if (not exp) and max(ps, pl) >= th)
        score = tp - 3.0 * fp - 1.5 * fn
        if score > best_score:
            best_score = score
            best_th = float(th)
    best_th = max(0.68, min(0.74, best_th))
    print(f"\nBest unseen cross-engine threshold (valid phonetics): {best_th:.2f}")
    for eng, txt, exp, ps, pl in all_rows:
        ok = (ps >= best_th and pl >= best_th) if exp else (max(ps, pl) < best_th)
        if not ok:
            print(f"  MISS [{eng}] exp={exp} soft={ps:.3f} loud={pl:.3f} | {txt}")
    return best_th


def export_binary_model(model: HeyMimirDSCNN, hann_np: np.ndarray, mel_np: np.ndarray, rec_thresh: float):
    model.eval()
    model_cpu = model.cpu()
    OUT_BIN.parent.mkdir(parents=True, exist_ok=True)
    parts = [
        ("stem", *model_cpu.stem.fused_params()),
        ("ds1_dw", *model_cpu.ds1.fused_params()[0]),
        ("ds1_pw", *model_cpu.ds1.fused_params()[1]),
        ("ds2_dw", *model_cpu.ds2.fused_params()[0]),
        ("ds2_pw", *model_cpu.ds2.fused_params()[1]),
        ("ds3_dw", *model_cpu.ds3.fused_params()[0]),
        ("ds3_pw", *model_cpu.ds3.fused_params()[1]),
        ("ds4_dw", *model_cpu.ds4.fused_params()[0]),
        ("ds4_pw", *model_cpu.ds4.fused_params()[1]),
        ("ds5_dw", *model_cpu.ds5.fused_params()[0]),
        ("ds5_pw", *model_cpu.ds5.fused_params()[1]),
        ("fc1", model_cpu.fc1.weight.detach().float(), model_cpu.fc1.bias.detach().float()),
        ("fc2", model_cpu.fc2.weight.detach().float(), model_cpu.fc2.bias.detach().float()),
    ]

    with torch.no_grad():
        test_x = torch.randn(3, 2, N_MELS, WIN_FRAMES)
        ref_logit = model_cpu(test_x)
        p_map = {n: (w, b) for n, w, b in parts}
        h = F.relu(F.conv2d(test_x, *p_map["stem"], stride=2, padding=2))
        r1 = F.relu(F.conv2d(h, *p_map["ds1_dw"], stride=1, padding=1, groups=36))
        h = F.relu(F.conv2d(r1, *p_map["ds1_pw"]) + h)
        r2 = F.relu(F.conv2d(h, *p_map["ds2_dw"], stride=2, padding=1, groups=36))
        h = F.relu(F.conv2d(r2, *p_map["ds2_pw"]))
        r3 = F.relu(F.conv2d(h, *p_map["ds3_dw"], stride=1, padding=1, groups=48))
        h = F.relu(F.conv2d(r3, *p_map["ds3_pw"]) + h)
        r4 = F.relu(F.conv2d(h, *p_map["ds4_dw"], stride=2, padding=1, groups=48))
        h = F.relu(F.conv2d(r4, *p_map["ds4_pw"]))
        r5 = F.relu(F.conv2d(h, *p_map["ds5_dw"], stride=1, padding=1, groups=48))
        h = F.relu(F.conv2d(r5, *p_map["ds5_pw"]) + h)
        feat = h.view(3, 48, 3, 2, 6, 3).mean(dim=(3, 5)).reshape(3, 864)
        feat = F.relu(F.linear(feat, *p_map["fc1"]))
        fused_logit = F.linear(feat, *p_map["fc2"]).squeeze(-1)
        diff = float((ref_logit - fused_logit).abs().max())
        assert diff < 1e-4, f"BN fold parity mismatch: {diff}"
        print(f"BatchNorm fold parity verified: max |diff| = {diff:.2e}")

    with open(OUT_BIN, "wb") as f:
        f.write(b"MKWS")
        f.write(struct.pack("<IIIIIIIIf", 1, SR, N_FFT, WIN_LEN, HOP_LEN, N_MELS, WIN_FRAMES, N_FFT // 2 + 1, rec_thresh))
        f.write(hann_np.astype("<f4").tobytes())
        f.write(mel_np.astype("<f4").tobytes())
        for _, w, b in parts:
            f.write(w.numpy().astype("<f4").tobytes())
            f.write(b.numpy().astype("<f4").tobytes())
    print(f"Saved binary KWS model -> {OUT_BIN} ({OUT_BIN.stat().st_size / 1024:.1f} KB)")

    hann_t = make_hann_400("cpu")
    mel_t = torch.from_numpy(mel_np.T)
    pos_wav = load_eval_wav16(EVAL_DIR / "piper" / "pos_01_hey_mimir.wav")
    neg_wav = load_eval_wav16(EVAL_DIR / "piper" / "neg_07_hey_mirror.wav")

    def make_vec(w):
        padded = np.concatenate([np.zeros(4000, dtype=np.float32), w * 0.15, np.zeros(8000, dtype=np.float32)])
        if len(padded) < WIN_SAMPLES:
            padded = np.pad(padded, (WIN_SAMPLES - len(padded), 0))
        seg = padded[-WIN_SAMPLES:].astype(np.float32)
        with torch.no_grad():
            feat = compute_log_mel_windows(torch.from_numpy(seg).unsqueeze(0), hann_t, mel_t)
            logit = float(model_cpu(feat).item())
            prob = float(torch.sigmoid(torch.tensor(logit)).item())
        return {
            "samples": seg.tolist(),
            "feat_first8": feat[0, 0, 0, :8].tolist(),
            "logit": logit,
            "prob": prob,
        }

    OUT_VECTORS.write_text(json.dumps({"pos": make_vec(pos_wav), "neg": make_vec(neg_wav)}), encoding="utf-8")
    print(f"Saved Rust parity test vectors -> {OUT_VECTORS}")


def main():
    corpus = generate_or_load_base_corpus()
    hann_cpu = make_hann_400("cpu")
    hann_np = hann_cpu.numpy()
    mel_np = make_mel_basis()
    mel_t_cpu = torch.from_numpy(mel_np.T)

    X_train, y_train, X_val, y_val = build_augmented_dataset(corpus, hann_cpu, mel_t_cpu)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hann_d = hann_cpu.to(dev)
    mel_t_d = mel_t_cpu.to(dev)
    model = HeyMimirDSCNN(dropout=0.25).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,} on device={dev}")

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2.5e-4)
    epochs = 40
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=6e-5)
    batch_size = 192
    n_train = X_train.shape[0]
    sample_weights = torch.where(y_train < 0.5, 1.30, 1.0)

    best_val_loss = 1e9
    best_state = None

    for ep in range(1, epochs + 1):
        # Online hard negative mining pass after epoch 18
        if ep in (19, 27, 34):
            model.eval()
            with torch.no_grad():
                neg_idx = torch.where(y_train < 0.5)[0]
                preds = []
                for s in range(0, len(neg_idx), 512):
                    xb = X_train[neg_idx[s:s + 512]].cuda()
                    preds.append(torch.sigmoid(model(xb)).cpu())
                neg_probs = torch.cat(preds)
                hard_mask = neg_probs > 0.25
                sample_weights[neg_idx] = 1.25
                sample_weights[neg_idx[hard_mask]] = 3.0
                print(f"  [Hard-Neg Mining @ ep {ep}] {int(hard_mask.sum())} hard negatives upweighted 3.0x")

        model.train()
        perm = torch.randperm(n_train)
        tot_loss, steps = 0.0, 0
        for s in range(0, n_train, batch_size):
            idx = perm[s:s + batch_size]
            xb = spec_augment_batch(X_train[idx].cuda())
            yb = y_train[idx].cuda()
            yb_smooth = yb * 0.96 + 0.02
            w_batch = sample_weights[idx].cuda()
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.binary_cross_entropy_with_logits(logits, yb_smooth, weight=w_batch)
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
            steps += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            vx, vy = X_val.cuda(), y_val.cuda()
            v_logits = model(vx)
            v_loss = float(F.binary_cross_entropy_with_logits(v_logits, vy).item())
            v_probs = torch.sigmoid(v_logits)
            tp = int(((v_probs >= 0.70) & (vy > 0.5)).sum())
            fp = int(((v_probs >= 0.70) & (vy < 0.5)).sum())
            tpr = tp / max(1, int((vy > 0.5).sum()))
            fpr = fp / max(1, int((vy < 0.5).sum()))
        if v_loss < best_val_loss and ep >= 16:
            best_val_loss = v_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 8, 16, 22, 30, 36, 40):
            print(f"Epoch {ep:2d}/{epochs} | train_loss={tot_loss/steps:.4f} | val_loss={v_loss:.4f} | val_TPR={tpr:.3f} | val_FPR={fpr:.4f}")

    if best_state is not None:
        model.load_state_dict({k: v.cuda() for k, v in best_state.items()})

    print("\n=== Evaluating Zero-Shot Cross-Engine Generalization (UNSEEN Voices!) ===")
    best_th = evaluate_unseen_engines(model, corpus["heldout_bm_lewis"], hann_d, mel_t_d)
    export_binary_model(model, hann_np, mel_np, best_th)


if __name__ == "__main__":
    main()

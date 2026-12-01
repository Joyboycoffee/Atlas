"""
Mimir Local Neural Voice Server (Kokoro-82M British Base + MimirV3 RVC v2 + RMVPE on CUDA).
100% local on 127.0.0.1:9878 — zero cloud calls.
"""

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import faiss
import librosa
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from kokoro import KPipeline
from safetensors.torch import load_file
from scipy import signal
from scipy.signal import resample_poly
from transformers import HubertModel

SERVER_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SERVER_DIR)
sys.path.insert(0, SERVER_DIR)

from rvc_lib.models import SynthesizerTrnMs768NSFsid
from rvc_lib.rmvpe import E2E, MelSpectrogram


def change_rms(data1: np.ndarray, sr1: int, data2: np.ndarray, sr2: int, rate: float = 0.25) -> np.ndarray:
    rms1 = librosa.feature.rms(y=data1, frame_length=sr1 // 2 * 2, hop_length=sr1 // 2)
    rms2 = librosa.feature.rms(y=data2, frame_length=sr2 // 2 * 2, hop_length=sr2 // 2)
    t1 = F.interpolate(torch.from_numpy(rms1).unsqueeze(0), size=data2.shape[0], mode="linear").squeeze().numpy()
    t2 = F.interpolate(torch.from_numpy(rms2).unsqueeze(0), size=data2.shape[0], mode="linear").squeeze().numpy()
    t2 = np.maximum(t2, 1e-6)
    env = np.power(np.maximum(t1, 1e-6), 1.0 - rate) * np.power(t2, rate - 1.0)
    return (data2 * env).astype(np.float32)


class MimirVoiceEngine:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.is_half = self.device == "cuda"
        self.lock = threading.Lock()

        t0 = time.time()
        print(f"[MimirTTS] Initializing on {self.device} (half={self.is_half})...", flush=True)
        self.pipe = KPipeline(lang_code="b", device=self.device, repo_id="hexgrad/Kokoro-82M")

        self.hubert = HubertModel.from_pretrained("lengyue233/content-vec-best").to(self.device).eval()
        if self.is_half:
            self.hubert = self.hubert.half()

        rmvpe_path = hf_hub_download("safe-models/RMVPE", "model.safetensors")
        self.rmvpe_model = E2E(4, 1, (2, 2))
        self.rmvpe_model.load_state_dict(load_file(rmvpe_path))
        self.rmvpe_model = self.rmvpe_model.to(self.device).eval()
        if self.is_half:
            self.rmvpe_model = self.rmvpe_model.half()

        self.mel_extractor = MelSpectrogram(self.is_half, 128, 16000, 1024, 160, None, 30, 8000).to(self.device)
        self.cents_mapping = np.pad(20 * np.arange(360) + 1997.3794084376191, (4, 4))

        ckpt_path = os.path.join(BASE_DIR, "models", "mimir-rvc", "MimirV3_660e_25740s.pth")
        index_path = os.path.join(BASE_DIR, "models", "mimir-rvc", "added_MimirV3_v2.index")
        cpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.tgt_sr = cpt["config"][-1]
        cpt["config"][-3] = cpt["weight"]["emb_g.weight"].shape[0]
        self.net_g = SynthesizerTrnMs768NSFsid(*cpt["config"], is_half=self.is_half)
        del self.net_g.enc_q
        self.net_g.load_state_dict(cpt["weight"], strict=False)
        self.net_g = self.net_g.to(self.device).eval()
        if self.is_half:
            self.net_g = self.net_g.half()

        self.index = faiss.read_index(index_path)
        self.big_npy = self.index.reconstruct_n(0, self.index.ntotal)
        self.bh, self.ah = signal.butter(N=5, Wn=48, btype="high", fs=16000)

        # Warmup CUDA kernels
        _ = self.synthesize("Ready.")
        print(f"[MimirTTS] Ready in {time.time() - t0:.2f}s (sr={self.tgt_sr})", flush=True)

    def _rmvpe_f0(self, audio_16k: np.ndarray, thred: float = 0.03) -> np.ndarray:
        with torch.no_grad():
            t = torch.from_numpy(audio_16k).float().to(self.device).unsqueeze(0)
            mel = self.mel_extractor(t, center=True)
            n_frames = mel.shape[-1]
            n_pad = 32 * ((n_frames - 1) // 32 + 1) - n_frames
            if n_pad > 0:
                mel = F.pad(mel, (0, n_pad), mode="constant")
            mel = mel.half() if self.is_half else mel.float()
            hidden = self.rmvpe_model(mel)[:, :n_frames].squeeze(0).float().cpu().numpy()
        center = np.argmax(hidden, axis=1)
        salience = np.pad(hidden, ((0, 0), (4, 4)))
        center += 4
        idx = np.arange(salience.shape[0])[:, None]
        offs = center[:, None] + np.arange(-4, 5)[None, :]
        todo_sal = salience[idx, offs]
        todo_cen = self.cents_mapping[offs]
        wsum = np.sum(todo_sal, axis=1) + 1e-12
        devided = np.sum(todo_sal * todo_cen, axis=1) / wsum
        maxx = np.max(salience, axis=1)
        devided[maxx <= thred] = 0
        f0 = 10 * (2 ** (devided / 1200))
        f0[f0 == 10] = 0
        return f0

    def synthesize(self, text: str, f0_up_key: int = -1, index_rate: float = 0.78, speed: float = 0.95) -> bytes:
        text = text.strip()
        if not text:
            return b""
        with self.lock:
            chunks = [audio for _, _, audio in self.pipe(text, voice="bm_lewis", speed=speed)]
            if not chunks:
                return b""
            audio_in = np.concatenate(chunks).astype(np.float32)

            audio_16k = resample_poly(audio_in, 2, 3).astype(np.float32)
            audio_16k = signal.filtfilt(self.bh, self.ah, audio_16k).astype(np.float32)

            sr, window, x_pad = 16000, 160, 1
            t_pad, t_pad_tgt = sr * x_pad, self.tgt_sr * x_pad
            audio_pad = np.pad(audio_16k, (t_pad, t_pad), mode="reflect")
            p_len = audio_pad.shape[0] // window

            f0 = self._rmvpe_f0(audio_pad, thred=0.03)
            f0 *= pow(2, f0_up_key / 12)
            f0bak = f0.copy()
            f0_mel_min = 1127 * np.log(1 + 50 / 700)
            f0_mel_max = 1127 * np.log(1 + 1100 / 700)
            f0_mel = 1127 * np.log(1 + f0 / 700)
            f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * 254 / (f0_mel_max - f0_mel_min) + 1
            f0_mel[f0_mel <= 1] = 1
            f0_mel[f0_mel > 255] = 255
            f0_coarse = np.rint(f0_mel).astype(np.int32)
            pitch = torch.tensor(f0_coarse[:p_len], device=self.device).unsqueeze(0).long()
            pitchf = torch.tensor(f0bak[:p_len].astype(np.float32), device=self.device).unsqueeze(0).float()

            feats_in = torch.from_numpy(audio_pad).to(self.device).view(1, -1)
            feats_in = feats_in.half() if self.is_half else feats_in.float()
            with torch.no_grad():
                feats = self.hubert(feats_in).last_hidden_state
            feats0 = feats.clone()

            npy = feats[0].float().cpu().numpy()
            score, ix = self.index.search(npy, k=8)
            weight = np.square(1 / np.maximum(score, 1e-6))
            weight /= weight.sum(axis=1, keepdims=True)
            npy = np.sum(self.big_npy[ix] * np.expand_dims(weight, axis=2), axis=1)
            if self.is_half:
                npy = npy.astype("float16")
            feats = torch.from_numpy(npy).unsqueeze(0).to(self.device) * index_rate + (1 - index_rate) * feats

            feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
            feats0 = F.interpolate(feats0.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
            if feats.shape[1] < p_len:
                p_len = feats.shape[1]
                pitch, pitchf = pitch[:, :p_len], pitchf[:, :p_len]

            pitchff = pitchf.clone()
            pitchff[pitchf > 0] = 1
            pitchff[pitchf < 1] = 0.33
            pitchff = pitchff.unsqueeze(-1)
            feats = (feats * pitchff + feats0 * (1 - pitchff)).to(feats0.dtype)

            sid = torch.tensor([0], device=self.device).long()
            p_len_t = torch.tensor([p_len], device=self.device).long()
            with torch.no_grad():
                audio_out = self.net_g.infer(feats, p_len_t, pitch, pitchf, sid)[0][0, 0].data.cpu().float().numpy()

            audio_out = audio_out[t_pad_tgt:-t_pad_tgt]
            if audio_out.size > 0 and audio_16k.size > 0:
                audio_out = change_rms(audio_16k, 16000, audio_out, self.tgt_sr, rate=0.25)

            pk = np.max(np.abs(audio_out)) if audio_out.size else 0.0
            if pk > 1e-5:
                audio_out = audio_out * (0.86 / pk)

            pcm16 = (np.clip(audio_out, -0.99, 0.99) * 32767.0).astype(np.int16)
            return pcm16.tobytes()


ENGINE: MimirVoiceEngine | None = None
SHUTDOWN_EVENT = threading.Event()


class TtsHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path == "/health":
            body = json.dumps({
                "ok": True,
                "assistant": "Mimir",
                "sr": ENGINE.tgt_sr if ENGINE else 32000,
                "device": ENGINE.device if ENGINE else "cpu",
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        if self.path == "/shutdown":
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            SHUTDOWN_EVENT.set()
            return

        if self.path == "/tts":
            try:
                data = json.loads(raw.decode("utf-8"))
                text = data.get("text", "")
                pcm = ENGINE.synthesize(text) if ENGINE else b""
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("X-Sample-Rate", str(ENGINE.tgt_sr if ENGINE else 32000))
                self.send_header("Content-Length", str(len(pcm)))
                self.end_headers()
                self.wfile.write(pcm)
            except Exception as e:
                err = json.dumps({"ok": False, "error": str(e)}).encode()
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
            return

        self.send_response(404)
        self.end_headers()


def main():
    global ENGINE
    port = int(os.environ.get("MIMIR_VOICE_PORT", "9878"))
    ENGINE = MimirVoiceEngine()
    server = ThreadingHTTPServer(("127.0.0.1", port), TtsHandler)
    server.timeout = 0.5
    print(f"[MimirTTS] Listening on http://127.0.0.1:{port}", flush=True)
    while not SHUTDOWN_EVENT.is_set():
        server.handle_request()
    server.server_close()


if __name__ == "__main__":
    main()

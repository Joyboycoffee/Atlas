# Mimir

Native Windows Rust voice assistant (`mimir.exe`) integrated with a local RTX 3070 GPU Mimir neural voice server (`Kokoro-82M` + `MimirV3` RVC v2 + `RMVPE`), Home Assistant, Groq ultra-fast cloud AI (`whisper-large-v3-turbo` + `qwen/qwen3.8-27b` with automatic model fallback), zero-cloud local Nectar Link notification & OTP reader, and low-CPU offline `"Hey Mimir"` wake-word spotting (`Vosk`).

## Features
- **Authentic Human Mimir Voice (`God of War`)**: Runs 100% locally on your NVIDIA RTX 3070 (`voice_server/mimir_tts_server.py` on `:9878`) combining natural British storytelling prosody (`Kokoro-82M` `bm_lewis`) with the 660-epoch `MimirV3` RVC v2 voice model (`MimirV3_660e_25740s.pth` + `added_MimirV3_v2.index`) and `RMVPE` pitch extraction (~0.3s synthesis, automatic Piper fallback).
- **Zero-False-Trigger `"Hey Mimir"` Wake Word**: Uses `libvosk` strict confidence gating paired with phonetic distractor traps, adaptive WASAPI AGC, and a rolling pre-buffer to capture one-breath commands seamlessly.
- **Live Endless Conversation (`Advanced Mode`) & Zero-Cloud Private Mode**: Say `"Hey Mimir, turn on advanced mode"` for continuous wake-word-free conversation, or `"Hey Mimir, turn on offline private mode"` for 100% offline Vosk STT + local control.
- **Safe Windows PC & Media Control (`pc_control`)**: Opens Brave, websites, YouTube searches, personalized YouTube Music (`music.youtube.com` with autoplay), Spotify playback resumption, installed Steam/Riot/HoYoPlay/Start Menu apps & games (never closes games), sound devices, volume, Bluetooth/Wi-Fi, and live PC stats.
- **Home Assistant, Telemetry (`:9877`) & On-Demand Antigravity Bridge**: Controls smart-home devices, exposes live CPU/RAM/GPU telemetry, and reads Antigravity prompt replies strictly when asked (*"What did Antigravity say?"*).

## Build & Run
```powershell
cd rust_mimir
cargo build --release
copy target\release\mimir.exe ..\mimir.exe
```
Or run `.\start_mimir.ps1`.

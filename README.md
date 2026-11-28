# Atlas

Native Windows Rust voice assistant (`atlas.exe`) integrated with Home Assistant, Groq ultra-fast cloud AI (`whisper-large-v3-turbo` + `qwen/qwen3.8-27b` with automatic model fallback), offline neural male speech synthesis (`Piper` `en_US-ryan-medium`), and low-CPU offline `"Arise Atlas"` wake-word spotting (`Vosk`).

## Features
- **Zero Linux / Zero Docker / Zero Heavy Local GPU Models:** Runs natively as a ~2.5 MB Win32 tray binary (~100 MB idle RAM, `< 0.3%` idle CPU) with no local VRAM load.
- **Zero-False-Trigger `"Arise Atlas"` Wake Word:** Uses `libvosk` strict two-word sequence + word confidence gating paired with common distractor traps (`["arise atlas", "arise", "atlas", "hey", ... , "[unk]"]`), adaptive WASAPI AGC, and a rolling pre-buffer to capture one-breath commands seamlessly.
- **Native WASAPI Audio:** Captures from USB microphone at 48 kHz (3:1 decimation to 16 kHz) and plays chimes/speech cleanly via Windows WASAPI, including tuned phonetic pronunciation (`Gourav` -> `Gawruv`).
- **Full Safe Windows PC Control (`pc_control`):**
  - Open installed Steam / Riot / HoYoPlay / Start Menu games & apps dynamically (explicitly prevents closing games)
  - Inspect & switch default Windows sound devices, set exact volume (`0–100%`), mute/unmute, and media keys
  - Inspect & toggle Bluetooth and Wi-Fi radios, connect saved Wi-Fi SSIDs, and list active network adapters & connected HID/USB devices
  - Adjust window opacity (`set_window_transparency`), Windows transparency effects, always-on-top, focus/minimize/maximize, lock screen, screen off, and live PC stats
- **Home Assistant & Telemetry Server (`:9877`):** Controls smart-home devices (`ha_call_service`), exposes `GET /status` live PC CPU/RAM/GPU/uptime telemetry for Home Assistant, and triggers a cancellable 10s PC + HP server `good_night` shutdown routine.

## Setup
1. Copy `.env.example` to `.env` and fill in `HA_URL`, `HA_TOKEN`, and `GROQ_API_KEY`.
2. Download runtime dependencies into this directory:
   - `vosk-model-small-en-in-0.4` into `models/vosk-model-small-en-in-0.4` (plus `libvosk.dll` + MinGW runtime DLLs beside `atlas.exe`).
   - `piper.exe` into `piper/piper/` and `en_US-ryan-medium.onnx` (+ `.json`) into `models/piper-ryan/`.
3. Build:
   ```powershell
   cd rust_atlas
   cargo build --release
   copy target\release\atlas.exe ..\atlas.exe
   ```

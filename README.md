# Atlas

Native Windows Rust voice assistant (`atlas.exe`) integrated with Home Assistant, Groq ultra-fast inference (`whisper-large-v3-turbo` + `qwen/qwen3.8-27b`), optional on-demand local RTX GPU fallback (`llama.cpp` Vulkan), offline neural male speech synthesis (`Piper` `en_US-ryan-medium`), and offline Indian/US/UK English `"Atlas"` wake-word detection (`Vosk`).

## Features
- **Zero Linux / Zero Docker / Minimal RAM:** Runs natively as a single ~2.5 MB Win32 tray binary (~70 MB idle RAM, `< 0.2%` idle CPU).
- **Reliable `"Atlas"` / `"Hey Atlas"` Wake Word:** Uses `libvosk` constrained grammar `["atlas", "hey atlas", "[unk]"]` paired with adaptive WASAPI microphone AGC.
- **Native WASAPI Audio:** Captures from USB microphone at 48 kHz (clean 3:1 decimation to 16 kHz) and plays chimes/speech directly over the default Windows WASAPI output device.
- **Natural Male Voice (Offline):** Uses `Piper` (`en_US-ryan-medium`) at 22.05 kHz.
- **Smart Home & Routines:** Controls Home Assistant entities (`ha_call_service`), answers live sunrise/sunset, 5-day forecast, HPSEBL bill/units, and server/PC telemetry, and runs a cancellable 10s PC + HP server `good_night` shutdown routine.

## Setup
1. Copy `.env.example` to `.env` and fill in `HA_URL`, `HA_TOKEN`, and `GROQ_API_KEY`.
2. Download required runtime dependencies into this directory:
   - `vosk-model-small-en-in-0.4` into `models/vosk-model-small-en-in-0.4` (plus `libvosk.dll` + MinGW runtime DLLs beside `atlas.exe`).
   - `piper.exe` into `piper/piper/` and `en_US-ryan-medium.onnx` (+ `.json`) into `models/piper-ryan/`.
   - *(Optional local fallback)* `llama-server.exe` into `llama/` and `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` into `models/`.
3. Build:
   ```powershell
   cd rust_atlas
   cargo build --release
   copy target\release\atlas.exe ..\atlas.exe
   ```

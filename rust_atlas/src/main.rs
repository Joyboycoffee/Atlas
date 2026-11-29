#![windows_subsystem = "windows"]
//! Jarvis — Ultra-light native Windows Rust voice assistant with "Jarvis" / "Hey Jarvis"
//! wake words, continuous live Advanced Conversation Mode, speaker self-echo cancellation,
//! PC telemetry server (:9877), Home Assistant bridge, and safe Windows PC control.

mod audio;
mod brain;
mod ha;
mod nectar;
mod pc;
mod vosk;

use audio::{
    build_chime_samples, build_soft_pip, drain_mic, floats_to_wav16k, is_self_echo,
    open_wasapi_16k, play_f32_wasapi, record_command_raw, record_command_raw_opts,
    speak_piper_ryan, SoftMicAgc,
};
#[cfg(test)]
use brain::strip_wake_prefix;
use brain::{groq_stt, JarvisBrain};
use ha::HaClient;
use pc::{execute_pc_action, get_telemetry_snapshot};
use vosk::VoskWakeSpotter;

use std::collections::{HashMap, VecDeque};
use std::fs::OpenOptions;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{GetLastError, HANDLE, HWND, LPARAM, LRESULT, POINT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::{
    CreateBitmap, CreateBrushIndirect, CreateCompatibleBitmap, CreateCompatibleDC, CreatePen,
    DeleteDC, DeleteObject, Ellipse, FillRect, SelectObject, LOGBRUSH, PS_SOLID,
};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::Shell::{
    Shell_NotifyIconW, NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NIM_MODIFY,
    NOTIFYICONDATAW,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CreateIconIndirect, CreatePopupMenu, CreateWindowExW, DefWindowProcW,
    DestroyIcon, DestroyMenu, DestroyWindow, DispatchMessageW, GetCursorPos, GetMessageW,
    GetSystemMetrics, LoadImageW, MessageBoxW, PostMessageW, PostQuitMessage, RegisterClassW,
    SetForegroundWindow, TrackPopupMenu, TranslateMessage, HICON, ICONINFO, IDOK, IMAGE_ICON,
    LR_DEFAULTCOLOR, MB_ICONWARNING, MB_OK, MB_SYSTEMMODAL, MF_CHECKED, MF_SEPARATOR, MF_STRING,
    MF_UNCHECKED, MSG, SM_CXSMICON, SM_CYSMICON, TPM_BOTTOMALIGN, TPM_LEFTALIGN, WM_APP,
    WM_COMMAND, WM_DESTROY, WM_LBUTTONDBLCLK, WM_RBUTTONUP, WNDCLASSW,
};

#[link(name = "kernel32")]
extern "system" {
    fn CreateMutexW(
        lpMutexAttributes: *const std::ffi::c_void,
        bInitialOwner: i32,
        lpName: *const u16,
    ) -> HANDLE;
}

const CREATE_NO_WINDOW: u32 = 0x08000000;
const WM_TRAYICON: u32 = WM_APP + 1;
const WM_UPDATE_TRAY_TIP: u32 = WM_APP + 2;
const ID_LISTEN_NOW: usize = 1001;
const ID_TOGGLE_ADVANCED: usize = 1002;
const ID_OPEN_HA: usize = 1003;
const ID_TOGGLE_PRIVATE: usize = 1004;
const ID_OPEN_LOG: usize = 1005;
const ID_EXIT: usize = 1006;

struct SharedState {
    status: Mutex<String>,
    mic_name: Mutex<String>,
    last_backend: Mutex<String>,
    stop: AtomicBool,
    manual_trigger: AtomicBool,
    advanced_mode: AtomicBool,
    private_mode: AtomicBool,
    base_dir: PathBuf,
    ha_url: String,
    hwnd: Mutex<usize>,
}

fn log_line(base: &Path, msg: &str) {
    let line = format!("[{}] {}\n", HaClient::now_ist_string(), msg);
    println!("{}", line.trim_end());
    let log_path = base.join("jarvis.log");
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&log_path) {
        let _ = f.write_all(line.as_bytes());
    }
}

fn load_env(path: &Path) -> HashMap<String, String> {
    let mut map = HashMap::new();
    if let Ok(txt) = std::fs::read_to_string(path) {
        for line in txt.lines() {
            let t = line.trim_start_matches('\u{feff}').trim();
            if t.is_empty() || t.starts_with('#') {
                continue;
            }
            if let Some((k, v)) = t.split_once('=') {
                map.insert(k.trim().to_string(), v.trim().to_string());
            }
        }
    }
    map
}

fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn run_goodnight(ssh_alias: &str, base: &Path) {
    let _ = Command::new("shutdown.exe")
        .args(["/s", "/t", "10", "/c", "Jarvis Good Night: Shutting down PC in 10 seconds."])
        .creation_flags(CREATE_NO_WINDOW)
        .spawn();

    std::thread::spawn(|| {
        let title = to_wide("Jarvis - Good Night Countdown (10s)");
        let msg = to_wide("Good Night!\n\nYour PC will shut down in 10 seconds.\nClick OK to CANCEL shutdown.");
        let res = unsafe {
            MessageBoxW(
                0 as HWND,
                msg.as_ptr(),
                title.as_ptr(),
                MB_OK | MB_ICONWARNING | MB_SYSTEMMODAL,
            )
        };
        if res == IDOK {
            let _ = Command::new("shutdown.exe")
                .args(["/a"])
                .creation_flags(CREATE_NO_WINDOW)
                .spawn();
        }
    });

    if !ssh_alias.is_empty() {
        let _ = Command::new("ssh")
            .args([
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=4",
                ssh_alias,
                "sudo",
                "systemctl",
                "poweroff",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .spawn();
    }
    log_line(base, "Good Night triggered (10s PC timer + HP server poweroff).");
}

fn set_tray_tip(hwnd: HWND, state: &SharedState) {
    let st = state.status.lock().unwrap().clone();
    let adv = state.advanced_mode.load(Ordering::Relaxed);
    let priv_on = state.private_mode.load(Ordering::Relaxed);
    let tip = match (priv_on, adv) {
        (true, true) => format!("Jarvis [PRIVATE + ADV] ({})", st),
        (true, false) => format!("Jarvis [PRIVATE OFFLINE] ({})", st),
        (false, true) => format!("Jarvis [ADVANCED LIVE] ({})", st),
        (false, false) => format!("Jarvis ({})", st),
    };
    let mut nid: NOTIFYICONDATAW = unsafe { std::mem::zeroed() };
    nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
    nid.hWnd = hwnd;
    nid.uID = 1;
    nid.uFlags = NIF_TIP;
    for (dst, src) in nid.szTip.iter_mut().zip(tip.encode_utf16().take(127)) {
        *dst = src;
    }
    unsafe { Shell_NotifyIconW(NIM_MODIFY, &nid) };
}

fn start_health_http(port: u16, shared: Arc<SharedState>) {
    let _ = get_telemetry_snapshot(true, "", "");
    std::thread::spawn(move || {
        let addr = format!("0.0.0.0:{}", port);
        if let Ok(listener) = TcpListener::bind(&addr) {
            for stream in listener.incoming().flatten() {
                let mut s = stream;
                let _ = s.set_read_timeout(Some(Duration::from_millis(350)));
                let _ = s.set_write_timeout(Some(Duration::from_millis(500)));
                let mut buf = [0u8; 512];
                let _ = s.read(&mut buf);
                let mic = shared.mic_name.lock().unwrap().clone();
                let backend = shared.last_backend.lock().unwrap().clone();
                let mut snap = get_telemetry_snapshot(true, &mic, &backend);
                snap["state"] = serde_json::json!(*shared.status.lock().unwrap());
                snap["advanced_mode"] =
                    serde_json::json!(shared.advanced_mode.load(Ordering::Relaxed));
                snap["private_mode"] =
                    serde_json::json!(shared.private_mode.load(Ordering::Relaxed));
                snap["nectar_link"] = nectar::nectar_health_summary();
                let body = snap.to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = s.write_all(resp.as_bytes());
            }
        }
    });
}

fn normalize_peak(samples: &[f32]) -> Vec<f32> {
    let peak = samples.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    let gain = if peak > 1e-6 {
        (0.70 / peak).clamp(1.0, 80.0)
    } else {
        1.0
    };
    samples
        .iter()
        .map(|&s| (s * gain).clamp(-0.98, 0.98))
        .collect()
}

fn voice_worker(shared: Arc<SharedState>, env: HashMap<String, String>) {
    let base = &shared.base_dir;
    let vosk_model_dir = base.join("models\\vosk-model-small-en-in-0.4");
    let piper_exe = base.join("piper\\piper\\piper.exe").to_string_lossy().to_string();
    let ryan_onnx = base
        .join("models\\piper-ryan\\en_US-ryan-medium.onnx")
        .to_string_lossy()
        .to_string();

    let mut spotter = match VoskWakeSpotter::new(base, &vosk_model_dir) {
        Ok(s) => s,
        Err(e) => {
            log_line(base, &format!("FATAL Vosk init failed: {}", e));
            return;
        }
    };

    let ha_url = env
        .get("HA_URL")
        .cloned()
        .unwrap_or_else(|| "http://192.168.1.50:8123".into());
    let ha_token = env.get("HA_TOKEN").cloned().unwrap_or_default();
    let groq_key = env.get("GROQ_API_KEY").cloned().unwrap_or_default();
    let ssh_alias = env
        .get("SSH_SERVER_ALIAS")
        .cloned()
        .unwrap_or_else(|| "server".into());

    let mut brain = JarvisBrain::new(groq_key.clone(), HaClient::new(ha_url, ha_token));
    let wake_chime = build_chime_samples(587.33, 880.00);
    let done_chime = build_chime_samples(659.25, 440.00);
    let soft_pip = build_soft_pip();
    let mut agc = SoftMicAgc::new();

    let update_status = |st: &str| {
        *shared.status.lock().unwrap() = st.to_string();
        let h = *shared.hwnd.lock().unwrap();
        if h != 0 {
            unsafe {
                PostMessageW(h as HWND, WM_UPDATE_TRAY_TIP, 0, 0);
            }
        }
    };

    let mut last_tts_reply = String::new();
    let mut last_tts_end = Instant::now() - Duration::from_secs(60);
    let mut adv_idle_start = Instant::now();

    while !shared.stop.load(Ordering::Relaxed) {
        let mic = match open_wasapi_16k() {
            Ok(m) => m,
            Err(e) => {
                log_line(base, &format!("Mic open failed: {}, retrying in 3s...", e));
                update_status("mic error");
                std::thread::sleep(Duration::from_secs(3));
                continue;
            }
        };
        *shared.mic_name.lock().unwrap() = mic.device_name.clone();
        log_line(
            base,
            &format!("Jarvis listening on WASAPI [{}] on PC for 'Jarvis' / 'Hey Jarvis'", mic.device_name),
        );
        update_status("listening");

        let mut pre_buf: VecDeque<(Vec<f32>, f32)> = VecDeque::with_capacity(55);

        while !shared.stop.load(Ordering::Relaxed) {
            let adv_on = shared.advanced_mode.load(Ordering::Relaxed);
            let priv_on = shared.private_mode.load(Ordering::Relaxed);
            brain.advanced_mode_active = adv_on;
            brain.private_mode = priv_on;
            let standby_label = || {
                if shared.private_mode.load(Ordering::Relaxed) {
                    "private offline"
                } else {
                    "listening"
                }
            };

            if adv_on {
                pre_buf.clear();
                spotter.reset();
                update_status(if priv_on { "private + adv" } else { "advanced live" });

                if let Some(samples) = record_command_raw_opts(
                    &mic.rx,
                    &mut agc,
                    12,
                    3,
                    Some(&shared.advanced_mode),
                ) {
                    adv_idle_start = Instant::now();
                    update_status("thinking");
                    let t0 = Instant::now();
                    let stt_res = if priv_on {
                        spotter.transcribe_offline_f32(&samples)
                    } else {
                        let wav = floats_to_wav16k(&samples);
                        groq_stt(&groq_key, &wav)
                    };
                    match stt_res {
                        Ok(text) => {
                            let stt_dt = t0.elapsed().as_secs_f32();
                            if text.trim().len() <= 1 {
                                continue;
                            }
                            if last_tts_end.elapsed() < Duration::from_secs(4)
                                && is_self_echo(&text, &last_tts_reply)
                            {
                                log_line(base, &format!("Self-echo suppressed ({:.2}s STT): {}", stt_dt, nectar::scrub_sensitive_for_cloud(&text)));
                                drain_mic(&mic.rx, Duration::from_millis(120));
                                continue;
                            }
                            let stt_tag = if priv_on { "Offline Vosk" } else { "STT" };
                            log_line(base, &format!("User [Adv] ({:.2}s {}): {}", stt_dt, stt_tag, nectar::scrub_sensitive_for_cloud(&text)));
                            let t1 = Instant::now();
                            match brain.ask(&text) {
                                Ok(reply) => {
                                    let llm_dt = t1.elapsed().as_secs_f32();
                                    *shared.last_backend.lock().unwrap() = brain.last_backend.clone();
                                    if brain.last_reply_sensitive {
                                        log_line(base, &format!("Jarvis [Adv] ({}, {:.2}s): [Private Nectar Link response spoken locally — redacted]", brain.last_backend, llm_dt));
                                    } else {
                                        log_line(
                                            base,
                                            &format!("Jarvis [Adv] ({}, {:.2}s): {}", brain.last_backend, llm_dt, reply),
                                        );
                                    }
                                    update_status("speaking");
                                    if let Err(e) = speak_piper_ryan(&piper_exe, &ryan_onnx, &reply) {
                                        log_line(base, &format!("TTS error: {}", e));
                                    }
                                    // Flush acoustic reverb + speaker ring-out so Jarvis never hears himself
                                    let drain_ms = if brain.last_reply_sensitive { 680 } else { 480 };
                                    drain_mic(&mic.rx, Duration::from_millis(drain_ms));
                                    last_tts_reply = reply;
                                    last_tts_end = Instant::now();
                                    adv_idle_start = Instant::now();

                                    if let Some(next_priv) = brain.pending_private_mode.take() {
                                        shared.private_mode.store(next_priv, Ordering::SeqCst);
                                        brain.private_mode = next_priv;
                                        log_line(base, &format!("Offline Private Mode -> {}", next_priv));
                                    }
                                    if let Some(next_adv) = brain.pending_advanced_mode.take() {
                                        shared.advanced_mode.store(next_adv, Ordering::SeqCst);
                                        brain.advanced_mode_active = next_adv;
                                        log_line(base, &format!("Advanced Mode -> {}", next_adv));
                                        if !next_adv {
                                            pre_buf.clear();
                                            spotter.reset();
                                            update_status(standby_label());
                                        }
                                    } else {
                                        update_status(if shared.advanced_mode.load(Ordering::Relaxed) {
                                            if shared.private_mode.load(Ordering::Relaxed) { "private + adv" } else { "advanced live" }
                                        } else {
                                            standby_label()
                                        });
                                    }
                                    if brain.pending_goodnight {
                                        brain.pending_goodnight = false;
                                        shared.advanced_mode.store(false, Ordering::SeqCst);
                                        run_goodnight(&ssh_alias, base);
                                    } else if shared.advanced_mode.load(Ordering::Relaxed) {
                                        let _ = play_f32_wasapi(&soft_pip, 44100);
                                        drain_mic(&mic.rx, Duration::from_millis(120));
                                    }
                                }
                                Err(e) => {
                                    log_line(base, &format!("AI error: {}", e));
                                    let _ = speak_piper_ryan(&piper_exe, &ryan_onnx, "Sorry, I had a hiccup processing that.");
                                    drain_mic(&mic.rx, Duration::from_millis(480));
                                }
                            }
                        }
                        Err(e) => {
                            log_line(base, &format!("STT error: {}", e));
                        }
                    }
                } else {
                    if !shared.advanced_mode.load(Ordering::Relaxed) || shared.stop.load(Ordering::Relaxed) {
                        update_status("listening");
                        continue;
                    }
                    if adv_idle_start.elapsed() >= Duration::from_secs(300) {
                        shared.advanced_mode.store(false, Ordering::SeqCst);
                        brain.advanced_mode_active = false;
                        log_line(base, "Advanced Mode auto-exited after 5 minutes of silence.");
                        update_status("speaking");
                        let _ = speak_piper_ryan(&piper_exe, &ryan_onnx, "Five minutes with no speech, returning to wake word standby.");
                        drain_mic(&mic.rx, Duration::from_millis(480));
                        last_tts_end = Instant::now();
                        update_status("listening");
                    }
                }
                continue;
            }

            // Standby Wake-Word Mode ("Jarvis" / "Hey Jarvis")
            let mut manual = false;
            let mut wake_hit = None;

            if shared.manual_trigger.swap(false, Ordering::SeqCst) {
                manual = true;
            } else {
                match mic.rx.recv_timeout(Duration::from_millis(250)) {
                    Ok(raw_chunk) => {
                        let mut boosted_in = raw_chunk.clone();
                        let (raw_rms, boosted) = agc.process_for_kws(&mut boosted_in);
                        if pre_buf.len() >= 52 {
                            pre_buf.pop_front();
                        }
                        pre_buf.push_back((raw_chunk, raw_rms));
                        if let Some(hit) = spotter.process_f32_chunk(&boosted) {
                            wake_hit = Some(hit);
                        }
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                        log_line(base, "Mic stream disconnected, reopening...");
                        break;
                    }
                }
            }

            if !manual && wake_hit.is_none() {
                continue;
            }

            if let Some(ref hit) = wake_hit {
                let max_rms = pre_buf
                    .iter()
                    .rev()
                    .take(30)
                    .map(|(_, r)| *r)
                    .fold(0.0f32, f32::max);
                if max_rms < (agc.baseline_raw_rms * 1.25).max(0.0008) {
                    log_line(
                        base,
                        &format!(
                            "Wake '{}' skipped (too quiet: max_rms={:.5}, baseline={:.5})",
                            hit.tag, max_rms, agc.baseline_raw_rms
                        ),
                    );
                    spotter.reset();
                    continue;
                }
                log_line(
                    base,
                    &format!(
                        "Wake '{}' detected (trailing={}, max_rms={:.5}, baseline={:.5})!",
                        hit.tag, hit.has_trailing_speech, max_rms, agc.baseline_raw_rms
                    ),
                );
            } else {
                log_line(base, "PushToTalk triggered!");
            }

            update_status("listening command");
            let samples_opt = if wake_hit.as_ref().map_or(false, |h| h.has_trailing_speech) {
                let mut combined: Vec<f32> = pre_buf
                    .iter()
                    .flat_map(|(c, _)| c.iter().copied())
                    .collect();
                if let Some(tail) = record_command_raw(&mic.rx, &mut agc) {
                    if tail.len() > 2560 {
                        combined.extend_from_slice(&tail);
                    }
                }
                if combined.len() >= 4800 {
                    Some(normalize_peak(&combined))
                } else {
                    None
                }
            } else {
                if let Err(e) = play_f32_wasapi(&wake_chime, 44100) {
                    log_line(base, &format!("Wake chime playback error: {}", e));
                }
                drain_mic(&mic.rx, Duration::from_millis(120));
                record_command_raw(&mic.rx, &mut agc)
            };

            if let Some(samples) = samples_opt {
                if let Err(e) = play_f32_wasapi(&done_chime, 44100) {
                    log_line(base, &format!("Done chime playback error: {}", e));
                }
                update_status("thinking");
                let t0 = Instant::now();
                let stt_res = if priv_on {
                    spotter.transcribe_offline_f32(&samples)
                } else {
                    let wav = floats_to_wav16k(&samples);
                    groq_stt(&groq_key, &wav)
                };
                match stt_res {
                    Ok(text) => {
                        let stt_dt = t0.elapsed().as_secs_f32();
                        let stt_tag = if priv_on { "Offline Vosk" } else { "STT" };
                        log_line(base, &format!("User ({:.2}s {}): {}", stt_dt, stt_tag, nectar::scrub_sensitive_for_cloud(&text)));
                        if text.len() > 1 {
                            let t1 = Instant::now();
                            match brain.ask(&text) {
                                Ok(reply) => {
                                    let llm_dt = t1.elapsed().as_secs_f32();
                                    *shared.last_backend.lock().unwrap() = brain.last_backend.clone();
                                    if brain.last_reply_sensitive {
                                        log_line(base, &format!("Jarvis ({}, {:.2}s): [Private Nectar Link response spoken locally — redacted]", brain.last_backend, llm_dt));
                                    } else {
                                        log_line(
                                            base,
                                            &format!("Jarvis ({}, {:.2}s): {}", brain.last_backend, llm_dt, reply),
                                        );
                                    }
                                    update_status("speaking");
                                    if let Err(e) = speak_piper_ryan(&piper_exe, &ryan_onnx, &reply) {
                                        log_line(base, &format!("TTS error: {}", e));
                                    }
                                    let drain_ms = if brain.last_reply_sensitive { 680 } else { 480 };
                                    drain_mic(&mic.rx, Duration::from_millis(drain_ms));
                                    last_tts_reply = reply;
                                    last_tts_end = Instant::now();

                                    if let Some(next_priv) = brain.pending_private_mode.take() {
                                        shared.private_mode.store(next_priv, Ordering::SeqCst);
                                        brain.private_mode = next_priv;
                                        log_line(base, &format!("Offline Private Mode -> {}", next_priv));
                                    }
                                    if let Some(next_adv) = brain.pending_advanced_mode.take() {
                                        shared.advanced_mode.store(next_adv, Ordering::SeqCst);
                                        brain.advanced_mode_active = next_adv;
                                        adv_idle_start = Instant::now();
                                        log_line(base, &format!("Advanced Mode -> {}", next_adv));
                                        if next_adv {
                                            let _ = play_f32_wasapi(&soft_pip, 44100);
                                            drain_mic(&mic.rx, Duration::from_millis(120));
                                        }
                                    }
                                    if brain.pending_goodnight {
                                        brain.pending_goodnight = false;
                                        run_goodnight(&ssh_alias, base);
                                    }
                                }
                                Err(e) => {
                                    log_line(base, &format!("AI error: {}", e));
                                    let _ = speak_piper_ryan(
                                        &piper_exe,
                                        &ryan_onnx,
                                        "Sorry, I could not process that right now.",
                                    );
                                    drain_mic(&mic.rx, Duration::from_millis(480));
                                }
                            }
                        }
                    }
                    Err(e) => {
                        log_line(base, &format!("STT error: {}", e));
                        let _ = speak_piper_ryan(
                            &piper_exe,
                            &ryan_onnx,
                            "I could not reach transcription right now.",
                        );
                        drain_mic(&mic.rx, Duration::from_millis(480));
                    }
                }
            } else {
                log_line(base, "No command speech detected after wake.");
            }

            pre_buf.clear();
            spotter.reset();
            if shared.advanced_mode.load(Ordering::Relaxed) {
                update_status(if shared.private_mode.load(Ordering::Relaxed) { "private + adv" } else { "advanced live" });
            } else {
                update_status(standby_label());
            }
        }
    }
    log_line(base, "Jarvis voice worker exited.");
}

fn load_jarvis_tray_icon(hinst: HANDLE) -> HICON {
    unsafe {
        let cx = GetSystemMetrics(SM_CXSMICON).max(16);
        let cy = GetSystemMetrics(SM_CYSMICON).max(16);
        let res_icon = LoadImageW(
            hinst,
            1 as *const u16,
            IMAGE_ICON,
            cx,
            cy,
            LR_DEFAULTCOLOR,
        ) as HICON;
        if !res_icon.is_null() {
            return res_icon;
        }

        let hdc_screen = windows_sys::Win32::Graphics::Gdi::GetDC(0 as HWND);
        let hdc_mem = CreateCompatibleDC(hdc_screen);
        let hbm_color = CreateCompatibleBitmap(hdc_screen, 32, 32);
        let hbm_mask = CreateBitmap(32, 32, 1, 1, std::ptr::null());
        let old = SelectObject(hdc_mem, hbm_color);

        let bg_brush = CreateBrushIndirect(&LOGBRUSH {
            lbStyle: 0,
            lbColor: 0x00261309,
            lbHatch: 0,
        });
        let rc = windows_sys::Win32::Foundation::RECT {
            left: 0,
            top: 0,
            right: 32,
            bottom: 32,
        };
        FillRect(hdc_mem, &rc, bg_brush);
        DeleteObject(bg_brush);

        let ring_pen = CreatePen(PS_SOLID as i32, 3, 0x00FFE100);
        let inner_brush = CreateBrushIndirect(&LOGBRUSH {
            lbStyle: 0,
            lbColor: 0x00FFD812,
            lbHatch: 0,
        });
        let p_old = SelectObject(hdc_mem, ring_pen);
        let b_old = SelectObject(hdc_mem, inner_brush);
        Ellipse(hdc_mem, 4, 4, 28, 28);
        SelectObject(hdc_mem, p_old);
        SelectObject(hdc_mem, b_old);
        DeleteObject(ring_pen);
        DeleteObject(inner_brush);
        SelectObject(hdc_mem, old);
        DeleteDC(hdc_mem);
        windows_sys::Win32::Graphics::Gdi::ReleaseDC(0 as HWND, hdc_screen);

        let ii = ICONINFO {
            fIcon: 1,
            xHotspot: 0,
            yHotspot: 0,
            hbmMask: hbm_mask,
            hbmColor: hbm_color,
        };
        let icon = CreateIconIndirect(&ii);
        DeleteObject(hbm_color);
        DeleteObject(hbm_mask);
        icon
    }
}

static GLOBAL_STATE: OnceLock<Arc<SharedState>> = OnceLock::new();

unsafe extern "system" fn wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_TRAYICON => {
            let ev = lparam as u32;
            if ev == WM_LBUTTONDBLCLK {
                if let Some(st) = GLOBAL_STATE.get() {
                    st.manual_trigger.store(true, Ordering::SeqCst);
                }
            } else if ev == WM_RBUTTONUP {
                let hmenu = CreatePopupMenu();
                let adv = GLOBAL_STATE
                    .get()
                    .map(|s| s.advanced_mode.load(Ordering::Relaxed))
                    .unwrap_or(false);
                let priv_on = GLOBAL_STATE
                    .get()
                    .map(|s| s.private_mode.load(Ordering::Relaxed))
                    .unwrap_or(false);
                AppendMenuW(
                    hmenu,
                    MF_STRING,
                    ID_LISTEN_NOW,
                    to_wide("Listen Now (Hey Jarvis)").as_ptr(),
                );
                AppendMenuW(
                    hmenu,
                    MF_STRING | if adv { MF_CHECKED } else { MF_UNCHECKED },
                    ID_TOGGLE_ADVANCED,
                    to_wide("Advanced Live Mode").as_ptr(),
                );
                AppendMenuW(
                    hmenu,
                    MF_STRING | if priv_on { MF_CHECKED } else { MF_UNCHECKED },
                    ID_TOGGLE_PRIVATE,
                    to_wide("Offline Private Mode (Zero Cloud)").as_ptr(),
                );
                AppendMenuW(hmenu, MF_SEPARATOR, 0, std::ptr::null());
                AppendMenuW(
                    hmenu,
                    MF_STRING,
                    ID_OPEN_HA,
                    to_wide("Open Home Assistant").as_ptr(),
                );
                AppendMenuW(
                    hmenu,
                    MF_STRING,
                    ID_OPEN_LOG,
                    to_wide("View Jarvis Log").as_ptr(),
                );
                AppendMenuW(hmenu, MF_SEPARATOR, 0, std::ptr::null());
                AppendMenuW(hmenu, MF_STRING, ID_EXIT, to_wide("Exit Jarvis").as_ptr());

                let mut pt: POINT = std::mem::zeroed();
                GetCursorPos(&mut pt);
                SetForegroundWindow(hwnd);
                TrackPopupMenu(
                    hmenu,
                    TPM_LEFTALIGN | TPM_BOTTOMALIGN,
                    pt.x,
                    pt.y,
                    0,
                    hwnd,
                    std::ptr::null(),
                );
                DestroyMenu(hmenu);
            }
            0
        }
        WM_COMMAND => {
            let id = wparam & 0xFFFF;
            if let Some(st) = GLOBAL_STATE.get() {
                match id {
                    ID_LISTEN_NOW => st.manual_trigger.store(true, Ordering::SeqCst),
                    ID_TOGGLE_ADVANCED => {
                        let prev = st.advanced_mode.load(Ordering::Relaxed);
                        st.advanced_mode.store(!prev, Ordering::SeqCst);
                        set_tray_tip(hwnd, st);
                    }
                    ID_TOGGLE_PRIVATE => {
                        let prev = st.private_mode.load(Ordering::Relaxed);
                        let next = !prev;
                        st.private_mode.store(next, Ordering::SeqCst);
                        log_line(&st.base_dir, &format!("Offline Private Mode tray -> {}", next));
                        set_tray_tip(hwnd, st);
                    }
                    ID_OPEN_HA => {
                        let _ = execute_pc_action("open_url", Some(&st.ha_url), None);
                    }
                    ID_OPEN_LOG => {
                        let logp = st.base_dir.join("jarvis.log").to_string_lossy().to_string();
                        let _ = Command::new("notepad.exe").arg(logp).spawn();
                    }
                    ID_EXIT => {
                        log_line(&st.base_dir, "Jarvis exit clicked from tray menu.");
                        st.stop.store(true, Ordering::SeqCst);
                        DestroyWindow(hwnd);
                    }
                    _ => {}
                }
            }
            0
        }
        WM_UPDATE_TRAY_TIP => {
            if let Some(st) = GLOBAL_STATE.get() {
                set_tray_tip(hwnd, st);
            }
            0
        }
        WM_DESTROY => {
            PostQuitMessage(0);
            0
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

fn resolve_base_dir() -> PathBuf {
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("."));
    let dir = exe.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
    if dir.join(".env").exists() {
        return dir;
    }
    PathBuf::from(r"C:\Users\Gourav\Documents\GitHub\Atlas")
}

fn main() {
    let mutex_name = to_wide("Local\\Jarvis_Voice_Assistant_Single");
    let _mutex = unsafe { CreateMutexW(std::ptr::null(), 1, mutex_name.as_ptr()) };
    if unsafe { GetLastError() } == 183 {
        return;
    }

    let base_dir = resolve_base_dir();
    let panic_base = base_dir.clone();
    std::panic::set_hook(Box::new(move |info| {
        log_line(&panic_base, &format!("PANIC: {}", info));
    }));
    let env = load_env(&base_dir.join(".env"));
    let ha_url = env
        .get("HA_URL")
        .cloned()
        .unwrap_or_else(|| "http://192.168.1.50:8123".into());
    let http_port: u16 = env
        .get("JARVIS_HTTP_PORT")
        .or_else(|| env.get("ATLAS_HTTP_PORT"))
        .and_then(|s| s.parse().ok())
        .unwrap_or(9877);

    let shared = Arc::new(SharedState {
        status: Mutex::new("starting".into()),
        mic_name: Mutex::new("detecting...".into()),
        last_backend: Mutex::new("groq".into()),
        stop: AtomicBool::new(false),
        manual_trigger: AtomicBool::new(false),
        advanced_mode: AtomicBool::new(false),
        private_mode: AtomicBool::new(false),
        base_dir: base_dir.clone(),
        ha_url,
        hwnd: Mutex::new(0),
    });

    let _ = GLOBAL_STATE.set(shared.clone());
    start_health_http(http_port, shared.clone());

    let shared_worker = shared.clone();
    std::thread::spawn(move || voice_worker(shared_worker, env));

    unsafe {
        let hinst = GetModuleHandleW(std::ptr::null());
        let cls = to_wide("JarvisNativeTrayWnd");
        let wc = WNDCLASSW {
            style: 0,
            lpfnWndProc: Some(wnd_proc),
            cbClsExtra: 0,
            cbWndExtra: 0,
            hInstance: hinst,
            hIcon: std::ptr::null_mut(),
            hCursor: std::ptr::null_mut(),
            hbrBackground: std::ptr::null_mut(),
            lpszMenuName: std::ptr::null(),
            lpszClassName: cls.as_ptr(),
        };
        RegisterClassW(&wc);
        let hwnd = CreateWindowExW(
            0,
            cls.as_ptr(),
            to_wide("Jarvis").as_ptr(),
            0,
            0,
            0,
            0,
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            hinst,
            std::ptr::null(),
        );
        *shared.hwnd.lock().unwrap() = hwnd as usize;

        let icon = load_jarvis_tray_icon(hinst);
        let mut nid: NOTIFYICONDATAW = std::mem::zeroed();
        nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
        nid.hWnd = hwnd;
        nid.uID = 1;
        nid.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP;
        nid.uCallbackMessage = WM_TRAYICON;
        nid.hIcon = icon;
        let tip = "Jarvis (starting)";
        for (dst, src) in nid.szTip.iter_mut().zip(tip.encode_utf16().take(127)) {
            *dst = src;
        }
        Shell_NotifyIconW(NIM_ADD, &nid);

        let mut msg: MSG = std::mem::zeroed();
        while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }

        log_line(&shared.base_dir, "Jarvis UI loop exited.");
        nid.uFlags = 0;
        Shell_NotifyIconW(NIM_DELETE, &nid);
        DestroyIcon(icon);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static VOSK_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn piper_synth_16k_test(base: &Path, text: &str) -> Vec<f32> {
        let piper_exe = base.join("piper\\piper\\piper.exe");
        let ryan_onnx = base.join("models\\piper-ryan\\en_US-ryan-medium.onnx");
        let mut child = Command::new(piper_exe)
            .args(["--model", ryan_onnx.to_str().unwrap(), "--output-raw"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn piper");
        child
            .stdin
            .take()
            .unwrap()
            .write_all(text.as_bytes())
            .unwrap();
        let out = child.wait_with_output().expect("wait piper");
        assert!(out.status.success());
        assert!(out.stdout.len() > 8000);

        let src: Vec<f32> = out
            .stdout
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
            .collect();
        let step = 22050.0f64 / 16000.0;
        let mut dst = Vec::new();
        let mut pos = 0.0f64;
        while (pos as usize) + 1 < src.len() {
            let i = pos as usize;
            let f = (pos - i as f64) as f32;
            dst.push(src[i] * (1.0 - f) + src[i + 1] * f);
            pos += step;
        }
        dst
    }

    #[test]
    fn test_format_for_speech_wake_and_self_echo() {
        assert_eq!(
            audio::format_for_speech("Good afternoon Gourav, Gourav's PC is cool."),
            "Good afternoon Gawruv, Gawruv's PC is cool."
        );
        assert_eq!(audio::format_for_speech("gourav"), "Gawruv");
        assert_eq!(strip_wake_prefix("Jarvis, open Valorant"), "open Valorant");
        assert_eq!(
            strip_wake_prefix("Hey Jarvis. What time is sunrise?"),
            "What time is sunrise?"
        );
        // Self-echo suppression checks
        assert!(is_self_echo(
            "running on your desktop PC in Shimla",
            "I am running on your desktop PC in Shimla right now."
        ));
        assert!(!is_self_echo(
            "Turn off advanced mode",
            "Advanced mode is now active and I am listening."
        ));
        assert!(!is_self_echo(
            "What about tomorrow evening?",
            "Sunrise is at 7:00 AM tomorrow."
        ));
    }

    #[test]
    fn test_vosk_jarvis_no_false_positives() {
        let _guard = VOSK_TEST_LOCK.lock().unwrap();
        let base = PathBuf::from(r"C:\Users\Gourav\Documents\GitHub\Atlas");
        let vosk_dir = base.join("models\\vosk-model-small-en-in-0.4");
        let mut spotter = VoskWakeSpotter::new(&base, &vosk_dir).expect("vosk init");

        for (phrase, expect) in [
            ("Jarvis", true),
            ("Hey Jarvis", true),
            ("Hey Jarvis, how is the weather today?", true),
            ("Jarvis open Valorant", true),
            ("Hey", false),
            ("Hey guys welcome back to the video", false),
            ("Playing sound through my speakers", false),
            ("Customer service is nervous about this", false),
            ("Java update is always annoying in the office", false),
            ("Come to the TV", false),
        ] {
            spotter.reset();
            let speech = piper_synth_16k_test(&base, phrase);
            let mut sig = vec![0.0f32; 8000];
            for (idx, s) in sig.iter_mut().enumerate() {
                *s = ((idx as f32 * 0.37).sin()) * 0.0003;
            }
            for s in &speech {
                sig.push(s * 0.008);
            }
            // 200ms trailing silence proves partial wake detection triggers without long pauses
            for idx in 0..3200 {
                sig.push(((idx as f32 * 0.37).sin()) * 0.0003);
            }

            let mut agc = SoftMicAgc::new();
            let mut hits = Vec::new();
            for ch in sig.chunks(1280) {
                let mut buf = ch.to_vec();
                let (_raw_rms, boosted) = agc.process_for_kws(&mut buf);
                if let Some(hit) = spotter.process_f32_chunk(&boosted) {
                    hits.push(hit);
                }
            }
            println!(
                "0.008x Vosk Jarvis | {:44} | expect={} | hits={:?}",
                phrase, expect, hits
            );
            assert_eq!(
                !hits.is_empty(),
                expect,
                "Failed Jarvis Vosk check for '{}'",
                phrase
            );
        }

        let (tx, rx) = std::sync::mpsc::sync_channel(96);
        let cmd_speech = piper_synth_16k_test(&base, "How is the weather today?");
        let mut agc = SoftMicAgc::new();
        agc.baseline_raw_rms = 0.00055;
        let _ = tx.send(vec![0.0004f32; 1280]);
        for ch in cmd_speech.chunks(1280) {
            let scaled: Vec<f32> = ch.iter().map(|&s| s * 0.005).collect();
            let _ = tx.send(scaled);
        }
        for _ in 0..16 {
            let _ = tx.send(vec![0.0004f32; 1280]);
        }
        let rec = record_command_raw(&rx, &mut agc).expect("record_command_raw soft speech");
        let peak = rec.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!(peak > 0.35);

        let env = load_env(&base.join(".env"));
        let wav = floats_to_wav16k(&rec);
        let txt = groq_stt(&env["GROQ_API_KEY"], &wav).expect("groq_stt failed");
        println!("0.005x normalized Groq STT -> {:?}", txt);
        assert!(txt.to_ascii_lowercase().contains("weather"));
        // Verify bounded winmm waveOut handles rapid back-to-back playback cleanly without deadlocks
        for n in [800usize, 4410, 1200, 3200, 800] {
            play_f32_wasapi(&vec![0.0f32; n], 22050)
                .expect("winmm waveOut rapid playback should never hang");
        }
        assert_eq!(audio::format_for_speech("What\u{2019}s next, Gourav?"), "What's next, Gawruv?");
    }

    #[test]
    fn test_live_mic_open_and_stream() {
        let mic = open_wasapi_16k().expect("open_wasapi_16k live mic failed");
        println!("Live mic opened: {}", mic.device_name);
        let mut chunks = 0usize;
        let deadline = Instant::now() + Duration::from_millis(1600);
        while Instant::now() < deadline && chunks < 6 {
            if let Ok(c) = mic.rx.recv_timeout(Duration::from_millis(300)) {
                if !c.is_empty() {
                    chunks += 1;
                }
            }
        }
        println!("Live mic chunks received in <=1.6s: {}", chunks);
        assert!(
            chunks >= 5,
            "Expected >=5 live mic chunks from [{}], got {}",
            mic.device_name,
            chunks
        );
    }

    #[test]
    fn test_pc_controls_and_safety() {
        let stats = execute_pc_action("pc_stats", None, None);
        println!("PC stats: {}", stats);
        assert_eq!(stats["online"], true);
        assert_eq!(stats["ok"], true);
        assert_eq!(stats["assistant"], "Jarvis");
        assert!(stats["ram_total_gb"].as_f64().unwrap_or(0.0) > 1.0);

        let apps = execute_pc_action("list_apps", None, None);
        assert_eq!(apps["ok"], true);

        let audio = execute_pc_action("audio_status", None, None);
        println!("Audio status: {}", audio);
        assert_eq!(audio["ok"], true);

        let wifi = execute_pc_action("wifi_status", None, None);
        assert_eq!(wifi["ok"], true);
        assert!(wifi["nearby_network_count"].as_u64().is_some());

        let bt = execute_pc_action("bluetooth_status", None, None);
        assert_eq!(bt["ok"], true);

        let hid = execute_pc_action("hid_status", None, None);
        assert_eq!(hid["ok"], true);

        let wins = execute_pc_action("list_windows", None, None);
        assert_eq!(wins["ok"], true);

        let deny_game = execute_pc_action("close_app", Some("valorant"), None);
        assert_eq!(deny_game["ok"], false);
        let deny_steam = execute_pc_action("close_app", Some("It Takes Two"), None);
        assert_eq!(deny_steam["ok"], false);
    }

    #[test]
    fn test_ha_and_groq_brain_pc_identity_and_advanced_mode() {
        let base = PathBuf::from(r"C:\Users\Gourav\Documents\GitHub\Atlas");
        let env = load_env(&base.join(".env"));
        let mut ha = HaClient::new(env["HA_URL"].clone(), env["HA_TOKEN"].clone());
        let summary = ha.get_summary();
        assert!(summary.contains("Next sunrise"), "Missing sunrise");
        assert!(summary.contains("Daily weather forecast"), "Missing forecast");

        let mut brain = JarvisBrain::new(env["GROQ_API_KEY"].clone(), ha);
        let ans_host = brain
            .ask("Which computer are you currently running on? My HP laptop or my Windows PC?")
            .expect("host ask failed");
        println!("Identity reply ({}): {}", brain.last_backend, ans_host);
        assert!(
            ans_host.to_ascii_lowercase().contains("pc") || ans_host.to_ascii_lowercase().contains("desktop"),
            "Expected Jarvis to confirm running on PC, got: {}",
            ans_host
        );

        assert_eq!(
            brain::detect_advanced_mode_intent("What is advanced mode?"),
            None
        );
        assert_eq!(
            brain::detect_advanced_mode_intent("Turn off advance mode"),
            Some((false, true))
        );
        assert_eq!(
            brain::detect_advanced_mode_intent("Turn advance mode off"),
            Some((false, true))
        );
        assert_eq!(
            brain::detect_advanced_mode_intent("Go back to standby"),
            Some((false, true))
        );
        assert_eq!(
            brain::detect_advanced_mode_intent("Turn off advanced mode and mute volume"),
            Some((false, false))
        );

        let ans_adv = brain
            .ask("Turn on advanced mode")
            .expect("adv ask failed");
        println!("Advanced mode ON reply ({}): {} | pending={:?}", brain.last_backend, ans_adv, brain.pending_advanced_mode);
        assert_eq!(brain.pending_advanced_mode, Some(true));
        assert!(brain.advanced_mode_active);
        brain.pending_advanced_mode = None;

        let ans_off = brain
            .ask("Turn off advance mode.")
            .expect("adv off ask failed");
        println!("Advanced mode OFF reply ({}): {} | pending={:?}", brain.last_backend, ans_off, brain.pending_advanced_mode);
        assert_eq!(brain.pending_advanced_mode, Some(false));
        assert!(!brain.advanced_mode_active);
    }

    #[test]
    fn test_nectar_link_and_zero_cloud_privacy() {
        assert_eq!(
            nectar::detect_nectar_intent("Read my notifications"),
            Some(nectar::NectarQuery::ReadNotifications {
                app_filter: None,
                include_pc: false
            })
        );
        assert_eq!(
            nectar::detect_nectar_intent("Any OTP on my phone?"),
            Some(nectar::NectarQuery::ReadOtp)
        );
        assert_eq!(
            nectar::detect_nectar_intent("Check Nectar Link"),
            Some(nectar::NectarQuery::DeviceStatus)
        );
        assert_eq!(
            nectar::detect_nectar_intent("Read my Windows notifications"),
            Some(nectar::NectarQuery::ReadNotifications {
                app_filter: None,
                include_pc: true
            })
        );

        assert_eq!(nectar::extract_otp_codes("Your verification code is 482910 for login"), vec!["482910"]);
        assert_eq!(nectar::format_digits_for_speech("Your OTP is 482910."), "Your OTP is 4 8 2 9 1 0.");
        assert_eq!(
            nectar::scrub_sensitive_for_cloud("My bank OTP is 482910 please note"),
            "My bank OTP is [REDACTED_SECRET] please note"
        );
        let texts = nectar::extract_toast_texts(
            "<toast><visual><binding><text>SBI</text><text>OTP &amp; code is 739104</text></binding></visual></toast>",
        );
        assert_eq!(texts, vec!["SBI", "OTP & code is 739104"]);

        let health = nectar::nectar_health_summary();
        println!("Nectar health summary: {}", health);
        assert_eq!(health["configured"], true);
        assert_eq!(health["port"], 53320);
        assert_eq!(health["api_reachable"], true);

        // Zero-cloud test: INVALID_CLOUD_KEY proves neither notifications/OTPs nor Private Mode call Groq
        let mut isolated_brain = JarvisBrain::new(
            "INVALID_CLOUD_KEY".into(),
            HaClient::new(String::new(), String::new()),
        );
        let r_notif = isolated_brain
            .ask("Read my notifications")
            .expect("local nectar notifications must never hit cloud");
        assert_eq!(isolated_brain.last_backend, "local-nectar");
        assert!(isolated_brain.last_reply_sensitive);
        println!("Local Nectar status len={} (redacted check)", r_notif.len());

        let r_priv = isolated_brain
            .ask("Turn on offline private mode")
            .expect("private mode switch must be local");
        assert_eq!(isolated_brain.pending_private_mode, Some(true));
        assert!(isolated_brain.private_mode);
        assert!(r_priv.to_ascii_lowercase().contains("offline private mode"));

        let r_otp = isolated_brain
            .ask("Do I have any OTP?")
            .expect("local OTP check failed");
        assert_eq!(isolated_brain.last_backend, "local-nectar");
        assert!(isolated_brain.last_reply_sensitive);
        assert!(!r_otp.is_empty());

        let r_stats = isolated_brain
            .ask("Check my CPU stats")
            .expect("offline PC stats failed");
        assert_eq!(isolated_brain.last_backend, "local-offline");
        assert!(r_stats.contains("CPU"));

        let _guard = VOSK_TEST_LOCK.lock().unwrap();
        let base = PathBuf::from(r"C:\Users\Gourav\Documents\GitHub\Atlas");
        let vosk_dir = base.join("models\\vosk-model-small-en-in-0.4");
        let mut spotter = VoskWakeSpotter::new(&base, &vosk_dir).expect("vosk init");
        let speech = piper_synth_16k_test(&base, "read my notifications");
        let offline_txt = spotter
            .transcribe_offline_f32(&speech)
            .expect("offline vosk stt failed");
        println!("Offline Vosk STT -> {:?}", offline_txt);
        assert!(
            offline_txt.contains("notification") || offline_txt.contains("read"),
            "Unexpected offline Vosk transcript: {:?}",
            offline_txt
        );
    }
}

#![windows_subsystem = "windows"]
//! Mimir — Native Windows Rust voice assistant with "Hey Mimir" wake word,
//! local GPU Mimir voice synthesis (Kokoro + MimirV3 RVC on CUDA), continuous live
//! Advanced Conversation Mode, speaker self-echo cancellation, PC telemetry server (:9877),
//! Home Assistant bridge, and safe Windows PC control.

mod antigravity;
mod audio;
mod brain;
mod calendar;
mod ha;
mod kws;
mod memory;
mod nectar;
mod pc;
mod timer;
mod vosk;

use audio::{
    build_done_detection_chime, build_soft_pip, build_wake_detected_chime, drain_mic,
    floats_to_wav16k, is_self_echo, open_wasapi_16k, play_f32_wasapi, play_f32_wasapi_async,
    play_f32_wasapi_handle, record_command_raw, record_command_raw_guarded,
    record_command_raw_opts, speak_mimir, trim_trailing_silence_for_stt, SoftMicAgc,
};
use brain::{detect_goodnight_intent, groq_stt, strip_wake_prefix, MimirBrain};
use ha::HaClient;
use kws::NeuralWakeSpotter;
use pc::{execute_pc_action, get_telemetry_snapshot};
use timer::TimerManager;
use vosk::VoskWakeSpotter;

use std::collections::{HashMap, VecDeque};
use std::fs::OpenOptions;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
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
    WM_COMMAND, WM_DESTROY, WM_LBUTTONUP, WM_RBUTTONUP, WNDCLASSW,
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
const ID_TOGGLE_MUTE: usize = 1007;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AntigravityNotification {
    pub summary: String,
    pub question: String,
    pub details: String,
}

struct SharedState {
    status: Mutex<String>,
    mic_name: Mutex<String>,
    last_backend: Mutex<String>,
    stop: AtomicBool,
    manual_trigger: AtomicBool,
    advanced_mode: AtomicBool,
    private_mode: AtomicBool,
    muted: AtomicBool,
    icon_active: AtomicUsize,
    icon_muted: AtomicUsize,
    base_dir: PathBuf,
    ha_url: String,
    voice_port: u16,
    hwnd: Mutex<usize>,
    timer_mgr: Arc<Mutex<TimerManager>>,
    pending_announcements: Mutex<VecDeque<AntigravityNotification>>,
}

fn log_line(base: &Path, msg: &str) {
    let line = format!("[{}] {}\n", HaClient::now_ist_string(), msg);
    println!("{}", line.trim_end());
    let log_path = base.join("mimir.log");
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
        .args(["/s", "/t", "10", "/c", "Mimir Good Night: Shutting down PC in 10 seconds."])
        .creation_flags(CREATE_NO_WINDOW)
        .spawn();

    std::thread::spawn(|| {
        let title = to_wide("Mimir - Good Night Countdown (10s)");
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

fn format_tray_tip(st: &str, muted: bool, priv_on: bool, adv: bool) -> String {
    if muted {
        return format!("Mimir [MUTED - left-click to unmute] ({})", st);
    }
    match (priv_on, adv) {
        (true, true) => format!("Mimir [PRIVATE + ADV] ({})", st),
        (true, false) => format!("Mimir [PRIVATE OFFLINE] ({})", st),
        (false, true) => format!("Mimir [ADVANCED LIVE] ({})", st),
        (false, false) => format!("Mimir ({})", st),
    }
}

fn set_tray_tip(hwnd: HWND, state: &SharedState) {
    let st = state.status.lock().unwrap().clone();
    let muted = state.muted.load(Ordering::Relaxed);
    let adv = state.advanced_mode.load(Ordering::Relaxed);
    let priv_on = state.private_mode.load(Ordering::Relaxed);
    let tip = format_tray_tip(&st, muted, priv_on, adv);
    let mut nid: NOTIFYICONDATAW = unsafe { std::mem::zeroed() };
    nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
    nid.hWnd = hwnd;
    nid.uID = 1;
    let icon_ptr = if muted {
        state.icon_muted.load(Ordering::Relaxed)
    } else {
        state.icon_active.load(Ordering::Relaxed)
    } as HICON;
    nid.uFlags = if icon_ptr.is_null() { NIF_TIP } else { NIF_TIP | NIF_ICON };
    nid.hIcon = icon_ptr;
    for (dst, src) in nid.szTip.iter_mut().zip(tip.encode_utf16().take(127)) {
        *dst = src;
    }
    unsafe { Shell_NotifyIconW(NIM_MODIFY, &nid) };
}

fn start_health_http(port: u16, shared: Arc<SharedState>) {
    let _ = get_telemetry_snapshot(true, "", "");
    std::thread::spawn(move || {
        let addr = format!("0.0.0.0:{}", port);
        log_line(&shared.base_dir, &format!("HTTP thread starting to bind on {}", addr));
        let listener = loop {
            match TcpListener::bind(&addr) {
                Ok(l) => {
                    log_line(&shared.base_dir, &format!("Mimir HTTP telemetry server listening on {}", addr));
                    break l;
                }
                Err(e) => {
                    log_line(&shared.base_dir, &format!("HTTP bind on {} waiting ({}), retrying in 1s...", addr, e));
                    std::thread::sleep(Duration::from_secs(1));
                    if shared.stop.load(Ordering::Relaxed) {
                        return;
                    }
                }
            }
        };
        for stream in listener.incoming().flatten() {
            let mut s = stream;
            let _ = s.set_read_timeout(Some(Duration::from_millis(400)));
            let _ = s.set_write_timeout(Some(Duration::from_millis(500)));
            let mut data = Vec::with_capacity(4096);
            let mut buf = [0u8; 1024];
            while let Ok(n) = s.read(&mut buf) {
                if n == 0 {
                    break;
                }
                data.extend_from_slice(&buf[..n]);
                if let Some(pos) = data.windows(4).position(|w| w == b"\r\n\r\n") {
                    let header_part = String::from_utf8_lossy(&data[..pos]);
                    let mut clen = 0usize;
                    for line in header_part.lines() {
                        if line.to_ascii_lowercase().starts_with("content-length:") {
                            if let Some((_, val)) = line.split_once(':') {
                                clen = val.trim().parse().unwrap_or(0);
                            }
                        }
                    }
                    if data.len() >= pos + 4 + clen {
                        break;
                    }
                } else if data.len() >= 4096 {
                    break;
                }
            }
            if data.is_empty() {
                continue;
            }
            let req_str = String::from_utf8_lossy(&data);

            if req_str.starts_with("POST /notify_antigravity") || req_str.starts_with("POST /antigravity_notify") {
                let body = req_str.split("\r\n\r\n").nth(1).unwrap_or("");
                let v: serde_json::Value = serde_json::from_str(body).unwrap_or_default();
                let summary = v["summary"].as_str().unwrap_or("Antigravity finished your task.").to_string();
                let question = v["question"].as_str().unwrap_or("Antigravity has finished your prompt. Would you like to hear what was done?").to_string();
                let details = v["details"].as_str().unwrap_or("").to_string();
                shared.pending_announcements.lock().unwrap().push_back(AntigravityNotification {
                    summary,
                    question,
                    details,
                });
                let resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\nConnection: close\r\n\r\n{\"ok\":true}";
                let _ = s.write_all(resp.as_bytes());
                let _ = s.flush();
                let _ = s.shutdown(std::net::Shutdown::Both);
                continue;
            }

            if req_str.starts_with("POST /timer") {
                let body = req_str.split("\r\n\r\n").nth(1).unwrap_or("");
                let v: serde_json::Value = serde_json::from_str(body).unwrap_or_default();
                let act = v["action"].as_str().unwrap_or("status");
                let resp_body = if act == "set" {
                    let secs = v["duration_seconds"].as_u64().unwrap_or(300);
                    let label = v["label"].as_str().unwrap_or("");
                    let is_rem = v["is_reminder"].as_bool().unwrap_or(false);
                    let (t, conf) = shared.timer_mgr.lock().unwrap().add_timer(secs, label, is_rem);
                    serde_json::json!({"ok": true, "timer_id": t.id, "confirmation": conf}).to_string()
                } else if act == "cancel" {
                    let query = v["query"].as_str().unwrap_or("");
                    let (ok, conf) = shared.timer_mgr.lock().unwrap().cancel_timer(query);
                    serde_json::json!({"ok": ok, "confirmation": conf}).to_string()
                } else {
                    serde_json::json!({"ok": true, "timers": shared.timer_mgr.lock().unwrap().list_timers()}).to_string()
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    resp_body.len(),
                    resp_body
                );
                let _ = s.write_all(resp.as_bytes());
                let _ = s.flush();
                let _ = s.shutdown(std::net::Shutdown::Both);
                continue;
            }

            let mic = shared.mic_name.lock().unwrap().clone();
            let backend = shared.last_backend.lock().unwrap().clone();
            let mut snap = get_telemetry_snapshot(true, &mic, &backend);
            snap["state"] = serde_json::json!(*shared.status.lock().unwrap());
            snap["advanced_mode"] =
                serde_json::json!(shared.advanced_mode.load(Ordering::Relaxed));
            snap["private_mode"] =
                serde_json::json!(shared.private_mode.load(Ordering::Relaxed));
            snap["muted"] = serde_json::json!(shared.muted.load(Ordering::Relaxed));
            snap["nectar_link"] = nectar::nectar_health_summary();
            snap["timers"] = serde_json::json!(shared.timer_mgr.lock().unwrap().list_timers());
            let body = snap.to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = s.write_all(resp.as_bytes());
            let _ = s.flush();
            let _ = s.shutdown(std::net::Shutdown::Both);
        }
    });
}

pub use antigravity::{clean_summary_for_speech, is_human_assistant_reply};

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

fn ensure_voice_server(base: &Path, voice_port: u16) {
    let health_url = format!("http://127.0.0.1:{}/health", voice_port);
    if ureq::get(&health_url).timeout(Duration::from_millis(500)).call().is_ok() {
        log_line(base, &format!("Mimir neural voice server already running on :{}", voice_port));
        return;
    }
    let py_exe = base.join("voice_env\\Scripts\\python.exe");
    let srv_py = base.join("voice_server\\mimir_tts_server.py");
    if !py_exe.exists() || !srv_py.exists() {
        log_line(base, "Mimir voice_env or mimir_tts_server.py not found; using Piper fallback.");
        return;
    }
    let log_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(base.join("mimir_tts.log"));
    let mut cmd = Command::new(&py_exe);
    cmd.arg(&srv_py)
        .env("MIMIR_VOICE_PORT", voice_port.to_string())
        .env("VIRTUAL_ENV", base.join("voice_env").to_string_lossy().to_string())
        .current_dir(base)
        .creation_flags(CREATE_NO_WINDOW);
    if let Ok(f) = log_file {
        if let Ok(f2) = f.try_clone() {
            cmd.stdout(Stdio::from(f)).stderr(Stdio::from(f2));
        }
    } else {
        cmd.stdout(Stdio::null()).stderr(Stdio::null());
    }
    match cmd.spawn() {
        Ok(child) => log_line(base, &format!("Started Mimir RTX 3070 voice server (PID {}) on :{}", child.id(), voice_port)),
        Err(e) => log_line(base, &format!("Failed starting Mimir voice server: {}", e)),
    }
}

fn shutdown_voice_server(voice_port: u16) {
    let url = format!("http://127.0.0.1:{}/shutdown", voice_port);
    let _ = ureq::post(&url).timeout(Duration::from_millis(400)).send_string("{}");
}

fn handle_interactive_followup(
    prompt_text: &str,
    mic_rx: &std::sync::mpsc::Receiver<Vec<f32>>,
    agc: &mut SoftMicAgc,
    voice_port: u16,
    piper_exe: &str,
    ryan_onnx: &str,
    base: &Path,
    priv_on: bool,
    spotter: &mut VoskWakeSpotter,
    groq_key: &str,
    update_status: &dyn Fn(&str),
) -> Option<String> {
    update_status("speaking");
    let _ = speak_mimir(voice_port, piper_exe, ryan_onnx, prompt_text);
    drain_mic(mic_rx, Duration::from_millis(480));

    update_status("interactive listening");
    if let Some(samples) = record_command_raw_opts(mic_rx, agc, 7, 2, None) {
        let text = if priv_on {
            spotter.transcribe_offline_f32(&samples).unwrap_or_default()
        } else {
            let wav = floats_to_wav16k(&samples);
            groq_stt(groq_key, &wav).unwrap_or_default()
        };
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            log_line(base, &format!("User [Interactive]: {}", trimmed));
            return Some(trimmed.to_string());
        }
    }
    None
}

fn is_non_command_after_wake(cleaned_cmd: &str, samples_len: usize) -> bool {
    let trimmed = cleaned_cmd.trim_matches(|c: char| {
        c.is_whitespace() || matches!(c, '.' | ',' | '!' | '?' | ':' | ';' | '-' | '"' | '\'')
    });
    if trimmed.len() <= 1 {
        return true;
    }
    let norm_words: Vec<String> = trimmed
        .split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '\'')
                .to_ascii_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect();
    if norm_words.is_empty() {
        return true;
    }
    let joined = norm_words.join(" ");

    // Pure Whisper silence/fan/echo hallucinations must NEVER trigger LLM/TTS regardless of trailing silence length
    const ALWAYS_SILENCE_ARTIFACTS: &[&str] = &[
        "oh",
        "ah",
        "uh",
        "um",
        "hmm",
        "hm",
        "erm",
        "huh",
        "mm",
        "mhm",
        "mm hmm",
        "you",
        "so",
        "thank you",
        "thank you for watching",
        "thanks for watching",
        "bye",
        "the",
        "it",
        "i'm",
        "i'm sorry",
    ];
    if ALWAYS_SILENCE_ARTIFACTS.contains(&joined.as_str()) {
        return true;
    }
    // Decline repeated single-filler Whisper loops like "so, so, so" or "oh oh"
    if norm_words.len() <= 5
        && norm_words
            .iter()
            .all(|w| matches!(w.as_str(), "so" | "oh" | "ah" | "uh" | "um" | "hmm" | "hm" | "you" | "mm" | "bye"))
    {
        return true;
    }

    // Short conversational interjections when total clip is short (<3.5s including 2s trailing silence)
    if samples_len <= 56000 {
        const SHORT_FILLERS: &[&str] = &["hey", "hi", "thanks", "okay", "ok", "yeah", "yea", "no"];
        if SHORT_FILLERS.contains(&joined.as_str()) {
            return true;
        }
    }
    false
}

/// Borderline neural wake detections (<0.94 confidence) vetoed ONLY when unconstrained offline Vosk
/// clearly transcribes multiple ordinary TV/chatter words with zero wake-like phonetics.
fn is_clearly_non_wake_tv_speech(vosk_txt: &str, min_words: usize) -> bool {
    let words: Vec<String> = vosk_txt
        .split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_ascii_alphanumeric())
                .to_ascii_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect();
    if words.len() < min_words {
        return false;
    }
    !words.iter().any(|w| {
        matches!(w.as_str(), "hey" | "hay" | "hi")
            || w.contains("mim")
            || w.contains("meem")
            || w.contains("mem")
            || w.contains("mir")
            || w.contains("mill")
            || w.contains("meer")
            || w.contains("mere")
            || w.contains("may")
            || w.contains("mey")
            || w.contains("amir")
    })
}

fn voice_worker(shared: Arc<SharedState>, env: HashMap<String, String>) {
    let base = &shared.base_dir;
    let voice_port = shared.voice_port;
    let base_voice = base.clone();
    std::thread::spawn(move || ensure_voice_server(&base_voice, voice_port));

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
    let mut kws = match NeuralWakeSpotter::load_default(base) {
        Ok(k) => k,
        Err(e) => {
            log_line(base, &format!("FATAL Neural KWS init failed: {}", e));
            return;
        }
    };
    log_line(
        base,
        &format!("OpenWakeWord Google Speech-Embedding Spotter loaded (thresh={:.2})", kws.threshold),
    );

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

    let mut ics_urls = Vec::new();
    for key in ["GCAL_ICS_URL", "CALENDAR_ICS_URLS"] {
        if let Some(raw) = env.get(key) {
            for u in raw.split([',', ';']) {
                let s = u.trim();
                if s.starts_with("http://") || s.starts_with("https://") {
                    ics_urls.push(s.to_string());
                }
            }
        }
    }
    let cal_mgr = Arc::new(Mutex::new(calendar::CalendarManager::load(Some(base.clone()), ics_urls)));
    let profile_mem = Arc::new(Mutex::new(memory::ProfileMemory::load_or_default(Some(base.join("mimir_profile.json")))));

    let mut brain = MimirBrain::new(groq_key.clone(), HaClient::new(ha_url, ha_token).with_cache_dir(base.clone()))
        .with_timer_mgr(shared.timer_mgr.clone())
        .with_calendar_mgr(cal_mgr.clone())
        .with_profile(profile_mem.clone());
    let ha_stop = shared.clone();
    brain.ha.start_background_refresh(move || ha_stop.stop.load(Ordering::Relaxed));
    let wake_chime = build_wake_detected_chime();
    let done_chime = build_done_detection_chime();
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

    let (bat_tx, bat_rx) = std::sync::mpsc::sync_channel::<(String, bool)>(8);
    let stop_shared = shared.clone();
    std::thread::spawn(move || {
        let mut mon = nectar::PhoneBatteryMonitor::new();
        for _ in 0..3 {
            if stop_shared.stop.load(Ordering::Relaxed) {
                return;
            }
            std::thread::sleep(Duration::from_secs(1));
        }
        while !stop_shared.stop.load(Ordering::Relaxed) {
            if let Some((pct, state, _charger)) = nectar::live_phone_battery() {
                let now_s = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs();
                if let Some(alert) = mon.evaluate(pct, &state, now_s) {
                    let _ = bat_tx.try_send(alert);
                }
            }
            for _ in 0..15 {
                if stop_shared.stop.load(Ordering::Relaxed) {
                    return;
                }
                std::thread::sleep(Duration::from_secs(1));
            }
        }
    });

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
            &format!("Mimir listening on WASAPI [{}] on PC for 'Hey Mimir'", mic.device_name),
        );
        update_status("listening");

        let mut pre_buf: VecDeque<(Vec<f32>, f32)> = VecDeque::with_capacity(55);
        let mut was_muted = false;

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

            if shared.muted.load(Ordering::Relaxed) {
                if !was_muted {
                    was_muted = true;
                    pre_buf.clear();
                    kws.reset();
                    spotter.reset();
                    shared.manual_trigger.store(false, Ordering::SeqCst);
                    update_status("muted");
                }
                match mic.rx.recv_timeout(Duration::from_millis(80)) {
                    Ok(_) => {
                        while mic.rx.try_recv().is_ok() {}
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                        log_line(base, "Mic stream disconnected, reopening...");
                        break;
                    }
                }
                continue;
            } else if was_muted {
                was_muted = false;
                while mic.rx.try_recv().is_ok() {}
                pre_buf.clear();
                kws.reset();
                spotter.reset();
                update_status(if adv_on {
                    if priv_on { "private + adv" } else { "advanced live" }
                } else {
                    standby_label()
                });
            }

            // 1. Check expired timers / recurring alarms & push phone notifications
            let expired_timers = shared.timer_mgr.lock().unwrap().poll_expired();
            for timer in expired_timers {
                log_line(base, &format!("Timer '{}' ({}s) EXPIRED!", timer.label, timer.duration_secs));
                let phone_title = if timer.is_reminder {
                    format!("Reminder: {}", timer.label)
                } else {
                    format!("Timer finished: {}", timer.label)
                };
                std::thread::spawn(move || {
                    let _ = nectar::notify_phone(&phone_title);
                });
                let _ = play_f32_wasapi(&wake_chime, 24000);
                let _ = play_f32_wasapi(&soft_pip, 44100);
                let msg = if timer.is_reminder {
                    format!("Reminder: {}. Would you like me to dismiss it or add more time?", timer.label)
                } else {
                    format!("Your {} timer is up! Would you like me to dismiss it or add more time?", timer.label)
                };
                if let Some(reply) = handle_interactive_followup(
                    &msg,
                    &mic.rx,
                    &mut agc,
                    voice_port,
                    &piper_exe,
                    &ryan_onnx,
                    base,
                    priv_on,
                    &mut spotter,
                    &groq_key,
                    &update_status,
                ) {
                    let lower = reply.to_ascii_lowercase();
                    if lower.contains("dismiss") || lower.contains("stop") || lower.contains("cancel") || lower.contains("okay") || lower.contains("thank") || lower.contains("got it") {
                        update_status("speaking");
                        let _ = speak_mimir(voice_port, &piper_exe, &ryan_onnx, "Timer dismissed.");
                        drain_mic(&mic.rx, Duration::from_millis(240));
                    } else if lower.contains("add") || lower.contains("snooze") || lower.contains("more") {
                        let extra_secs = timer::extract_duration_seconds(&lower).unwrap_or(300);
                        let (_, conf) = shared.timer_mgr.lock().unwrap().add_timer(extra_secs, &timer.label, timer.is_reminder);
                        update_status("speaking");
                        let _ = speak_mimir(voice_port, &piper_exe, &ryan_onnx, &conf);
                        drain_mic(&mic.rx, Duration::from_millis(240));
                    } else if let Ok(brain_reply) = brain.ask(&reply) {
                        update_status("speaking");
                        let _ = speak_mimir(voice_port, &piper_exe, &ryan_onnx, &brain_reply);
                        drain_mic(&mic.rx, Duration::from_millis(240));
                    }
                }
                last_tts_end = Instant::now();
                update_status(standby_label());
            }

            // 1b. Check due calendar events & alert PC + phone automatically
            let due_events = brain.calendar_mgr.lock().unwrap().poll_due_events();
            for ev in due_events {
                log_line(base, &format!("Calendar event DUE: '{}'", ev.title));
                if ev.notify_phone {
                    let t_push = format!("Schedule: {}", ev.title);
                    std::thread::spawn(move || {
                        let _ = nectar::notify_phone(&t_push);
                    });
                }
                let _ = play_f32_wasapi(&wake_chime, 24000);
                update_status("speaking");
                let _ = speak_mimir(
                    voice_port,
                    &piper_exe,
                    &ryan_onnx,
                    &format!("Scheduled reminder on your calendar: {}.", ev.title),
                );
                drain_mic(&mic.rx, Duration::from_millis(240));
                last_tts_end = Instant::now();
                update_status(standby_label());
            }

            // 1c. Proactive phone battery alerts (< 30% low battery & premature unplug alerts)
            while let Ok((bat_msg, is_unplug)) = bat_rx.try_recv() {
                log_line(base, &format!("Phone battery alert (unplug={}): {}", is_unplug, bat_msg));
                if !is_unplug {
                    let _ = std::thread::spawn(|| {
                        let _ = nectar::notify_phone("Phone battery below 30%");
                    });
                }
                let _ = play_f32_wasapi(&soft_pip, 44100);
                update_status("speaking");
                let _ = speak_mimir(voice_port, &piper_exe, &ryan_onnx, &bat_msg);
                drain_mic(&mic.rx, Duration::from_millis(240));
                last_tts_end = Instant::now();
                update_status(standby_label());
            }



            if adv_on {
                pre_buf.clear();
                spotter.reset();
                kws.reset();
                update_status(if priv_on { "private + adv" } else { "advanced live" });

                let t_cap = Instant::now();
                if let Some(samples) = record_command_raw_opts(
                    &mic.rx,
                    &mut agc,
                    12,
                    3,
                    Some(&shared.advanced_mode),
                ) {
                    let mut done_handle = Some(play_f32_wasapi_handle(done_chime.clone(), 24000));
                    let cap_dt = t_cap.elapsed().as_secs_f32();
                    let stt_audio = trim_trailing_silence_for_stt(&samples);
                    let wav_secs = stt_audio.len() as f32 / 16000.0;
                    adv_idle_start = Instant::now();
                    update_status("thinking");
                    let t0 = Instant::now();
                    let stt_res = if priv_on {
                        spotter.transcribe_offline_f32(stt_audio)
                    } else {
                        let wav = floats_to_wav16k(stt_audio);
                        groq_stt(&groq_key, &wav)
                    };
                    match stt_res {
                        Ok(text) => {
                            let stt_dt = t0.elapsed().as_secs_f32();
                            if text.trim().len() <= 1 {
                                if let Some(h) = done_handle.take() {
                                    let _ = h.join();
                                }
                                continue;
                            }
                            if last_tts_end.elapsed() < Duration::from_secs(4)
                                && is_self_echo(&text, &last_tts_reply)
                            {
                                log_line(base, &format!("Self-echo suppressed ({:.2}s STT): {}", stt_dt, nectar::scrub_sensitive_for_cloud(&text)));
                                if let Some(h) = done_handle.take() {
                                    let _ = h.join();
                                }
                                drain_mic(&mic.rx, Duration::from_millis(120));
                                continue;
                            }
                            let stt_tag = if priv_on { "Offline Vosk" } else { "STT" };
                            log_line(base, &format!("User [Adv] (cap={:.2}s, audio={:.2}s, {:.2}s {}): {}", cap_dt, wav_secs, stt_dt, stt_tag, nectar::scrub_sensitive_for_cloud(&text)));
                            let t1 = Instant::now();
                            match brain.ask(&text) {
                                Ok(reply) => {
                                    let llm_dt = t1.elapsed().as_secs_f32();
                                    *shared.last_backend.lock().unwrap() = brain.last_backend.clone();
                                    if brain.last_reply_sensitive {
                                        log_line(base, &format!("Mimir [Adv] ({}, {:.2}s): [Private Nectar Link response spoken locally — redacted]", brain.last_backend, llm_dt));
                                    } else {
                                        log_line(
                                            base,
                                            &format!("Mimir [Adv] ({}, {:.2}s): {}", brain.last_backend, llm_dt, reply),
                                        );
                                    }
                                    if let Some((b_secs, b_lbl)) = brain.pending_brave_timer.take() {
                                        let base_c = base.to_path_buf();
                                        std::thread::spawn(move || pc::open_brave_timer(&base_c, b_secs, &b_lbl));
                                    }
                                    if brain.pending_silent_tts {
                                        brain.pending_silent_tts = false;
                                        if let Some(h) = done_handle.take() {
                                            let _ = h.join();
                                        }
                                    } else {
                                        if let Some(h) = done_handle.take() {
                                            let _ = h.join();
                                        }
                                        update_status("speaking");
                                        if let Err(e) = speak_mimir(voice_port, &piper_exe, &ryan_onnx, &reply) {
                                            log_line(base, &format!("TTS error: {}", e));
                                        }
                                        // Flush acoustic reverb + speaker ring-out so Mimir never hears himself
                                        let drain_ms = if brain.last_reply_sensitive { 320 } else { 180 };
                                        drain_mic(&mic.rx, Duration::from_millis(drain_ms));
                                    }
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
                                    if let Some(h) = done_handle.take() {
                                        let _ = h.join();
                                    }
                                    let _ = speak_mimir(voice_port, &piper_exe, &ryan_onnx, "Sorry, I had a hiccup processing that.");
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
                        let _ = speak_mimir(voice_port, &piper_exe, &ryan_onnx, "Five minutes with no speech, returning to wake word standby.");
                        drain_mic(&mic.rx, Duration::from_millis(480));
                        last_tts_end = Instant::now();
                        update_status("listening");
                    }
                }
                continue;
            }

            // Standby Wake-Word Mode ("Hey Mimir" via Google-style Streaming Neural KWS)
            let mut manual = false;
            let mut wake_hit = None;

            if shared.manual_trigger.swap(false, Ordering::SeqCst) {
                manual = true;
            } else {
                match mic.rx.recv_timeout(Duration::from_millis(250)) {
                    Ok(raw_chunk) => {
                        let mut boosted_in = raw_chunk;
                        let (raw_rms, _) = agc.process_for_kws(&mut boosted_in);
                        if pre_buf.len() >= 30 {
                            pre_buf.pop_front();
                        }
                        pre_buf.push_back((boosted_in.clone(), raw_rms));
                        let chunk_is_voiced = raw_rms >= (agc.baseline_raw_rms * 1.45).max(0.00085);
                        if let Some(hit) = kws.process_f32_chunk(&boosted_in, chunk_is_voiced) {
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
                if max_rms < (agc.baseline_raw_rms * 1.40).max(0.00075) {
                    log_line(
                        base,
                        &format!(
                            "Wake '{}' skipped (too quiet: max_rms={:.5}, baseline={:.5})",
                            hit.tag, max_rms, agc.baseline_raw_rms
                        ),
                    );
                    kws.reset();
                    continue;
                }
                if hit.peak_prob < 0.94 {
                    let pre_pcm: Vec<f32> = pre_buf
                        .iter()
                        .rev()
                        .take(22)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .flat_map(|(c, _)| c.iter().copied())
                        .collect();
                    let pre_norm = normalize_peak(&pre_pcm);
                    let min_chatter_words = if hit.peak_prob < 0.85 { 3 } else { 4 };
                    if let Ok(v_txt) = spotter.transcribe_offline_f32(&pre_norm) {
                        if is_clearly_non_wake_tv_speech(&v_txt, min_chatter_words) {
                            log_line(
                                base,
                                &format!(
                                    "Wake '{}' vetoed as non-wake chatter (p={:.2}, vosk='{}')",
                                    hit.tag, hit.peak_prob, v_txt
                                ),
                            );
                            kws.reset();
                            continue;
                        }
                    }
                }
                log_line(
                    base,
                    &format!(
                        "Wake '{}' detected (p={:.2}, peak={:.2}, trailing={}, max_rms={:.5}, baseline={:.5})!",
                        hit.tag, hit.prob, hit.peak_prob, hit.has_trailing_speech, max_rms, agc.baseline_raw_rms
                    ),
                );
            } else {
                log_line(base, "PushToTalk triggered!");
            }

            update_status("listening command");
            let echo_guard = if wake_hit.is_some() {
                play_f32_wasapi_async(wake_chime.clone(), 24000);
                9
            } else {
                0
            };
            let t_cap = Instant::now();
            let samples_opt = if wake_hit.as_ref().map_or(false, |h| h.has_trailing_speech) {
                let mut combined: Vec<f32> = pre_buf
                    .iter()
                    .flat_map(|(c, _)| c.iter().copied())
                    .collect();
                // User is still speaking continuously: wait full 2.00s silence after they stop speaking
                if let Some(tail) = record_command_raw_guarded(&mic.rx, &mut agc, 2, 2, None, echo_guard) {
                    if tail.len() >= 1280 {
                        combined.extend_from_slice(&tail);
                    }
                }
                if combined.len() >= 4800 {
                    Some(normalize_peak(&combined))
                } else {
                    None
                }
            } else {
                // Allow full 0.66s detected tune + ~2.3s wait window while echo guard stops chime bleed -> 'Oh'
                let wait_secs = if wake_hit.is_some() { 3 } else { 2 };
                record_command_raw_guarded(&mic.rx, &mut agc, wait_secs, 3, None, echo_guard)
            };

            if let Some(samples) = samples_opt {
                // Start done_detection sound AND simultaneously begin STT -> LLM without waiting for chime!
                let mut done_handle = Some(play_f32_wasapi_handle(done_chime.clone(), 24000));
                let cap_dt = t_cap.elapsed().as_secs_f32();
                let sample_len = samples.len();
                let stt_audio = trim_trailing_silence_for_stt(&samples);
                let wav_secs = stt_audio.len() as f32 / 16000.0;
                update_status("thinking");
                let t0 = Instant::now();
                let stt_res = if priv_on {
                    spotter.transcribe_offline_f32(stt_audio)
                } else {
                    let wav = floats_to_wav16k(stt_audio);
                    groq_stt(&groq_key, &wav)
                };
                match stt_res {
                    Ok(raw_text) => {
                        let stt_dt = t0.elapsed().as_secs_f32();
                        let stt_tag = if priv_on { "Offline Vosk" } else { "STT" };
                        log_line(base, &format!("User (cap={:.2}s, audio={:.2}s, {:.2}s {}): {}", cap_dt, wav_secs, stt_dt, stt_tag, nectar::scrub_sensitive_for_cloud(&raw_text)));
                        let text = strip_wake_prefix(&raw_text);
                        if !is_non_command_after_wake(&text, sample_len) {
                            let t1 = Instant::now();
                            match brain.ask(&text) {
                                Ok(reply) => {
                                    let llm_dt = t1.elapsed().as_secs_f32();
                                    *shared.last_backend.lock().unwrap() = brain.last_backend.clone();
                                    if brain.last_reply_sensitive {
                                        log_line(base, &format!("Mimir ({}, {:.2}s): [Private Nectar Link response spoken locally — redacted]", brain.last_backend, llm_dt));
                                    } else {
                                        log_line(
                                            base,
                                            &format!("Mimir ({}, {:.2}s): {}", brain.last_backend, llm_dt, reply),
                                        );
                                    }
                                    if let Some((b_secs, b_lbl)) = brain.pending_brave_timer.take() {
                                        let base_c = base.to_path_buf();
                                        std::thread::spawn(move || pc::open_brave_timer(&base_c, b_secs, &b_lbl));
                                    }
                                    if brain.pending_silent_tts {
                                        brain.pending_silent_tts = false;
                                        if let Some(h) = done_handle.take() {
                                            let _ = h.join();
                                        }
                                    } else {
                                        if let Some(h) = done_handle.take() {
                                            let _ = h.join();
                                        }
                                        update_status("speaking");
                                        let t_tts = Instant::now();
                                        if let Err(e) = speak_mimir(voice_port, &piper_exe, &ryan_onnx, &reply) {
                                            log_line(base, &format!("TTS error: {}", e));
                                        } else {
                                            log_line(base, &format!("Spoken in {:.2}s", t_tts.elapsed().as_secs_f32()));
                                        }
                                        let drain_ms = if brain.last_reply_sensitive { 320 } else { 180 };
                                        drain_mic(&mic.rx, Duration::from_millis(drain_ms));
                                    }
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
                                    if brain.pending_antigravity_followup {
                                        brain.pending_antigravity_followup = false;
                                        let followup_prompt = "Would you like to give another prompt to Antigravity, or continue our conversation?";
                                        if let Some(user_resp) = handle_interactive_followup(
                                            followup_prompt,
                                            &mic.rx,
                                            &mut agc,
                                            voice_port,
                                            &piper_exe,
                                            &ryan_onnx,
                                            base,
                                            priv_on,
                                            &mut spotter,
                                            &groq_key,
                                            &update_status,
                                        ) {
                                            let lower = user_resp.to_ascii_lowercase();
                                            let is_nothing = [
                                                "no", "nothing", "none", "that's all", "that is all", "all good",
                                                "looks good", "sounds good", "thanks", "thank you", "cool", "fine", "never mind", "skip"
                                            ].iter().any(|c| lower == *c || lower == format!("{}.", c) || lower.starts_with(c));

                                            if is_nothing && !lower.contains("prompt") && !lower.contains("run") && !lower.contains("fix") && !lower.contains("tell") {
                                                update_status("speaking");
                                                let _ = speak_mimir(voice_port, &piper_exe, &ryan_onnx, "Glad to help, Gourav! I'll stand by whenever you need me.");
                                                drain_mic(&mic.rx, Duration::from_millis(480));
                                            } else {
                                                let clean_prompt = antigravity::clean_user_prompt(&user_resp);
                                                if !clean_prompt.is_empty() && (lower.contains("prompt") || lower.contains("tell") || lower.contains("ask") || lower.contains("give") || lower.contains("run") || lower.contains("fix") || lower.contains("build") || lower.contains("test")) {
                                                    let confirm_question = format!(
                                                        "You want me to prompt Antigravity with: {}. Should I confirm and send this?",
                                                        clean_prompt
                                                    );
                                                    if let Some(confirm_resp) = handle_interactive_followup(
                                                        &confirm_question,
                                                        &mic.rx,
                                                        &mut agc,
                                                        voice_port,
                                                        &piper_exe,
                                                        &ryan_onnx,
                                                        base,
                                                        priv_on,
                                                        &mut spotter,
                                                        &groq_key,
                                                        &update_status,
                                                    ) {
                                                        let lower_conf = confirm_resp.to_ascii_lowercase();
                                                        let conf_yes = [
                                                            "yes", "yeah", "confirm", "send", "sure", "do it", "go ahead", "okay", "ok", "please"
                                                        ].iter().any(|c| lower_conf.contains(c));
                                                        let conf_no = [
                                                            "no", "don't", "cancel", "stop", "never mind", "nope"
                                                        ].iter().any(|c| lower_conf.contains(c));

                                                        if conf_yes && !conf_no {
                                                            if let Some(hub) = antigravity::get_antigravity_hub() {
                                                                match antigravity::send_antigravity_prompt(&hub, &clean_prompt) {
                                                                    Ok(_) => {
                                                                        update_status("speaking");
                                                                        let _ = speak_mimir(voice_port, &piper_exe, &ryan_onnx, "Prompt confirmed and sent to Antigravity! I'll check in once it's done if you ask.");
                                                                        drain_mic(&mic.rx, Duration::from_millis(480));
                                                                    }
                                                                    Err(e) => {
                                                                        update_status("speaking");
                                                                        let _ = speak_mimir(voice_port, &piper_exe, &ryan_onnx, &format!("Could not send prompt to Antigravity: {}", e));
                                                                        drain_mic(&mic.rx, Duration::from_millis(480));
                                                                    }
                                                                }
                                                            } else {
                                                                update_status("speaking");
                                                                let _ = speak_mimir(voice_port, &piper_exe, &ryan_onnx, "Antigravity language server is not currently reachable.");
                                                                drain_mic(&mic.rx, Duration::from_millis(480));
                                                            }
                                                        } else {
                                                            update_status("speaking");
                                                            let _ = speak_mimir(voice_port, &piper_exe, &ryan_onnx, "Cancelled. I won't send anything to Antigravity.");
                                                            drain_mic(&mic.rx, Duration::from_millis(480));
                                                        }
                                                    }
                                                } else if let Ok(brain_reply) = brain.ask(&user_resp) {
                                                    update_status("speaking");
                                                    let _ = speak_mimir(voice_port, &piper_exe, &ryan_onnx, &brain_reply);
                                                    drain_mic(&mic.rx, Duration::from_millis(480));
                                                }
                                            }
                                        }
                                    }
                                }
                                Err(e) => {
                                    log_line(base, &format!("AI error: {}", e));
                                    if let Some(h) = done_handle.take() {
                                        let _ = h.join();
                                    }
                                    let _ = speak_mimir(
                                        voice_port,
                                        &piper_exe,
                                        &ryan_onnx,
                                        "Sorry, I could not process that right now.",
                                    );
                                    drain_mic(&mic.rx, Duration::from_millis(480));
                                }
                            }
                        } else {
                            log_line(
                                base,
                                &format!(
                                    "Declined as nothing said after wake ('{}').",
                                    nectar::scrub_sensitive_for_cloud(&text)
                                ),
                            );
                        }
                    }
                    Err(e) => {
                        log_line(base, &format!("STT error: {}", e));
                        if let Some(h) = done_handle.take() {
                            let _ = h.join();
                        }
                        let _ = speak_mimir(
                            voice_port,
                            &piper_exe,
                            &ryan_onnx,
                            "I could not reach transcription right now.",
                        );
                        drain_mic(&mic.rx, Duration::from_millis(480));
                    }
                }
            } else {
                log_line(base, "Declined as nothing said (2.0s silence after wake).");
            }

            pre_buf.clear();
            kws.reset();
            spotter.reset();
            if shared.advanced_mode.load(Ordering::Relaxed) {
                update_status(if shared.private_mode.load(Ordering::Relaxed) { "private + adv" } else { "advanced live" });
            } else {
                update_status(standby_label());
            }
        }
    }
    log_line(base, "Mimir voice worker exited.");
}

fn load_mimir_tray_icon(hinst: HANDLE, muted: bool) -> HICON {
    unsafe {
        let cx = GetSystemMetrics(SM_CXSMICON).max(16);
        let cy = GetSystemMetrics(SM_CYSMICON).max(16);
        let res_id: usize = if muted { 2 } else { 1 };
        let res_icon = LoadImageW(
            hinst,
            res_id as *const u16,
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
            lbColor: if muted { 0x000A0A28 } else { 0x00261309 },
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

        // COLORREF is 0x00BBGGRR: crimson red when muted, golden yellow when active
        let ring_color = if muted { 0x001818E0 } else { 0x0000D4FF };
        let inner_color = if muted { 0x002828FF } else { 0x0018E0FF };
        let ring_pen = CreatePen(PS_SOLID as i32, 3, ring_color);
        let inner_brush = CreateBrushIndirect(&LOGBRUSH {
            lbStyle: 0,
            lbColor: inner_color,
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

fn toggle_tray_mute_state(st: &SharedState) -> bool {
    // Flip muted atomically and return new state
    !st.muted.fetch_xor(true, Ordering::SeqCst)
}

unsafe fn toggle_tray_mute_ui(hwnd: HWND, st: &SharedState) {
    let next = toggle_tray_mute_state(st);
    log_line(&st.base_dir, &format!("Tray Mute -> {}", next));
    set_tray_tip(hwnd, st);
}

unsafe extern "system" fn wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_TRAYICON => {
            let ev = lparam as u32;
            if ev == WM_LBUTTONUP {
                if let Some(st) = GLOBAL_STATE.get() {
                    toggle_tray_mute_ui(hwnd, st);
                }
            } else if ev == WM_RBUTTONUP {
                let hmenu = CreatePopupMenu();
                let is_muted = GLOBAL_STATE
                    .get()
                    .map(|s| s.muted.load(Ordering::Relaxed))
                    .unwrap_or(false);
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
                    to_wide("Listen Now (Hey Mimir)").as_ptr(),
                );
                AppendMenuW(
                    hmenu,
                    MF_STRING | if is_muted { MF_CHECKED } else { MF_UNCHECKED },
                    ID_TOGGLE_MUTE,
                    to_wide(if is_muted { "Unmute" } else { "Mute" }).as_ptr(),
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
                    to_wide("View Mimir Log").as_ptr(),
                );
                AppendMenuW(hmenu, MF_SEPARATOR, 0, std::ptr::null());
                AppendMenuW(hmenu, MF_STRING, ID_EXIT, to_wide("Exit Mimir").as_ptr());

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
                    ID_LISTEN_NOW => {
                        if st.muted.swap(false, Ordering::SeqCst) {
                            log_line(&st.base_dir, "Tray Mute -> false (Listen Now clicked)");
                            set_tray_tip(hwnd, st);
                        }
                        st.manual_trigger.store(true, Ordering::SeqCst);
                    }
                    ID_TOGGLE_MUTE => toggle_tray_mute_ui(hwnd, st),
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
                        let logp = st.base_dir.join("mimir.log").to_string_lossy().to_string();
                        let _ = Command::new("notepad.exe").arg(logp).spawn();
                    }
                    ID_EXIT => {
                        log_line(&st.base_dir, "Mimir exit clicked from tray menu.");
                        st.stop.store(true, Ordering::SeqCst);
                        shutdown_voice_server(st.voice_port);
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
    PathBuf::from(r"C:\Users\Gourav\Documents\GitHub\Mimir")
}

fn main() {
    let mutex_name = to_wide("Local\\Mimir_Voice_Assistant_Single");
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
        .get("MIMIR_HTTP_PORT")
        .or_else(|| env.get("JARVIS_HTTP_PORT"))
        .or_else(|| env.get("ATLAS_HTTP_PORT"))
        .and_then(|s| s.parse().ok())
        .unwrap_or(9877);
    let voice_port: u16 = env
        .get("MIMIR_VOICE_PORT")
        .and_then(|s| s.parse().ok())
        .unwrap_or(9878);

    let timer_mgr = Arc::new(Mutex::new(TimerManager::load(base_dir.join("mimir_reminders.json"))));
    let shared = Arc::new(SharedState {
        status: Mutex::new("starting".into()),
        mic_name: Mutex::new("detecting...".into()),
        last_backend: Mutex::new("groq".into()),
        stop: AtomicBool::new(false),
        manual_trigger: AtomicBool::new(false),
        advanced_mode: AtomicBool::new(false),
        private_mode: AtomicBool::new(false),
        muted: AtomicBool::new(false),
        icon_active: AtomicUsize::new(0),
        icon_muted: AtomicUsize::new(0),
        base_dir: base_dir.clone(),
        ha_url,
        voice_port,
        hwnd: Mutex::new(0),
        timer_mgr: timer_mgr.clone(),
        pending_announcements: Mutex::new(VecDeque::new()),
    });

    let _ = GLOBAL_STATE.set(shared.clone());
    start_health_http(http_port, shared.clone());

    let shared_worker = shared.clone();
    std::thread::spawn(move || voice_worker(shared_worker, env));

    unsafe {
        let hinst = GetModuleHandleW(std::ptr::null());
        let cls = to_wide("MimirNativeTrayWnd");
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
            to_wide("Mimir").as_ptr(),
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

        let icon_active = load_mimir_tray_icon(hinst, false);
        let icon_muted = load_mimir_tray_icon(hinst, true);
        shared.icon_active.store(icon_active as usize, Ordering::Relaxed);
        shared.icon_muted.store(icon_muted as usize, Ordering::Relaxed);
        let mut nid: NOTIFYICONDATAW = std::mem::zeroed();
        nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
        nid.hWnd = hwnd;
        nid.uID = 1;
        nid.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP;
        nid.uCallbackMessage = WM_TRAYICON;
        nid.hIcon = icon_active;
        let tip = "Mimir (starting)";
        for (dst, src) in nid.szTip.iter_mut().zip(tip.encode_utf16().take(127)) {
            *dst = src;
        }
        Shell_NotifyIconW(NIM_ADD, &nid);

        let mut msg: MSG = std::mem::zeroed();
        while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }

        shutdown_voice_server(voice_port);
        log_line(&shared.base_dir, "Mimir UI loop exited.");
        nid.uFlags = 0;
        Shell_NotifyIconW(NIM_DELETE, &nid);
        if !icon_active.is_null() {
            DestroyIcon(icon_active);
        }
        if !icon_muted.is_null() {
            DestroyIcon(icon_muted);
        }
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
        assert_eq!(audio::format_for_speech("Mimir is ready"), "Mee-meer is ready");
        assert_eq!(
            audio::format_for_speech("Set a 10\u{2011}second timer, Mimir."),
            "Set a 10-second timer, Mee-meer."
        );
        assert_eq!(strip_wake_prefix("Hey Mimir, open Valorant"), "open Valorant");
        assert_eq!(
            strip_wake_prefix("Hey Mimir. What time is sunrise?"),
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
    fn test_vosk_mimir_no_false_positives() {
        let _guard = VOSK_TEST_LOCK.lock().unwrap();
        let base = PathBuf::from(r"C:\Users\Gourav\Documents\GitHub\Mimir");
        let vosk_dir = base.join("models\\vosk-model-small-en-in-0.4");
        let mut spotter = VoskWakeSpotter::new(&base, &vosk_dir).expect("vosk init");

        for (phrase, expect) in [
            ("Hey Mimir", true),
            ("Hey Mi-mir", true),
            ("Hey Mih-mir", true),
            ("Hey Mim-ir", true),
            ("Hey Memer", true),
            ("Hey Mimr", true),
            ("Hey Mee-meer", true),
            ("Hey Mee-meer, how is the weather today?", true),
            ("Hey Mi-mir, open Valorant", true),
            ("Mee-meer", false),
            ("May-mere", false),
            ("Mimir", false),
            ("Hey May-mere", true),
            ("Hey", false),
            ("Hey remember to check that", false),
            ("Hey my friend how are you", false),
            ("Hey look in the mirror", false),
            ("Can you check my mirror", false),
            ("I am a member of this", false),
            ("Hey guys welcome back to the video", false),
            ("Remember to look in the mirror", false),
            ("Playing sound through my speakers", false),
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
            // 600ms trailing silence triggers 320ms fast-finalize cleanly just like live standby loop
            for idx in 0..9600 {
                sig.push(((idx as f32 * 0.37).sin()) * 0.0003);
            }

            let mut agc = SoftMicAgc::new();
            let mut hits = Vec::new();
            let mut saw_v = false;
            let mut quiet_c: u8 = 0;
            for ch in sig.chunks(1280) {
                let mut buf = ch.to_vec();
                let (raw_rms, boosted) = agc.process_for_kws(&mut buf);
                if raw_rms >= (agc.baseline_raw_rms * 1.35).max(0.00075) {
                    saw_v = true;
                    quiet_c = 0;
                } else if saw_v {
                    quiet_c = quiet_c.saturating_add(1);
                }
                if let Some(hit) = spotter.process_f32_chunk(&boosted) {
                    hits.push(hit);
                    saw_v = false;
                    quiet_c = 0;
                } else if saw_v && quiet_c >= 4 {
                    if let Some(hit) = spotter.finalize_speech() {
                        hits.push(hit);
                    }
                    saw_v = false;
                    quiet_c = 0;
                }
            }
            println!(
                "0.008x Vosk Mimir | {:44} | expect={} | hits={:?}",
                phrase, expect, hits
            );
            assert_eq!(
                !hits.is_empty(),
                expect,
                "Failed Mimir Vosk check for '{}'",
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
        for _ in 0..27 {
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
        assert_eq!(stats["assistant"], "Mimir");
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

        assert_eq!(
            pc::detect_pc_intent("Open brave."),
            Some("Opening Brave on your PC.".to_string())
        );
        assert_eq!(
            pc::detect_pc_intent("You can open my default browser and open youtube.com there."),
            Some("Opening YouTube in your default browser now.".to_string())
        );
        assert_eq!(
            pc::detect_pc_intent("Can you open Spotify and resume playing?"),
            Some("Spotify is launching now and resuming playback.".to_string())
        );
    }

    #[test]
    fn test_ha_and_groq_brain_pc_identity_and_advanced_mode() {
        let base = PathBuf::from(r"C:\Users\Gourav\Documents\GitHub\Mimir");
        let env = load_env(&base.join(".env"));
        let mut ha = HaClient::new(env["HA_URL"].clone(), env["HA_TOKEN"].clone());
        let t_ha = Instant::now();
        let summary = ha.get_summary();
        let ha_dt = t_ha.elapsed();
        assert!(
            ha_dt < Duration::from_secs(4),
            "HA summary check took too long ({:?}) — connect timeout regression",
            ha_dt
        );
        if !summary.is_empty() {
            assert!(summary.contains("Next sunrise"), "Missing sunrise");
            assert!(summary.contains("Daily weather forecast"), "Missing forecast");
        } else {
            println!("HP HA server offline during test (failed fast in {:?})", ha_dt);
            // Second call must hit negative cache in <5ms
            let t_cached = Instant::now();
            assert!(ha.get_summary().is_empty());
            assert!(t_cached.elapsed() < Duration::from_millis(20));
        }

        let mut brain = MimirBrain::new(env["GROQ_API_KEY"].clone(), ha);
        let ans_host = brain
            .ask("Which computer are you currently running on? My HP laptop or my Windows PC?")
            .expect("host ask failed");
        println!("Identity reply ({}): {}", brain.last_backend, ans_host);
        assert!(
            ans_host.to_ascii_lowercase().contains("pc") || ans_host.to_ascii_lowercase().contains("desktop"),
            "Expected Mimir to confirm running on PC, got: {}",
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
            nectar::detect_nectar_intent("Check all device stats"),
            Some(nectar::NectarQuery::AllDeviceStats)
        );
        assert_eq!(
            nectar::detect_nectar_intent("Check my phone stats"),
            Some(nectar::NectarQuery::PhoneStats)
        );
        assert_eq!(
            nectar::detect_nectar_intent("Tell me about my phone's battery."),
            Some(nectar::NectarQuery::PhoneStats)
        );
        assert_eq!(
            nectar::detect_nectar_intent("Can you open Ampere app on my phone?"),
            Some(nectar::NectarQuery::OpenPhoneApp {
                target: "ampere".to_string(),
                mirror_on_pc: false,
            })
        );
        assert_eq!(
            nectar::detect_nectar_intent("Open YouTube on my phone"),
            Some(nectar::NectarQuery::OpenPhoneApp {
                target: "youtube".to_string(),
                mirror_on_pc: false,
            })
        );
        assert_eq!(pc::detect_pc_intent("Open YouTube on my phone"), None);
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
        let mut isolated_brain = MimirBrain::new(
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

        let r_all_stats = isolated_brain
            .ask("Check all device stats")
            .expect("local all device stats failed");
        assert_eq!(isolated_brain.last_backend, "local-nectar");
        assert!(r_all_stats.contains("On your PC") && r_all_stats.contains("Your phone"));
        println!("All device stats -> {}", r_all_stats);

        let r_bat = isolated_brain
            .ask("Can you tell me my phone's battery right now and current charging status as well?")
            .expect("phone battery query failed");
        assert_eq!(isolated_brain.last_backend, "local-nectar");
        assert!(r_bat.contains("Your phone"));
        assert!(!r_bat.contains("M2010J19SI"));
        println!("Phone battery -> {}", r_bat);

        let r_repeat = isolated_brain
            .ask("Oh, tell me what you just said.")
            .expect("repeat memory query failed");
        assert_eq!(isolated_brain.last_backend, "local-memory");
        assert!(r_repeat.contains("Your phone"));
        println!("Repeat check -> {}", r_repeat);

        let r_phone_app = isolated_brain
            .ask("Open YouTube on my phone")
            .expect("local phone app launch failed");
        assert_eq!(isolated_brain.last_backend, "local-nectar");
        assert!(!r_phone_app.is_empty());
        println!("Phone app open -> {}", r_phone_app);

        let r_ampere = isolated_brain
            .ask("Can you open Ampere app on my phone?")
            .expect("Ampere local path failed");
        assert_eq!(isolated_brain.last_backend, "local-nectar");
        assert!(!r_ampere.is_empty());
        assert!(!r_ampere.contains("Wireless ADB") && !r_ampere.contains("Wireless Debugging"));
        println!("Ampere open -> {}", r_ampere);

        let _guard = VOSK_TEST_LOCK.lock().unwrap();
        let base = PathBuf::from(r"C:\Users\Gourav\Documents\GitHub\Mimir");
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

    #[test]
    fn test_timers_and_antigravity_notifications() {
        let env = load_env(&PathBuf::from(r"C:\Users\Gourav\Documents\GitHub\Mimir\.env"));
        let ha = HaClient::new("http://127.0.0.1:8123".into(), "".into());
        let timer_mgr = Arc::new(Mutex::new(TimerManager::new()));
        let cal_mgr = Arc::new(Mutex::new(calendar::CalendarManager::load(None, Vec::new())));
        let mut brain = MimirBrain::new(env["GROQ_API_KEY"].clone(), ha)
            .with_timer_mgr(timer_mgr.clone())
            .with_calendar_mgr(cal_mgr.clone());

        // 1. Test "Can you set a timer for 5 minutes please?"
        let r1 = brain.ask("Can you set a timer for 5 minutes please?").expect("timer set failed");
        assert_eq!(brain.last_backend, "local-timer");
        assert!(r1.contains("Timer set for 5 minutes"));
        assert!(brain.pending_silent_tts);
        assert!(brain.pending_brave_timer.is_some());
        assert_eq!(timer_mgr.lock().unwrap().timers.len(), 1);

        // 2. Test "Can you remind me after 5 minutes?"
        let r2 = brain.ask("Can you remind me after 5 minutes?").expect("reminder set failed");
        assert_eq!(brain.last_backend, "local-timer");
        assert!(r2.contains("Reminder set for 5 minutes"));
        assert!(!brain.pending_silent_tts);
        assert_eq!(timer_mgr.lock().unwrap().timers.len(), 2);

        // 3. Test status check
        let r3 = brain.ask("How much time is left on my timer?").expect("status failed");
        assert_eq!(brain.last_backend, "local-timer");
        assert!(r3.contains("remaining"));

        // 4. Test cancel timer + recurring daily reminder + smart cancellation
        let r4 = brain.ask("Cancel the timer").expect("cancel failed");
        assert_eq!(brain.last_backend, "local-timer");
        assert!(r4.contains("Cancelled"));

        let r_daily = brain.ask("Tell me everyday that im getting late at 8 am").expect("daily reminder failed");
        assert!(r_daily.contains("Daily reminder set for 8:00 AM"));
        let r_off = brain.ask("Turn off reminder about 8 pm late").expect("daily cancel failed");
        assert!(r_off.contains("Turned off daily reminder"));

        // 4b. Test Calendar add + query restore-point follow-up
        let r_add_cal = brain.ask("Add make a restore point to my schedule today and my phone should notify me").expect("cal add failed");
        assert_eq!(brain.last_backend, "local-calendar");
        assert!(r_add_cal.contains("make a restore point"));
        let r_q_cal = brain.ask("Oh, what is on my schedule today?").expect("cal query failed");
        assert_eq!(brain.last_backend, "local-calendar");
        assert!(r_q_cal.to_ascii_lowercase().contains("make a restore point"));
        assert!(brain.pending_schedule_restore);

        // 5. Test summary cleaning for speech
        let raw_md = "```json\n{\"test\": 1}\n```\n# Header\nThis is the completed task. Everything is working smoothly.\n```rust\nfn main() {}\n```";
        let cleaned = clean_summary_for_speech(raw_md);
        assert!(!cleaned.contains("```"));
        assert!(!cleaned.contains("# Header"));
        assert!(cleaned.contains("completed task"));

        // 6. Test notification queuing
        let shared = Arc::new(SharedState {
            status: Mutex::new("listening".into()),
            mic_name: Mutex::new("mic".into()),
            last_backend: Mutex::new("groq".into()),
            stop: AtomicBool::new(false),
            manual_trigger: AtomicBool::new(false),
            advanced_mode: AtomicBool::new(false),
            private_mode: AtomicBool::new(false),
            muted: AtomicBool::new(false),
            icon_active: AtomicUsize::new(0),
            icon_muted: AtomicUsize::new(0),
            base_dir: PathBuf::from(r"C:\Users\Gourav\Documents\GitHub\Mimir"),
            ha_url: "".into(),
            voice_port: 9878,
            hwnd: Mutex::new(0),
            timer_mgr: timer_mgr.clone(),
            pending_announcements: Mutex::new(VecDeque::new()),
        });

        shared.pending_announcements.lock().unwrap().push_back(AntigravityNotification {
            summary: "Done updating Mimir.".into(),
            question: "Would you like to hear what was done?".into(),
            details: "".into(),
        });
        assert_eq!(shared.pending_announcements.lock().unwrap().len(), 1);
        let popped = shared.pending_announcements.lock().unwrap().pop_front().unwrap();
        assert_eq!(popped.summary, "Done updating Mimir.");
    }

    #[test]
    fn test_kws_python_rust_parity_and_streaming() {
        let base = PathBuf::from(r"C:\Users\Gourav\Documents\GitHub\Mimir");
        let vec_json: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(base.join("rust_mimir\\assets\\oww_test_vectors.json"))
                .expect("oww_test_vectors.json missing"),
        )
        .expect("parse oww_test_vectors.json");

        let mut kws = NeuralWakeSpotter::load_default(&base).expect("NeuralWakeSpotter init failed");

        for key in ["pos", "neg"] {
            let entry = &vec_json[key];
            let samples: Vec<f32> = entry["samples"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            let t0 = Instant::now();
            let (peak, probs, _first8) = kws.score_oww_clip(&samples);
            let dt = t0.elapsed();
            let ref_peak = entry["peak_prob"].as_f64().unwrap() as f32;
            assert!(
                (peak - ref_peak).abs() < 0.005,
                "OWW prob parity drift {}: rust={:.4} py={:.4}",
                key,
                peak,
                ref_peak
            );
            println!(
                "OWW parity [{}]: rust_peak={:.4} py_peak={:.4} ({:.2}ms for {} hops)",
                key,
                peak,
                ref_peak,
                dt.as_secs_f32() * 1000.0,
                probs.len()
            );
        }

        // Streaming phrase check through SoftMicAgc (Piper neural voice + real log adversarial traps)
        let mut false_pos = Vec::new();
        let mut misses = Vec::new();
        for (phrase, expect) in [
            ("Hey Mimir", true),
            ("Hey Mi-mir", true),
            ("Hey Mih-mir", true),
            ("Hey Mim-ir", true),
            ("Hey Mee-mir", true),
            ("Hey May-mere", true),
            ("Hemimir", true),
            ("Hey Mi-mir, open Valorant", true),
            ("Hey Mimir, set a timer for ten minutes", true),
            ("Mee-meer", false),
            ("May-mere", false),
            ("Mimir", false),
            ("Hey", false),
            ("memoir", false),
            ("memoir in american english however this is normally pronounced as memoir", false),
            ("along with A, B, Start and Select", false),
            ("Launching the WhatsApp application on my physical phone", false),
            ("Hey remember to check that", false),
            ("Hey my friend how are you", false),
            ("Hey look in the mirror", false),
            ("Can you check my mirror", false),
            ("I am a member of this", false),
            ("Hey guys welcome back to the video", false),
            ("Remember to look in the mirror", false),
            ("Playing sound through my speakers", false),
            ("Come to the TV", false),
        ] {
            kws.reset();
            let speech = piper_synth_16k_test(&base, phrase);
            let mut sig = vec![0.0f32; 24000];
            for (idx, s) in sig.iter_mut().enumerate() {
                *s = ((idx as f32 * 0.37).sin()) * 0.0003;
            }
            for s in &speech {
                sig.push(s * 0.008);
            }
            for idx in 0..16000 {
                sig.push(((idx as f32 * 0.37).sin()) * 0.0003);
            }
            let mut agc = SoftMicAgc::new();
            let mut hit_prob = 0.0f32;
            let mut triggered = false;
            for ch in sig.chunks(1280) {
                let mut buf = ch.to_vec();
                let (raw_rms, _) = agc.process_for_kws(&mut buf);
                let voiced = raw_rms >= (agc.baseline_raw_rms * 1.45).max(0.00085);
                if let Some(hit) = kws.process_f32_chunk(&buf, voiced) {
                    triggered = true;
                    hit_prob = hit_prob.max(hit.peak_prob);
                } else {
                    hit_prob = hit_prob.max(kws.last_prob());
                }
            }
            println!("OWW stream | {:60} | expect={} | trig={} (peak={:.3})", phrase, expect, triggered, hit_prob);
            if expect && !triggered {
                misses.push(phrase);
            } else if !expect && triggered {
                false_pos.push(phrase);
            }
        }
        assert!(misses.is_empty(), "OpenWakeWord missed positive phrases: {:?}", misses);
        assert!(false_pos.is_empty(), "OpenWakeWord false positives: {:?}", false_pos);
    }

    #[test]
    fn test_two_second_silence_and_nothing_said() {
        // 1. Bare wake phrases + punctuation must strip to "" and trigger nothing-said decline
        assert_eq!(strip_wake_prefix("Hey Mimir"), "");
        assert_eq!(strip_wake_prefix("Hey Mimir?"), "");
        assert_eq!(strip_wake_prefix("Hey, Mimir!"), "");
        assert_eq!(strip_wake_prefix("Mimir..."), "");
        assert_eq!(strip_wake_prefix("Mimir's battery?"), "Mimir's battery?");
        assert_eq!(strip_wake_prefix("Hey Mimir, open Valorant"), "open Valorant");

        assert!(is_non_command_after_wake("", 6400));
        assert!(is_non_command_after_wake("Oh.", 6400));
        assert!(is_non_command_after_wake("Oh.", 80000));
        assert!(is_non_command_after_wake("you", 38400));
        assert!(is_non_command_after_wake("so", 80000));
        assert!(is_non_command_after_wake("so, so, so", 80000));
        assert!(is_non_command_after_wake("Thank you.", 80000));
        assert!(!is_non_command_after_wake("so tell me the time", 80000));
        assert!(!is_non_command_after_wake("stop", 38400));
        assert!(!is_non_command_after_wake("time", 38400));
        assert!(!is_non_command_after_wake("status", 38400));
        assert!(is_clearly_non_wake_tv_speech("and here we see s frank hunter approaching", 3));
        assert!(is_clearly_non_wake_tv_speech("like basically we can do a quick test", 4));
        assert!(!is_clearly_non_wake_tv_speech("hey may mere open valorant", 3));
        assert!(!is_clearly_non_wake_tv_speech("hey mirror", 3));
        assert!(!is_clearly_non_wake_tv_speech("", 3));

        // 2. Empty 2.0s after wake -> record_command_raw must return None cleanly in ~2.0s ("nothing said")
        let (tx_empty, rx_empty) = std::sync::mpsc::sync_channel(64);
        let mut agc_empty = SoftMicAgc::new();
        agc_empty.baseline_raw_rms = 0.0003;
        std::thread::spawn(move || {
            for _ in 0..30 {
                if tx_empty.send(vec![0.0002f32; 1280]).is_err() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(80));
            }
        });
        let t_empty = Instant::now();
        let rec_empty = record_command_raw(&rx_empty, &mut agc_empty);
        let empty_dt = t_empty.elapsed();
        assert!(rec_empty.is_none(), "2s silence must return None (nothing said)");
        assert!(
            empty_dt >= Duration::from_millis(1850) && empty_dt <= Duration::from_millis(2600),
            "2s empty wait took {:?}",
            empty_dt
        );

        // 3. Speech + 1.1s mid-sentence pause + more speech + 2.0s silence MUST NOT prematurely cut off at 1.1s!
        let (tx, rx) = std::sync::mpsc::sync_channel(128);
        let mut agc = SoftMicAgc::new();
        agc.baseline_raw_rms = 0.0003;
        let _ = tx.send(vec![0.0002f32; 1280]);
        for _ in 0..6 {
            let _ = tx.send(vec![0.04f32; 1280]); // Part 1 (480ms)
        }
        for _ in 0..14 {
            let _ = tx.send(vec![0.0002f32; 1280]); // 1.12s pause (must NOT cut off!)
        }
        for _ in 0..6 {
            let _ = tx.send(vec![0.04f32; 1280]); // Part 2 (480ms)
        }
        for _ in 0..27 {
            let _ = tx.send(vec![0.0002f32; 1280]); // 2.16s final silence (>=25 chunks)
        }
        let rec = record_command_raw(&rx, &mut agc).expect("should capture both parts across 1.1s pause");
        // Expect 2 chunks preroll + 6 + 14 + 6 + 25 = 53 chunks (67,840 samples)
        assert!(
            rec.len() >= 50 * 1280,
            "1.12s pause cut off early! len={} samples (<64000)",
            rec.len()
        );
    }

    #[test]
    fn test_tray_mute_toggle_and_tooltip() {
        let st = SharedState {
            status: Mutex::new("listening".into()),
            mic_name: Mutex::new("TestMic".into()),
            last_backend: Mutex::new("groq".into()),
            stop: AtomicBool::new(false),
            manual_trigger: AtomicBool::new(false),
            advanced_mode: AtomicBool::new(false),
            private_mode: AtomicBool::new(false),
            muted: AtomicBool::new(false),
            icon_active: AtomicUsize::new(0),
            icon_muted: AtomicUsize::new(0),
            base_dir: PathBuf::from("."),
            ha_url: String::new(),
            voice_port: 9878,
            hwnd: Mutex::new(0),
            timer_mgr: Arc::new(Mutex::new(TimerManager::new())),
            pending_announcements: Mutex::new(VecDeque::new()),
        };

        assert!(!st.muted.load(Ordering::Relaxed));
        assert_eq!(format_tray_tip("listening", false, false, false), "Mimir (listening)");
        assert!(toggle_tray_mute_state(&st));
        assert!(st.muted.load(Ordering::Relaxed));
        assert!(format_tray_tip("muted", true, false, false).contains("MUTED"));
        assert!(!toggle_tray_mute_state(&st));
        assert!(!st.muted.load(Ordering::Relaxed));
    }

    #[test]
    fn test_mimir_sarcastic_persona() {
        let base = PathBuf::from(r"C:\Users\Gourav\Documents\GitHub\Mimir");
        let env = load_env(&base.join(".env"));
        let ha = HaClient::new(String::new(), String::new());
        let mut brain = MimirBrain::new(env["GROQ_API_KEY"].clone(), ha);

        let r_beer = brain.ask("Beer please.").expect("beer banter failed");
        println!("Persona [Beer please] ({}): {}", brain.last_backend, r_beer);
        let bl = r_beer.to_ascii_lowercase();
        assert!(!bl.contains("cannot procure") && !bl.contains("unable to procure") && !bl.contains("as an ai"),
            "Too robotic on meme prompt: {}", r_beer);
        assert!(!r_beer.contains('*') && !r_beer.contains("<think>"), "Formatting leak: {}", r_beer);

        let r_roast = brain.ask("Why am I still single while watching couples on Instagram reels?").expect("roast failed");
        println!("Persona [Reels/Single] ({}): {}", brain.last_backend, r_roast);
        assert!(!r_roast.is_empty() && !r_roast.contains('*'));
    }

    #[test]
    fn test_goodnight_local_and_custom_chimes_echo_guard() {
        // 1. Offline / zero-cloud local goodnight + Hey Mimid strip_wake_prefix
        assert_eq!(strip_wake_prefix("Hey Mimid, I said goodnight."), "I said goodnight.");
        assert!(detect_goodnight_intent("Good night."));
        assert!(detect_goodnight_intent("I said goodnight."));
        assert!(!detect_goodnight_intent("What does good night mean?"));

        let mut isolated = MimirBrain::new("INVALID_CLOUD_KEY".into(), HaClient::new(String::new(), String::new()));
        let g1 = isolated.ask("Good night.").expect("good night should run locally without Groq");
        assert_eq!(isolated.last_backend, "local-goodnight");
        assert!(isolated.pending_goodnight);
        assert!(!g1.is_empty());

        isolated.pending_goodnight = false;
        let g2 = isolated.ask(&strip_wake_prefix("Hey Mimid, I said goodnight.")).expect("goodnight follow-up should run locally");
        assert_eq!(isolated.last_backend, "local-goodnight");
        assert!(isolated.pending_goodnight);
        assert!(!g2.is_empty());

        // 2. Embedded 24kHz custom MP3 chimes match decoded detected.mp3 & done detection.mp3 (~0.661s = 15,872 samples)
        let wake_pcm = build_wake_detected_chime();
        let done_pcm = build_done_detection_chime();
        assert_eq!(wake_pcm.len(), 15872);
        assert_eq!(done_pcm.len(), 15872);

        // 3. Echo-guarded command capture ignores 0.66s chime bleed (<0.015 RMS in first 9 chunks)
        let (tx_bleed, rx_bleed) = std::sync::mpsc::sync_channel(64);
        let mut agc_bleed = SoftMicAgc::new();
        agc_bleed.baseline_raw_rms = 0.0003;
        std::thread::spawn(move || {
            for i in 0..38 {
                let amp = if i < 8 { 0.005f32 } else { 0.0002f32 };
                if tx_bleed.send(vec![amp; 1280]).is_err() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(80));
            }
        });
        let bleed_rec = record_command_raw_guarded(&rx_bleed, &mut agc_bleed, 3, 3, None, 9);
        assert!(bleed_rec.is_none(), "Speaker chime bleed during echo guard must not trigger command capture");
    }
}

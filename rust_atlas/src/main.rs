#![windows_subsystem = "windows"]
//! Atlas — Ultra-light native Windows Rust voice assistant with Win32 System Tray.

mod audio;
mod brain;
mod ha;
mod vosk;

use audio::{
    build_chime_samples, drain_mic, floats_to_wav16k, open_wasapi_16k, play_f32_wasapi,
    record_command_raw, speak_piper_ryan, SoftMicAgc,
};
use brain::{groq_stt, AiMode, AtlasBrain, LocalLlmManager};
use ha::HaClient;
use vosk::VoskWakeSpotter;

use std::collections::HashMap;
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
    PostQuitMessage, RegisterClassW, SetForegroundWindow, TrackPopupMenu, TranslateMessage,
    HICON, ICONINFO, MF_CHECKED, MF_SEPARATOR, MF_STRING, MF_UNCHECKED, MSG, TPM_BOTTOMALIGN,
    TPM_LEFTALIGN, WM_APP, WM_COMMAND, WM_DESTROY, WM_LBUTTONDBLCLK, WM_RBUTTONUP, WNDCLASSW,
};

#[link(name = "kernel32")]
extern "system" {
    fn CreateMutexW(lpMutexAttributes: *const std::ffi::c_void, bInitialOwner: i32, lpName: *const u16) -> HANDLE;
}

const CREATE_NO_WINDOW: u32 = 0x08000000;
const WM_TRAYICON: u32 = WM_APP + 1;
const ID_LISTEN_NOW: usize = 1001;
const ID_TOGGLE_MODE: usize = 1002;
const ID_OPEN_HA: usize = 1003;
const ID_UNLOAD_GPU: usize = 1004;
const ID_OPEN_LOG: usize = 1005;
const ID_EXIT: usize = 1006;

struct SharedState {
    status: Mutex<String>,
    mic_name: Mutex<String>,
    last_backend: Mutex<String>,
    stop: AtomicBool,
    manual_trigger: AtomicBool,
    ai_mode_local: AtomicBool,
    base_dir: PathBuf,
    ha_url: String,
    local_llm: Arc<LocalLlmManager>,
    hwnd: Mutex<usize>,
}

fn log_line(base: &Path, msg: &str) {
    let line = format!("[{}] {}\n", HaClient::now_ist_string(), msg);
    println!("{}", line.trim_end());
    let log_path = base.join("atlas.log");
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&log_path) {
        let _ = f.write_all(line.as_bytes());
    }
}

fn load_env(path: &Path) -> HashMap<String, String> {
    let mut map = HashMap::new();
    if let Ok(txt) = std::fs::read_to_string(path) {
        for line in txt.lines() {
            let t = line.trim();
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

fn run_goodnight(pc_goodnight_url: &str, ssh_alias: &str, base: &Path) {
    let mut deck_ok = false;
    if !pc_goodnight_url.is_empty() {
        let url = format!("{}?cmd=goodnight", pc_goodnight_url);
        if let Ok(r) = ureq::post(&url).timeout(Duration::from_secs(2)).send_bytes(&[]) {
            if r.status() < 300 {
                deck_ok = true;
            }
        }
    }
    if !deck_ok {
        let _ = Command::new("shutdown.exe")
            .args(["/s", "/t", "10", "/c", "Atlas Good Night: Shutting down PC in 10 seconds."])
            .creation_flags(CREATE_NO_WINDOW)
            .spawn();
    }
    if !ssh_alias.is_empty() {
        let _ = Command::new("ssh")
            .args(["-o", "BatchMode=yes", "-o", "ConnectTimeout=4", ssh_alias, "sudo", "systemctl", "poweroff"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .spawn();
    }
    log_line(base, "Good Night triggered (10s PC timer + HP server poweroff).");
}

fn set_tray_tip(hwnd: HWND, state: &SharedState) {
    let st = state.status.lock().unwrap().clone();
    let mode = if state.ai_mode_local.load(Ordering::Relaxed) { "Local RTX" } else { "Fast Cloud" };
    let tip = format!("Atlas ({} | {})", st, mode);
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
    std::thread::spawn(move || {
        let addr = format!("127.0.0.1:{}", port);
        if let Ok(listener) = TcpListener::bind(&addr) {
            for stream in listener.incoming().flatten() {
                let mut s = stream;
                let mut buf = [0u8; 512];
                let _ = s.read(&mut buf);
                let body = serde_json::json!({
                    "online": true,
                    "assistant": "Atlas",
                    "engine": "rust-vosk",
                    "host": "Gourav-PC",
                    "state": *shared.status.lock().unwrap(),
                    "llm_warm": shared.local_llm.is_running(),
                    "mode": if shared.ai_mode_local.load(Ordering::Relaxed) { "local_gpu" } else { "fast_cloud" },
                    "last_backend": *shared.last_backend.lock().unwrap(),
                    "mic": *shared.mic_name.lock().unwrap(),
                })
                .to_string();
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

fn voice_worker(shared: Arc<SharedState>, env: HashMap<String, String>) {
    let base = &shared.base_dir;
    let vosk_model_dir = base.join("models\\vosk-model-small-en-in-0.4");
    let piper_exe = base.join("piper\\piper\\piper.exe").to_string_lossy().to_string();
    let ryan_onnx = base.join("models\\piper-ryan\\en_US-ryan-medium.onnx").to_string_lossy().to_string();

    let mut spotter = match VoskWakeSpotter::new(base, &vosk_model_dir) {
        Ok(s) => s,
        Err(e) => {
            log_line(base, &format!("FATAL Vosk init failed: {}", e));
            return;
        }
    };

    let ha_url = env.get("HA_URL").cloned().unwrap_or_else(|| "http://192.168.1.50:8123".into());
    let ha_token = env.get("HA_TOKEN").cloned().unwrap_or_default();
    let groq_key = env.get("GROQ_API_KEY").cloned().unwrap_or_default();
    let pc_goodnight = env.get("PC_GOODNIGHT_URL").cloned().unwrap_or_else(|| "http://127.0.0.1:9876".into());
    let ssh_alias = env.get("SSH_SERVER_ALIAS").cloned().unwrap_or_else(|| "server".into());

    let init_mode = if env.get("LLM_MODE").map(|s| s == "local_only" || s == "local_gpu").unwrap_or(false) {
        shared.ai_mode_local.store(true, Ordering::Relaxed);
        AiMode::LocalGpu
    } else {
        AiMode::FastCloud
    };

    let mut brain = AtlasBrain::new(
        groq_key.clone(),
        HaClient::new(ha_url, ha_token),
        shared.local_llm.clone(),
        init_mode,
    );

    let wake_chime = build_chime_samples(587.33, 880.00);
    let done_chime = build_chime_samples(659.25, 440.00);
    let mut agc = SoftMicAgc::new();

    let update_status = |st: &str| {
        *shared.status.lock().unwrap() = st.to_string();
        let h = *shared.hwnd.lock().unwrap();
        if h != 0 {
            set_tray_tip(h as HWND, &shared);
        }
    };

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
        log_line(base, &format!("Atlas listening on WASAPI [{}] via Vosk en-in", mic.device_name));
        update_status("listening");

        let mut last_idle_check = Instant::now();
        while !shared.stop.load(Ordering::Relaxed) {
            if last_idle_check.elapsed() >= Duration::from_secs(5) {
                last_idle_check = Instant::now();
                if shared.local_llm.maybe_unload_if_idle() {
                    log_line(base, "Unloaded idle local RTX GPU model (0 MB VRAM).");
                }
            }

            let mut wake_label: Option<String> = None;
            if shared.manual_trigger.swap(false, Ordering::SeqCst) {
                wake_label = Some("PushToTalk".into());
            } else {
                match mic.rx.recv_timeout(Duration::from_millis(250)) {
                    Ok(mut chunk) => {
                        let (_raw_rms, boosted) = agc.process_for_kws(&mut chunk);
                        if let Some(hit) = spotter.process_f32_chunk(&boosted) {
                            wake_label = Some(hit);
                        }
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }

            if let Some(hit) = wake_label {
                log_line(base, &format!("Wake detected ({}, baseline_rms={:.5})!", hit, agc.baseline_raw_rms));
                update_status("listening command");

                // Play unmistakable wake chime over WASAPI default speaker and brief-drain chime echo
                if let Err(e) = play_f32_wasapi(&wake_chime, 44100) {
                    log_line(base, &format!("Wake chime playback error: {}", e));
                }
                drain_mic(&mic.rx, Duration::from_millis(100));

                if let Some(samples) = record_command_raw(&mic.rx, &mut agc) {
                    if let Err(e) = play_f32_wasapi(&done_chime, 44100) {
                        log_line(base, &format!("Done chime playback error: {}", e));
                    }
                    update_status("thinking");
                    let t0 = Instant::now();
                    let wav = floats_to_wav16k(&samples);
                    match groq_stt(&groq_key, &wav) {
                        Ok(text) => {
                            let stt_dt = t0.elapsed().as_secs_f32();
                            log_line(base, &format!("User ({:.2}s STT): {}", stt_dt, text));
                            if text.len() > 1 {
                                brain.mode = if shared.ai_mode_local.load(Ordering::Relaxed) {
                                    AiMode::LocalGpu
                                } else {
                                    AiMode::FastCloud
                                };
                                let t1 = Instant::now();
                                match brain.ask(&text) {
                                    Ok(reply) => {
                                        let llm_dt = t1.elapsed().as_secs_f32();
                                        *shared.last_backend.lock().unwrap() = brain.last_backend.clone();
                                        log_line(base, &format!("Atlas ({}, {:.2}s): {}", brain.last_backend, llm_dt, reply));
                                        update_status("speaking");
                                        if let Err(e) = speak_piper_ryan(&piper_exe, &ryan_onnx, &reply) {
                                            log_line(base, &format!("TTS error: {}", e));
                                        }
                                        drain_mic(&mic.rx, Duration::from_millis(250));
                                        if brain.pending_goodnight {
                                            brain.pending_goodnight = false;
                                            run_goodnight(&pc_goodnight, &ssh_alias, base);
                                        }
                                    }
                                    Err(e) => {
                                        log_line(base, &format!("AI error: {}", e));
                                        let _ = speak_piper_ryan(&piper_exe, &ryan_onnx, "Sorry, I could not process that right now.");
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            log_line(base, &format!("STT error: {}", e));
                            let _ = speak_piper_ryan(&piper_exe, &ryan_onnx, "I could not reach transcription right now.");
                        }
                    }
                } else {
                    log_line(base, "No command speech detected after wake.");
                }

                spotter.reset();
                update_status("listening");
            }
        }
    }
}

fn create_atlas_tray_icon() -> HICON {
    unsafe {
        let hdc_screen = windows_sys::Win32::Graphics::Gdi::GetDC(0 as HWND);
        let hdc_mem = CreateCompatibleDC(hdc_screen);
        let hbm_color = CreateCompatibleBitmap(hdc_screen, 32, 32);
        let hbm_mask = CreateBitmap(32, 32, 1, 1, std::ptr::null());
        let old = SelectObject(hdc_mem, hbm_color);

        let bg_brush = CreateBrushIndirect(&LOGBRUSH { lbStyle: 0, lbColor: 0x002A170F, lbHatch: 0 });
        let rc = windows_sys::Win32::Foundation::RECT { left: 0, top: 0, right: 32, bottom: 32 };
        FillRect(hdc_mem, &rc, bg_brush);
        DeleteObject(bg_brush);

        let ring_pen = CreatePen(PS_SOLID as i32, 3, 0x00F8BD38);
        let core_brush = CreateBrushIndirect(&LOGBRUSH { lbStyle: 0, lbColor: 0x00F8BD38, lbHatch: 0 });
        let p_old = SelectObject(hdc_mem, ring_pen);
        let b_old = SelectObject(hdc_mem, core_brush);
        Ellipse(hdc_mem, 4, 4, 28, 28);
        SelectObject(hdc_mem, p_old);
        SelectObject(hdc_mem, b_old);
        DeleteObject(ring_pen);
        DeleteObject(core_brush);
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

unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match msg {
        WM_TRAYICON => {
            let ev = lparam as u32;
            if ev == WM_LBUTTONDBLCLK {
                if let Some(st) = GLOBAL_STATE.get() {
                    st.manual_trigger.store(true, Ordering::SeqCst);
                }
            } else if ev == WM_RBUTTONUP {
                let hmenu = CreatePopupMenu();
                let is_local = GLOBAL_STATE.get().map(|s| s.ai_mode_local.load(Ordering::Relaxed)).unwrap_or(false);
                AppendMenuW(hmenu, MF_STRING, ID_LISTEN_NOW, to_wide("Listen Now (Atlas)").as_ptr());
                AppendMenuW(
                    hmenu,
                    MF_STRING | if is_local { MF_CHECKED } else { MF_UNCHECKED },
                    ID_TOGGLE_MODE,
                    to_wide("Use Local RTX 3070 AI").as_ptr(),
                );
                AppendMenuW(hmenu, MF_STRING, ID_UNLOAD_GPU, to_wide("Unload GPU Model Now").as_ptr());
                AppendMenuW(hmenu, MF_SEPARATOR, 0, std::ptr::null());
                AppendMenuW(hmenu, MF_STRING, ID_OPEN_HA, to_wide("Open Home Assistant").as_ptr());
                AppendMenuW(hmenu, MF_STRING, ID_OPEN_LOG, to_wide("View Atlas Log").as_ptr());
                AppendMenuW(hmenu, MF_SEPARATOR, 0, std::ptr::null());
                AppendMenuW(hmenu, MF_STRING, ID_EXIT, to_wide("Exit Atlas").as_ptr());

                let mut pt: POINT = std::mem::zeroed();
                GetCursorPos(&mut pt);
                SetForegroundWindow(hwnd);
                TrackPopupMenu(hmenu, TPM_LEFTALIGN | TPM_BOTTOMALIGN, pt.x, pt.y, 0, hwnd, std::ptr::null());
                DestroyMenu(hmenu);
            }
            0
        }
        WM_COMMAND => {
            let id = wparam & 0xFFFF;
            if let Some(st) = GLOBAL_STATE.get() {
                match id {
                    ID_LISTEN_NOW => st.manual_trigger.store(true, Ordering::SeqCst),
                    ID_TOGGLE_MODE => {
                        let prev = st.ai_mode_local.load(Ordering::Relaxed);
                        st.ai_mode_local.store(!prev, Ordering::Relaxed);
                        if prev {
                            st.local_llm.unload_now();
                        }
                        set_tray_tip(hwnd, st);
                    }
                    ID_UNLOAD_GPU => st.local_llm.unload_now(),
                    ID_OPEN_HA => {
                        let _ = Command::new("cmd").args(["/c", "start", "", &st.ha_url]).creation_flags(CREATE_NO_WINDOW).spawn();
                    }
                    ID_OPEN_LOG => {
                        let logp = st.base_dir.join("atlas.log").to_string_lossy().to_string();
                        let _ = Command::new("notepad.exe").arg(logp).spawn();
                    }
                    ID_EXIT => {
                        st.stop.store(true, Ordering::SeqCst);
                        st.local_llm.unload_now();
                        DestroyWindow(hwnd);
                    }
                    _ => {}
                }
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
    let mutex_name = to_wide("Local\\Atlas_Voice_Assistant_Single");
    let _mutex = unsafe { CreateMutexW(std::ptr::null(), 1, mutex_name.as_ptr()) };
    if unsafe { GetLastError() } == 183 {
        return;
    }

    let base_dir = resolve_base_dir();
    let env = load_env(&base_dir.join(".env"));
    let ha_url = env.get("HA_URL").cloned().unwrap_or_else(|| "http://192.168.1.50:8123".into());
    let local_port: u16 = env.get("LOCAL_LLM_PORT").and_then(|s| s.parse().ok()).unwrap_or(11435);
    let http_port: u16 = env.get("ATLAS_HTTP_PORT").and_then(|s| s.parse().ok()).unwrap_or(9877);

    let local_llm = Arc::new(LocalLlmManager::new(
        base_dir.join("llama\\llama-server.exe").to_string_lossy().to_string(),
        base_dir.join("models\\Qwen3-4B-Instruct-2507-Q4_K_M.gguf").to_string_lossy().to_string(),
        local_port,
        30,
    ));

    let shared = Arc::new(SharedState {
        status: Mutex::new("starting".into()),
        mic_name: Mutex::new("detecting...".into()),
        last_backend: Mutex::new("none".into()),
        stop: AtomicBool::new(false),
        manual_trigger: AtomicBool::new(false),
        ai_mode_local: AtomicBool::new(false),
        base_dir: base_dir.clone(),
        ha_url,
        local_llm,
        hwnd: Mutex::new(0),
    });

    let _ = GLOBAL_STATE.set(shared.clone());
    start_health_http(http_port, shared.clone());

    let shared_worker = shared.clone();
    std::thread::spawn(move || voice_worker(shared_worker, env));

    unsafe {
        let hinst = GetModuleHandleW(std::ptr::null());
        let cls = to_wide("AtlasNativeTrayWnd");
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
            0, cls.as_ptr(), to_wide("Atlas").as_ptr(),
            0, 0, 0, 0, 0, std::ptr::null_mut(), std::ptr::null_mut(), hinst, std::ptr::null(),
        );
        *shared.hwnd.lock().unwrap() = hwnd as usize;

        let icon = create_atlas_tray_icon();
        let mut nid: NOTIFYICONDATAW = std::mem::zeroed();
        nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
        nid.hWnd = hwnd;
        nid.uID = 1;
        nid.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP;
        nid.uCallbackMessage = WM_TRAYICON;
        nid.hIcon = icon;
        let tip = "Atlas (starting)";
        for (dst, src) in nid.szTip.iter_mut().zip(tip.encode_utf16().take(127)) {
            *dst = src;
        }
        Shell_NotifyIconW(NIM_ADD, &nid);

        let mut msg: MSG = std::mem::zeroed();
        while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }

        nid.uFlags = 0;
        Shell_NotifyIconW(NIM_DELETE, &nid);
        DestroyIcon(icon);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        child.stdin.take().unwrap().write_all(text.as_bytes()).unwrap();
        let out = child.wait_with_output().expect("wait piper");
        assert!(out.status.success());
        assert!(out.stdout.len() > 10000);

        let src: Vec<f32> = out.stdout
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
    fn test_vosk_agc_and_raw_capture_pipeline() {
        let base = PathBuf::from(r"C:\Users\Gourav\Documents\GitHub\Atlas");
        let vosk_dir = base.join("models\\vosk-model-small-en-in-0.4");
        let mut spotter = VoskWakeSpotter::new(&base, &vosk_dir).expect("vosk init");

        for (phrase, expect) in [
            ("Atlas", true),
            ("Hey Atlas", true),
            ("Atlas, how is the weather today?", true),
            ("Atlanta is a big city", false),
            ("At last we are done", false),
            ("Alice went home", false),
        ] {
            spotter.reset();
            let speech = piper_synth_16k_test(&base, phrase);
            // Attenuate to 0.008x (~0.006 peak, matching Gourav's quiet USB PnP mic) after brief ambient warmup
            let mut sig = vec![0.0f32; 16000];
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
            let mut hits = Vec::new();
            for ch in sig.chunks(1280) {
                let mut buf = ch.to_vec();
                let (_raw_rms, boosted) = agc.process_for_kws(&mut buf);
                if let Some(hit) = spotter.process_f32_chunk(&boosted) {
                    hits.push(hit);
                }
            }
            println!("0.008x Vosk AGC | {:34} | expect={} | hits={:?}", phrase, expect, hits);
            assert_eq!(!hits.is_empty(), expect, "Failed Vosk KWS for '{}'", phrase);
        }

        // Also test record_command_raw at 0.005x ultra-soft mic speech!
        let (tx, rx) = std::sync::mpsc::sync_channel(64);
        let cmd_speech = piper_synth_16k_test(&base, "How is the weather today?");
        let mut agc = SoftMicAgc::new();
        agc.baseline_raw_rms = 0.00055;
        let _ = tx.send(vec![0.0004f32; 1280]);
        for ch in cmd_speech.chunks(1280) {
            let scaled: Vec<f32> = ch.iter().map(|&s| s * 0.005).collect();
            let _ = tx.send(scaled);
        }
        for _ in 0..11 {
            let _ = tx.send(vec![0.0004f32; 1280]);
        }
        let rec = record_command_raw(&rx, &mut agc).expect("record_command_raw should capture soft speech!");
        let peak = rec.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        println!("0.005x record_command_raw len={} normalized_peak={:.3}", rec.len(), peak);
        assert!(peak > 0.35, "Expected peak normalization > 0.35, got {}", peak);

        // Verify Groq Whisper transcribes that normalized 0.005x capture accurately + WASAPI output opens
        let env = load_env(&base.join(".env"));
        let wav = floats_to_wav16k(&rec);
        let txt = groq_stt(&env["GROQ_API_KEY"], &wav).expect("groq_stt failed");
        println!("0.005x normalized Groq STT -> {:?}", txt);
        assert!(txt.to_ascii_lowercase().contains("weather"), "Expected 'weather', got {:?}", txt);
        play_f32_wasapi(&vec![0.0f32; 480], 48000).expect("WASAPI playback init should succeed");
    }

    #[test]
    fn test_ha_and_fast_groq_brain() {
        let base = PathBuf::from(r"C:\Users\Gourav\Documents\GitHub\Atlas");
        let env = load_env(&base.join(".env"));
        let mut ha = HaClient::new(env["HA_URL"].clone(), env["HA_TOKEN"].clone());
        let summary = ha.get_summary();
        assert!(summary.contains("Next sunrise"), "Missing sunrise");
        assert!(summary.contains("Daily weather forecast"), "Missing forecast");

        let llm = Arc::new(LocalLlmManager::new(
            base.join("llama\\llama-server.exe").to_string_lossy().to_string(),
            base.join("models\\Qwen3-4B-Instruct-2507-Q4_K_M.gguf").to_string_lossy().to_string(),
            11435,
            30,
        ));
        let mut brain = AtlasBrain::new(env["GROQ_API_KEY"].clone(), ha, llm, AiMode::FastCloud);
        let ans = brain.ask("What time is sunrise tomorrow?").expect("ask failed");
        println!("Brain sunrise reply ({}): {}", brain.last_backend, ans);
        assert!(!ans.is_empty());
    }
}

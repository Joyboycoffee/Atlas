//! 100% local, zero-cloud Nectar Link + Windows Notification reader.
//! Data stays strictly on this PC (127.0.0.1 loopback + local read-only SQLite);
//! notification bodies and OTP codes are never sent to Groq or written to logs.

use libloading::Library;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const CREATE_NO_WINDOW: u32 = 0x08000000;
const NECTAR_AGENT_EXE: &str = r"C:\Program Files\Nectarlink\nectarlink-agent.exe";

const SQLITE_OPEN_READONLY: c_int = 1;
const SQLITE_ROW: c_int = 100;

type FnOpenV2 = unsafe extern "C" fn(*const c_char, *mut *mut c_void, c_int, *const c_char) -> c_int;
type FnPrepareV2 = unsafe extern "C" fn(*mut c_void, *const c_char, c_int, *mut *mut c_void, *mut *const c_char) -> c_int;
type FnColCount = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnStep = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnColText = unsafe extern "C" fn(*mut c_void, c_int) -> *const c_char;
type FnFinalize = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnClose = unsafe extern "C" fn(*mut c_void) -> c_int;

struct WinSqlite {
    _lib: Library,
    open_v2: FnOpenV2,
    prepare_v2: FnPrepareV2,
    col_count: FnColCount,
    step: FnStep,
    col_text: FnColText,
    finalize: FnFinalize,
    close: FnClose,
}

unsafe impl Send for WinSqlite {}
unsafe impl Sync for WinSqlite {}

static WINSQLITE: OnceLock<Result<WinSqlite, String>> = OnceLock::new();

fn winsqlite() -> Result<&'static WinSqlite, String> {
    let res = WINSQLITE.get_or_init(|| unsafe {
        let lib = Library::new(r"C:\Windows\System32\winsqlite3.dll")
            .map_err(|e| format!("Failed loading winsqlite3.dll: {}", e))?;
        let open_v2 = *lib.get::<FnOpenV2>(b"sqlite3_open_v2\0").map_err(|e| e.to_string())?;
        let prepare_v2 = *lib.get::<FnPrepareV2>(b"sqlite3_prepare_v2\0").map_err(|e| e.to_string())?;
        let col_count = *lib.get::<FnColCount>(b"sqlite3_column_count\0").map_err(|e| e.to_string())?;
        let step = *lib.get::<FnStep>(b"sqlite3_step\0").map_err(|e| e.to_string())?;
        let col_text = *lib.get::<FnColText>(b"sqlite3_column_text\0").map_err(|e| e.to_string())?;
        let finalize = *lib.get::<FnFinalize>(b"sqlite3_finalize\0").map_err(|e| e.to_string())?;
        let close = *lib.get::<FnClose>(b"sqlite3_close\0").map_err(|e| e.to_string())?;
        Ok(WinSqlite {
            _lib: lib,
            open_v2,
            prepare_v2,
            col_count,
            step,
            col_text,
            finalize,
            close,
        })
    });
    res.as_ref().map_err(|e| e.clone())
}

pub fn query_sqlite_readonly(db_path: &Path, sql: &str) -> Result<Vec<Vec<String>>, String> {
    if !db_path.exists() {
        return Err(format!("Database not found: {}", db_path.display()));
    }
    let api = winsqlite()?;
    let path_c = CString::new(db_path.to_string_lossy().as_bytes())
        .map_err(|_| "Invalid DB path".to_string())?;
    let sql_c = CString::new(sql).map_err(|_| "Invalid SQL".to_string())?;

    let mut db: *mut c_void = std::ptr::null_mut();
    let rc = unsafe { (api.open_v2)(path_c.as_ptr(), &mut db, SQLITE_OPEN_READONLY, std::ptr::null()) };
    if rc != 0 || db.is_null() {
        if !db.is_null() {
            unsafe { (api.close)(db) };
        }
        return Err(format!("sqlite3_open_v2 failed ({}) for {}", rc, db_path.display()));
    }

    let mut stmt: *mut c_void = std::ptr::null_mut();
    let prc = unsafe {
        (api.prepare_v2)(
            db,
            sql_c.as_ptr(),
            -1,
            &mut stmt,
            std::ptr::null_mut(),
        )
    };
    if prc != 0 || stmt.is_null() {
        if !stmt.is_null() {
            unsafe { (api.finalize)(stmt) };
        }
        unsafe { (api.close)(db) };
        return Err(format!("sqlite3_prepare_v2 failed ({})", prc));
    }

    let cols = unsafe { (api.col_count)(stmt) }.max(0) as usize;
    let mut rows = Vec::new();
    while unsafe { (api.step)(stmt) } == SQLITE_ROW {
        let mut row = Vec::with_capacity(cols);
        for i in 0..cols {
            let ptr = unsafe { (api.col_text)(stmt, i as c_int) };
            let val = if ptr.is_null() {
                String::new()
            } else {
                unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
            };
            row.push(val);
        }
        rows.push(row);
    }

    unsafe {
        (api.finalize)(stmt);
        (api.close)(db);
    }
    Ok(rows)
}

#[derive(Debug, Clone)]
pub struct NectarApiConfig {
    pub port: u16,
    pub token: String,
    pub base_dir: PathBuf,
}

fn candidate_nectar_dirs() -> Vec<PathBuf> {
    let local_app = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\Users\Gourav\AppData\Local"));
    vec![
        local_app.join("Nectarlink"),
        local_app.join("Nectar Link"),
    ]
}

pub fn load_nectar_config() -> Option<NectarApiConfig> {
    for dir in candidate_nectar_dirs() {
        let tok_file = dir.join("api-token.json");
        if let Ok(raw) = std::fs::read_to_string(&tok_file) {
            if let Ok(v) = serde_json::from_str::<Value>(&raw) {
                let token = v["token"]
                    .as_str()
                    .or_else(|| v["apiToken"].as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let port = v["port"]
                    .as_u64()
                    .and_then(|p| u16::try_from(p).ok())
                    .filter(|&p| p > 0)
                    .unwrap_or(53320);
                if !token.is_empty() {
                    return Some(NectarApiConfig {
                        port,
                        token,
                        base_dir: dir,
                    });
                }
            }
        }
    }
    None
}

fn nectar_get_loopback(cfg: &NectarApiConfig, path: &str) -> Result<Value, String> {
    // Hardcoded 127.0.0.1 loopback: token and response never touch external networks.
    let url = format!("http://127.0.0.1:{}{}", cfg.port, path);
    let resp = ureq::get(&url)
        .set("Authorization", &format!("Bearer {}", cfg.token))
        .timeout(Duration::from_millis(900))
        .call()
        .map_err(|e| format!("Nectar Link HTTP error on {}: {}", path, e))?;
    resp.into_json::<Value>().map_err(|e| e.to_string())
}

#[derive(Debug, Clone)]
pub struct LocalNotification {
    pub is_phone: bool,
    pub app: String,
    pub title: String,
    pub body: String,
    pub unread: bool,
    pub unix_ts: i64,
}

fn decode_xml_entities(s: &str) -> String {
    let mut out = s
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'");
    // Decode common numeric entities like &#10; or &#x2019;
    while let Some(pos) = out.find("&#") {
        let rest = &out[pos + 2..];
        let Some(semi) = rest.find(';') else { break };
        if semi > 8 {
            break;
        }
        let num = &rest[..semi];
        let parsed = if let Some(hex) = num.strip_prefix('x').or_else(|| num.strip_prefix('X')) {
            u32::from_str_radix(hex, 16).ok()
        } else {
            num.parse::<u32>().ok()
        };
        if let Some(ch) = parsed.and_then(char::from_u32) {
            out.replace_range(pos..pos + 2 + semi + 1, &ch.to_string());
        } else {
            break;
        }
    }
    out
}

pub fn extract_toast_texts(xml: &str) -> Vec<String> {
    let mut texts = Vec::new();
    let mut rest = xml;
    while let Some(idx) = rest.find("<text") {
        rest = &rest[idx + 5..];
        let Some(gt) = rest.find('>') else { break };
        // Ignore self-closing <text .../>
        if rest[..gt].trim_end().ends_with('/') {
            rest = &rest[gt + 1..];
            continue;
        }
        rest = &rest[gt + 1..];
        let Some(end) = rest.find("</text>") else { break };
        let inner = decode_xml_entities(rest[..end].trim())
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if !inner.is_empty() {
            texts.push(inner);
        }
        rest = &rest[end + 7..];
    }
    texts
}

fn friendly_handler_app(primary_id: &str) -> String {
    let low = primary_id.to_ascii_lowercase();
    if low.contains("nectarlink") {
        return "Nectar Link".into();
    }
    if low.contains("whatsapp") {
        return "WhatsApp".into();
    }
    if low.contains("discord") {
        return "Discord".into();
    }
    if low.contains("defender") {
        return "Windows Security".into();
    }
    if low.contains("screensketch") {
        return "Snipping Tool".into();
    }
    if low.contains("telegram") {
        return "Telegram".into();
    }
    if low.contains("chrome") {
        return "Chrome".into();
    }
    if low.contains("brave") {
        return "Brave".into();
    }
    if low.contains("edge") || low.contains("msedge") {
        return "Edge".into();
    }
    if low.contains("autoplay") {
        return "AutoPlay".into();
    }
    primary_id
        .split('!')
        .next()
        .unwrap_or(primary_id)
        .split('.')
        .next_back()
        .unwrap_or(primary_id)
        .to_string()
}

fn filetime_to_unix(ft: i64) -> i64 {
    if ft > 116_444_736_000_000_000 {
        (ft / 10_000_000) - 11_644_473_600
    } else {
        0
    }
}

pub fn extract_otp_codes(text: &str) -> Vec<String> {
    let low = text.to_ascii_lowercase();
    let has_otp_cue = [
        "otp",
        "one time",
        "one-time",
        "verification",
        "verify",
        "passcode",
        "security code",
        "login code",
        "auth code",
        "2fa",
        "code is",
        "code:",
        "pin",
    ]
    .iter()
    .any(|k| low.contains(k));
    if !has_otp_cue {
        return Vec::new();
    }

    let mut codes = Vec::new();
    for raw in text.split(|c: char| !c.is_ascii_alphanumeric()) {
        if raw.len() >= 4 && raw.len() <= 8 && raw.chars().all(|c| c.is_ascii_digit()) {
            // Skip obvious calendar years when standalone unless it's the only digit match near "code"
            if raw.len() == 4 && (raw.starts_with("202") || raw.starts_with("199")) && !low.contains("pin") {
                continue;
            }
            if !codes.iter().any(|c| c == raw) {
                codes.push(raw.to_string());
            }
        }
    }
    codes
}

pub fn format_digits_for_speech(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    let mut first = true;
    for tok in text.split_whitespace() {
        if !first {
            out.push(' ');
        }
        first = false;
        let clean = tok.trim_matches(|c: char| !c.is_ascii_alphanumeric());
        if clean.len() >= 4 && clean.len() <= 8 && clean.chars().all(|c| c.is_ascii_digit()) {
            let prefix_len = tok.len() - tok.trim_start_matches(|c: char| !c.is_ascii_alphanumeric()).len();
            let suffix_start = tok.trim_end_matches(|c: char| !c.is_ascii_alphanumeric()).len();
            out.push_str(&tok[..prefix_len]);
            for (i, ch) in clean.chars().enumerate() {
                if i > 0 {
                    out.push(' ');
                }
                out.push(ch);
            }
            if suffix_start < tok.len() {
                out.push_str(&tok[suffix_start..]);
            }
        } else {
            out.push_str(tok);
        }
    }
    out
}

fn collect_local_notifications(cfg: Option<&NectarApiConfig>) -> Vec<LocalNotification> {
    let mut items = Vec::new();
    let mut seen = HashSet::new();

    let db_dir = cfg
        .map(|c| c.base_dir.clone())
        .or_else(|| candidate_nectar_dirs().into_iter().find(|d| d.join("nectarlink.db").exists()));

    if let Some(dir) = db_dir {
        let db = dir.join("nectarlink.db");
        if db.exists() {
            // 1. Mirrored phone chat messages
            if let Ok(rows) = query_sqlite_readonly(
                &db,
                "SELECT IFNULL(ct.app_name,''), IFNULL(ct.title,''), IFNULL(cm.sender,''), cm.text, cm.time_ms, IFNULL(ct.unread,0)
                 FROM chat_messages cm
                 LEFT JOIN chat_threads ct ON ct.peer = cm.peer AND ct.thread_id = cm.thread_id
                 WHERE cm.self_sent = 0
                 ORDER BY cm.time_ms DESC LIMIT 15",
            ) {
                for r in rows {
                    if r.len() < 6 {
                        continue;
                    }
                    let app = if r[0].is_empty() { "Messages".to_string() } else { r[0].clone() };
                    let title = if !r[2].is_empty() { r[2].clone() } else { r[1].clone() };
                    let body = r[3].trim().to_string();
                    if body.is_empty() && title.is_empty() {
                        continue;
                    }
                    let ts = r[4].parse::<i64>().unwrap_or(0) / 1000;
                    let key = format!("msg|{}|{}|{}", app.to_ascii_lowercase(), title.to_ascii_lowercase(), body.to_ascii_lowercase());
                    if seen.insert(key) {
                        items.push(LocalNotification {
                            is_phone: true,
                            app,
                            title,
                            body,
                            unread: r[5].parse::<i64>().unwrap_or(0) > 0,
                            unix_ts: ts,
                        });
                    }
                }
            }

            // 2. Active chat threads with snippets (in case chat_messages hasn't synced full body)
            if let Ok(rows) = query_sqlite_readonly(
                &db,
                "SELECT IFNULL(app_name,''), title, IFNULL(last_sender,''), snippet, updated_ms, unread
                 FROM chat_threads
                 WHERE active = 1 AND (unread > 0 OR length(snippet) > 0)
                 ORDER BY updated_ms DESC LIMIT 15",
            ) {
                for r in rows {
                    if r.len() < 6 {
                        continue;
                    }
                    let app = if r[0].is_empty() { "Phone".to_string() } else { r[0].clone() };
                    let title = if !r[1].is_empty() { r[1].clone() } else { r[2].clone() };
                    let body = r[3].trim().to_string();
                    let ts = r[4].parse::<i64>().unwrap_or(0) / 1000;
                    let key = format!("msg|{}|{}|{}", app.to_ascii_lowercase(), title.to_ascii_lowercase(), body.to_ascii_lowercase());
                    if seen.insert(key) {
                        items.push(LocalNotification {
                            is_phone: true,
                            app,
                            title,
                            body,
                            unread: r[5].parse::<i64>().unwrap_or(0) > 0,
                            unix_ts: ts,
                        });
                    }
                }
            }
        }
    }

    // 3. Nectar Link local REST API timeline (non-session notifications/alerts if logged there)
    if let Some(c) = cfg {
        if let Ok(tl) = nectar_get_loopback(c, "/v1/timeline?limit=40") {
            if let Some(arr) = tl["items"].as_array() {
                for it in arr {
                    let kind = it["kind"].as_str().unwrap_or("").to_ascii_lowercase();
                    if kind.is_empty() || kind == "session" || kind == "clip" {
                        continue;
                    }
                    let title = it["title"].as_str().unwrap_or("").trim().to_string();
                    let detail = it["detail"].as_str().unwrap_or("").trim().to_string();
                    let app = if kind.contains("sms") || kind.contains("msg") {
                        "Messages".to_string()
                    } else {
                        "Nectar Link".to_string()
                    };
                    let ts = it["timestamp"].as_i64().unwrap_or(0);
                    let key = format!("tl|{}|{}", title.to_ascii_lowercase(), detail.to_ascii_lowercase());
                    if (!title.is_empty() || !detail.is_empty()) && seen.insert(key) {
                        items.push(LocalNotification {
                            is_phone: true,
                            app,
                            title,
                            body: detail,
                            unread: true,
                            unix_ts: ts,
                        });
                    }
                }
            }
        }
    }

    // 4. Windows Action Center (wpndatabase.db): captures mirrored Nectarlink.Desktop toasts + PC toasts
    if let Some(local_app) = std::env::var_os("LOCALAPPDATA") {
        let wpn = PathBuf::from(local_app)
            .join("Microsoft")
            .join("Windows")
            .join("Notifications")
            .join("wpndatabase.db");
        if wpn.exists() {
            if let Ok(rows) = query_sqlite_readonly(
                &wpn,
                "SELECT nh.PrimaryId, n.ArrivalTime, CAST(n.Payload AS TEXT)
                 FROM Notification n
                 JOIN NotificationHandler nh ON nh.RecordId = n.HandlerId
                 WHERE n.Payload IS NOT NULL
                 ORDER BY n.ArrivalTime DESC LIMIT 25",
            ) {
                for r in rows {
                    if r.len() < 3 {
                        continue;
                    }
                    let pid = &r[0];
                    let is_nectar = pid.to_ascii_lowercase().contains("nectarlink");
                    let ts = filetime_to_unix(r[1].parse::<i64>().unwrap_or(0));
                    let texts = extract_toast_texts(&r[2]);
                    if texts.is_empty() {
                        continue;
                    }
                    let title = texts[0].clone();
                    let body = if texts.len() > 1 { texts[1..].join(" — ") } else { String::new() };
                    let app = friendly_handler_app(pid);
                    let key = format!("wpn|{}|{}|{}", app.to_ascii_lowercase(), title.to_ascii_lowercase(), body.to_ascii_lowercase());
                    if seen.insert(key) {
                        items.push(LocalNotification {
                            is_phone: is_nectar,
                            app,
                            title,
                            body,
                            unread: true,
                            unix_ts: ts,
                        });
                    }
                }
            }
        }
    }

    items.sort_by(|a, b| {
        b.unread
            .cmp(&a.unread)
            .then_with(|| b.unix_ts.cmp(&a.unix_ts))
    });
    items
}

fn nectar_agent_do_with_timeout(action: &str, args: Option<Value>, max_wait: Duration) -> Result<Value, String> {
    if cfg!(test)
        && matches!(
            action,
            "phone.notify" | "link.open" | "mirror.open" | "device.ring" | "app.uninstall"
        )
    {
        return Ok(json!({"ok": true, "simulated_in_test": true}));
    }
    if !Path::new(NECTAR_AGENT_EXE).exists() {
        return Err("NectarLink agent CLI not found.".into());
    }
    let mut cmd = Command::new(NECTAR_AGENT_EXE);
    cmd.args(["do", action, "--agent", "mimir"])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .creation_flags(CREATE_NO_WINDOW);
    if let Some(a) = args {
        cmd.args(["--args", &a.to_string()]);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed launching nectarlink-agent: {}", e))?;

    let start = std::time::Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => {
                let out = child
                    .wait_with_output()
                    .map_err(|e| format!("Failed reading nectarlink output: {}", e))?;
                let raw = String::from_utf8_lossy(&out.stdout).trim().to_string();
                let v: Value = serde_json::from_str(&raw).map_err(|_| {
                    let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
                    if err.is_empty() { raw.clone() } else { err }
                })?;
                if v["ok"].as_bool() == Some(true) {
                    return Ok(v["result"].clone());
                }
                let code = v["error"]["code"].as_str().unwrap_or("ERROR");
                let msg = v["error"]["message"].as_str().unwrap_or("Unknown NectarLink error");
                return Err(format!("{}: {}", code, msg));
            }
            Ok(None) => {
                if start.elapsed() >= max_wait {
                    // Detach waiter draining stdout/stderr so Mimir never freezes while NectarLink awaits UI click
                    std::thread::spawn(move || {
                        let _ = child.wait_with_output();
                    });
                    return Err("CONFIRM_PENDING: Check the NectarLink window to approve.".into());
                }
                std::thread::sleep(Duration::from_millis(80));
            }
            Err(e) => return Err(format!("Failed polling nectarlink-agent: {}", e)),
        }
    }
}

fn nectar_agent_do(action: &str, args: Option<Value>) -> Result<Value, String> {
    nectar_agent_do_with_timeout(action, args, Duration::from_secs(12))
}

fn adb_exe_path() -> Option<PathBuf> {
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        let p = PathBuf::from(local).join(r"Android\Sdk\platform-tools\adb.exe");
        if p.exists() {
            return Some(p);
        }
    }
    Some(PathBuf::from("adb"))
}

/// Rejects local desktop Android emulators (e.g. BlueStacks 127.0.0.1:16448 / SM_S926B) so ADB only targets a real phone.
pub fn is_emulator_adb_line(serial: &str, details: &str) -> bool {
    let s = serial.trim().to_ascii_lowercase();
    let d = details.to_ascii_lowercase();
    s.starts_with("127.0.0.1:")
        || s.starts_with("localhost:")
        || s.starts_with("emulator-")
        || d.contains("sm_s926b")
        || d.contains("bluestacks")
        || d.contains("vbox")
        || d.contains("ldplayer")
        || d.contains("nox")
        || d.contains("memu")
}

/// Passively returns a real physical phone already connected in ADB (USB or NectarLink-managed debugging),
/// never probing mDNS or forcing Wireless Debugging on.
fn adb_first_serial() -> Option<String> {
    static NEG_CACHE: OnceLock<Mutex<Option<Instant>>> = OnceLock::new();
    let neg_lock = NEG_CACHE.get_or_init(|| Mutex::new(None));
    if let Some(until) = *neg_lock.lock().unwrap() {
        if Instant::now() < until {
            return None;
        }
    }

    let adb = adb_exe_path()?;
    if let Ok(out) = Command::new(&adb)
        .args(["devices", "-l"])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
    {
        if out.status.success() {
            let txt = String::from_utf8_lossy(&out.stdout);
            let mut candidates: Vec<(String, String)> = Vec::new();
            for line in txt.lines().skip(1) {
                let mut parts = line.split_whitespace();
                let Some(serial) = parts.next() else { continue };
                let Some(state) = parts.next() else { continue };
                if state != "device" {
                    continue;
                }
                let details: String = parts.collect::<Vec<_>>().join(" ");
                if is_emulator_adb_line(serial, &details) {
                    continue;
                }
                candidates.push((serial.to_string(), details));
            }
            if let Some((serial, _)) = candidates
                .iter()
                .find(|(_, d)| d.to_ascii_lowercase().contains("m2010j19si") || d.to_ascii_lowercase().contains("xiaomi") || d.to_ascii_lowercase().contains("redmi"))
                .or_else(|| candidates.first())
            {
                *neg_lock.lock().unwrap() = None;
                return Some(serial.clone());
            }
        }
    }
    *neg_lock.lock().unwrap() = Some(Instant::now() + Duration::from_secs(10));
    None
}

fn adb_battery_reading() -> Option<(i64, String, String)> {
    let adb = adb_exe_path()?;
    let serial = adb_first_serial()?;
    let bo = Command::new(&adb)
        .args(["-s", &serial, "shell", "dumpsys", "battery"])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .ok()?;
    let s = String::from_utf8_lossy(&bo.stdout);
    let mut level = None;
    let mut ac = false;
    let mut usb = false;
    let mut wireless = false;
    let mut status = 0i64;
    for line in s.lines() {
        let t = line.trim();
        if let Some(v) = t.strip_prefix("level:") {
            level = v.trim().parse::<i64>().ok();
        } else if let Some(v) = t.strip_prefix("AC powered:") {
            ac = v.trim().eq_ignore_ascii_case("true");
        } else if let Some(v) = t.strip_prefix("USB powered:") {
            usb = v.trim().eq_ignore_ascii_case("true");
        } else if let Some(v) = t.strip_prefix("Wireless powered:") {
            wireless = v.trim().eq_ignore_ascii_case("true");
        } else if let Some(v) = t.strip_prefix("status:") {
            status = v.trim().parse::<i64>().unwrap_or(0);
        }
    }
    let pct = level?;
    let charger = if ac {
        "ac".to_string()
    } else if usb {
        "usb".to_string()
    } else if wireless {
        "wireless".to_string()
    } else {
        String::new()
    };
    let state = if status == 5 {
        "full".to_string()
    } else if ac || usb || wireless || status == 2 {
        "charging".to_string()
    } else {
        "not_charging".to_string()
    };
    Some((pct, state, charger))
}

/// Live phone battery priority: Wireless/USB ADB (instant mV/% when attached) -> NectarLink battery field (if present) -> Home Assistant Companion sensors over LAN.
pub fn live_phone_battery() -> Option<(i64, String, String)> {
    if let Some(b) = adb_battery_reading() {
        return Some(b);
    }
    if let Some(cfg) = load_nectar_config() {
        if let Ok(v) = nectar_get_loopback(&cfg, "/v1/devices") {
            if let Some(d) = v["devices"].as_array().and_then(|a| a.first()) {
                let pct = d["battery"].as_i64()
                    .or_else(|| d["battery_percent"].as_i64())
                    .or_else(|| d["battery_level"].as_i64());
                if let Some(p) = pct {
                    let chg = d["charging"].as_bool().unwrap_or(false);
                    let st = if chg { "charging" } else { "not_charging" };
                    return Some((p, st.to_string(), String::new()));
                }
            }
        }
    }
    crate::ha::fetch_phone_battery_from_env()
}

fn adb_phone_stats() -> Option<String> {
    let adb = adb_exe_path()?;
    let serial = adb_first_serial()?;
    let bat_out = Command::new(&adb)
        .args(["-s", &serial, "shell", "dumpsys", "battery"])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .ok();
    let mem_out = Command::new(&adb)
        .args(["-s", &serial, "shell", "cat", "/proc/meminfo"])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .ok();
    let mut notes = Vec::new();
    if let Some(bo) = bat_out {
        let s = String::from_utf8_lossy(&bo.stdout);
        let mut level = None;
        let mut temp_c = None;
        for line in s.lines() {
            let t = line.trim();
            if let Some(val) = t.strip_prefix("level:") {
                level = val.trim().parse::<i64>().ok();
            } else if let Some(val) = t.strip_prefix("temperature:") {
                temp_c = val.trim().parse::<f64>().ok().map(|v| v / 10.0);
            }
        }
        if let Some(lv) = level {
            if let Some(tc) = temp_c {
                notes.push(format!("ADB battery {} percent at {:.1} degrees Celsius", lv, tc));
            } else {
                notes.push(format!("ADB battery {} percent", lv));
            }
        }
    }
    if let Some(mo) = mem_out {
        let s = String::from_utf8_lossy(&mo.stdout);
        let mut total_kb = 0f64;
        let mut avail_kb = 0f64;
        for line in s.lines() {
            if line.starts_with("MemTotal:") {
                total_kb = line.split_whitespace().nth(1).and_then(|x| x.parse().ok()).unwrap_or(0.0);
            } else if line.starts_with("MemAvailable:") {
                avail_kb = line.split_whitespace().nth(1).and_then(|x| x.parse().ok()).unwrap_or(0.0);
            }
        }
        if total_kb > 0.0 {
            let used_gb = (total_kb - avail_kb) / 1048576.0;
            let total_gb = total_kb / 1048576.0;
            notes.push(format!("phone RAM {:.1} of {:.1} gigabytes used", used_gb, total_gb));
        }
    }
    if notes.is_empty() { None } else { Some(notes.join(", ")) }
}

fn known_android_package(app_low: &str) -> Option<&'static str> {
    match app_low {
        "youtube" | "yt" => Some("com.google.android.youtube"),
        "youtube music" | "yt music" => Some("com.google.android.apps.youtube.music"),
        "spotify" => Some("com.spotify.music"),
        "whatsapp" => Some("com.whatsapp"),
        "instagram" | "insta" => Some("com.instagram.android"),
        "maps" | "google maps" => Some("com.google.android.apps.maps"),
        "gmail" => Some("com.google.android.gm"),
        "telegram" => Some("org.telegram.messenger"),
        "discord" => Some("com.discord"),
        "chrome" | "browser" => Some("com.android.chrome"),
        "settings" => Some("com.android.settings"),
        "camera" => Some("com.android.camera"),
        "clock" => Some("com.android.deskclock"),
        "calculator" | "calc" => Some("com.miui.calculator"),
        "phone" | "dialer" => Some("com.google.android.dialer"),
        "messages" | "sms" => Some("com.google.android.apps.messaging"),
        "netflix" => Some("com.netflix.mediaclient"),
        "reddit" => Some("com.reddit.frontpage"),
        "twitter" | "x" => Some("com.twitter.android"),
        "amazon" => Some("in.amazon.mShop.android.shopping"),
        "ampere" => Some("com.gombosdev.ampere"),
        "gpay" | "google pay" => Some("com.google.android.apps.nbu.paisa.user"),
        "phonepe" => Some("com.phonepe.app"),
        "home assistant" => Some("io.homeassistant.companion.android"),
        "gallery" => Some("com.miui.gallery"),
        "notes" => Some("com.miui.notes"),
        "snapchat" => Some("com.snapchat.android"),
        "play store" => Some("com.android.vending"),
        "gemini" => Some("com.google.android.apps.bard"),
        "vlc" => Some("org.videolan.vlc"),
        "steam" => Some("com.valvesoftware.android.steam.community"),
        _ => None,
    }
}

fn is_explicit_web_url(target_low: &str) -> Option<String> {
    let t = target_low.trim();
    if t.starts_with("http://") || t.starts_with("https://") {
        return Some(t.to_string());
    }
    if t.contains('.') && !t.contains(' ') {
        return Some(format!("https://{}", t));
    }
    None
}

fn adb_open_app(target: &str) -> Result<String, String> {
    let adb = adb_exe_path().ok_or_else(|| "adb not found".to_string())?;
    let serial = adb_first_serial().ok_or_else(|| "no adb device".to_string())?;
    let low = target.trim().to_ascii_lowercase();
    let mut pkg = known_android_package(&low).map(|s| s.to_string());
    if pkg.is_none() {
        if let Ok(out) = Command::new(&adb)
            .args(["-s", &serial, "shell", "pm", "list", "packages"])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
        {
            let needle = low.replace(' ', "");
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                if let Some(p) = line.trim().strip_prefix("package:") {
                    if p.to_ascii_lowercase().contains(&needle) {
                        pkg = Some(p.to_string());
                        break;
                    }
                }
            }
        }
    }
    let package = pkg.ok_or_else(|| format!("Package for '{}' not found on phone via ADB", target))?;
    if let Ok(res) = Command::new(&adb)
        .args([
            "-s",
            &serial,
            "shell",
            "cmd",
            "package",
            "resolve-activity",
            "--brief",
            "-c",
            "android.intent.category.LAUNCHER",
            &package,
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
    {
        if let Some(comp) = String::from_utf8_lossy(&res.stdout)
            .lines()
            .rev()
            .find(|l| l.contains('/'))
            .map(|l| l.trim().to_string())
        {
            if let Ok(launch) = Command::new(&adb)
                .args(["-s", &serial, "shell", "am", "start", "-n", &comp])
                .creation_flags(CREATE_NO_WINDOW)
                .output()
            {
                if launch.status.success() {
                    return Ok(format!("Opening {} on your phone via Wireless ADB.", target));
                }
            }
        }
    }
    let out = Command::new(&adb)
        .args(["-s", &serial, "shell", "monkey", "-p", &package, "-c", "android.intent.category.LAUNCHER", "1"])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| e.to_string())?;
    if out.status.success() {
        Ok(format!("Opening {} on your phone via ADB.", target))
    } else {
        Err(format!("Failed launching {} via ADB", target))
    }
}

fn find_mirror_app<'a>(apps_res: &'a Value, target_low: &str) -> Option<(&'a str, &'a str)> {
    let arr = apps_res["apps"].as_array()?;
    let norm_t = target_low.trim();
    if norm_t.is_empty() {
        return None;
    }
    for app in arr {
        let name = app["name"].as_str().unwrap_or("");
        let pkg = app["package"].as_str().unwrap_or("");
        if name.eq_ignore_ascii_case(norm_t) && !pkg.is_empty() {
            return Some((name, pkg));
        }
    }
    for app in arr {
        let name = app["name"].as_str().unwrap_or("");
        let pkg = app["package"].as_str().unwrap_or("");
        if !pkg.is_empty()
            && (name.to_ascii_lowercase().contains(norm_t)
                || norm_t.contains(&name.to_ascii_lowercase()))
        {
            return Some((name, pkg));
        }
    }
    None
}

fn format_nectar_error_for_user(action_desc: &str, err: &str) -> String {
    if err.starts_with("UNAUTHENTICATED:") {
        format!(
            "Add an AI agent named mimir in NectarLink under Settings > AI agents so I can {}.",
            action_desc
        )
    } else if err.contains("CONFIRM_DENIED") {
        format!("Okay, you declined {} in NectarLink.", action_desc)
    } else if err.contains("CONFIRM") {
        format!("Check the NectarLink window to approve {}.", action_desc)
    } else if err.contains("SCOPE_DENIED") || err.contains("READ_ONLY") || err.contains("AGENT_ACCESS_OFF") {
        format!(
            "NectarLink blocked {} for mimir; only you can change that permission in NectarLink under Settings > AI agents.",
            action_desc
        )
    } else {
        format!("Could not {} via NectarLink: {}", action_desc, err)
    }
}

fn nectar_app_windows_available() -> bool {
    if cfg!(test) {
        return false;
    }
    if let Ok(v) = nectar_agent_do_with_timeout("device.get", None, Duration::from_millis(1000)) {
        return v["features"]["mirroring.app_windows"].as_str() == Some("available");
    }
    false
}

fn open_phone_app_opts(target: &str, mirror_on_pc: bool) -> String {
    let low = target.trim().to_ascii_lowercase();
    if low == "mirror" || low == "phone screen" || low == "screen" || low == "phone" {
        return match nectar_agent_do_with_timeout("mirror.open", None, Duration::from_millis(1800)) {
            Ok(_) => "Opening your phone screen mirror on your PC via Nectar Link.".into(),
            Err(e) => format_nectar_error_for_user("mirror your phone", &e),
        };
    }

    // 1. Unless user explicitly requested a PC NectarLink mirror window, try physical phone ADB launch first.
    if !mirror_on_pc {
        if let Ok(msg) = adb_open_app(target) {
            return msg;
        }
    }

    // 2. NectarLink mirror.open ONLY streams the app inside a PC window (never opens on phone screen).
    if mirror_on_pc && nectar_app_windows_available() {
        if let Ok(v) = nectar_agent_do_with_timeout("mirror.apps", None, Duration::from_millis(3500)) {
            if let Some((app_name, pkg)) = find_mirror_app(&v, &low) {
                return match nectar_agent_do_with_timeout("mirror.open", Some(json!({"app": pkg})), Duration::from_millis(1800)) {
                    Ok(_) => format!("Opening {} in a Nectar Link mirror window on your PC.", app_name),
                    Err(e) => format_nectar_error_for_user(&format!("opening {}", app_name), &e),
                };
            }
        }
        if let Some(pkg) = known_android_package(&low) {
            return match nectar_agent_do_with_timeout("mirror.open", Some(json!({"app": pkg})), Duration::from_millis(1800)) {
                Ok(_) => format!("Opening {} in a Nectar Link mirror window on your PC.", target),
                Err(e) => format_nectar_error_for_user(&format!("opening {}", target), &e),
            };
        }
    }

    // 3. Only send link.open when the user actually asked for an explicit web URL/domain (never map WhatsApp -> wa.me!).
    if !mirror_on_pc {
        if let Some(url) = is_explicit_web_url(&low) {
            return match nectar_agent_do_with_timeout("link.open", Some(json!({"url": url})), Duration::from_millis(1800)) {
                Ok(_) => format!("Sent link {} to open on your phone via Nectar Link.", url),
                Err(e) => format_nectar_error_for_user(&format!("opening {}", url), &e),
            };
        }
        return format!(
            "I can't open {} directly on your phone's screen through Nectar Link alone because Nectar Link only opens apps inside a mirror window on this PC. Plug in USB with debugging to launch it on the phone screen itself, or say mirror {} on PC.",
            target, target
        );
    }

    format!(
        "I couldn't mirror {} on your PC because Nectar Link Elevated app-window mode is currently locked. Unlock Elevated mode in Nectar Link on your phone first.",
        target
    )
}

fn pc_stats_sentence() -> String {
    let st = crate::pc::get_telemetry_snapshot(true, "", "");
    let cpu = st["cpu_usage"].as_i64().unwrap_or(0);
    let ram_pct = st["ram_usage"].as_i64().unwrap_or(0);
    let ram_used = st["ram_used_gb"].as_f64().unwrap_or(0.0);
    let ram_tot = st["ram_total_gb"].as_f64().unwrap_or(0.0);
    let gpu_u = st["gpu_usage"].as_i64().unwrap_or(0);
    let gpu_t = st["gpu_temp_c"].as_f64().unwrap_or(0.0);
    let gpu_w = st["gpu_power_w"].as_f64().unwrap_or(0.0);
    let up = st["uptime"].as_str().unwrap_or("unknown");
    format!(
        "On your PC, CPU is at {} percent, memory is {} percent with {:.1} of {:.1} gigabytes used, GPU is {} percent at {:.0} degrees Celsius and {:.0} watts, uptime is {}.",
        cpu, ram_pct, ram_used, ram_tot, gpu_u, gpu_t, gpu_w, up
    )
}

/// Pushes a notification straight to the user's phone via NectarLink (best-effort, zero cloud).
pub fn notify_phone(title: &str) -> Result<(), String> {
    if cfg!(test) {
        return Ok(());
    }
    let clean: String = title.trim().chars().take(190).collect();
    if clean.is_empty() {
        return Ok(());
    }
    let _ = nectar_agent_do("phone.notify", Some(json!({"title": clean})))?;
    Ok(())
}

fn phone_full_stats_sentence(cfg: Option<&NectarApiConfig>) -> String {
    static SETTINGS_UNSUP_UNTIL: OnceLock<Mutex<Option<Instant>>> = OnceLock::new();
    let mut parts = Vec::new();
    let conn = cfg
        .and_then(|c| {
            nectar_get_loopback(c, "/v1/devices").ok().and_then(|v| {
                v["devices"]
                    .as_array()
                    .and_then(|a| a.first().map(|d| d["online"].as_bool().unwrap_or(false)))
            })
        })
        .or_else(|| {
            nectar_agent_do_with_timeout("devices.list", None, Duration::from_millis(1000))
                .ok()
                .and_then(|v| {
                    v["devices"]
                        .as_array()
                        .and_then(|a| a.first().map(|d| d["online"].as_bool().unwrap_or(false)))
                })
        });

    let ha_bat = live_phone_battery();
    match (conn, ha_bat) {
        (Some(online), Some((pct, state, charger))) => {
            let st_desc = if state.eq_ignore_ascii_case("charging") {
                if charger.is_empty() || charger == "none" {
                    "currently charging".to_string()
                } else {
                    format!("currently charging on {} power", charger)
                }
            } else if state.eq_ignore_ascii_case("full") {
                "fully charged".to_string()
            } else {
                "not charging".to_string()
            };
            parts.push(format!(
                "Your phone is {} and at {} percent battery, {}.",
                if online { "connected" } else { "offline" },
                pct,
                st_desc
            ));
        }
        (None, Some((pct, state, charger))) => {
            let st_desc = if state.eq_ignore_ascii_case("charging") {
                if charger.is_empty() { "charging".into() } else { format!("charging on {} power", charger) }
            } else {
                "not charging".into()
            };
            parts.push(format!("Your phone is at {} percent battery and {}.", pct, st_desc));
        }
        (Some(online), None) => {
            parts.push(format!(
                "Your phone is {}.",
                if online { "connected" } else { "currently offline" }
            ));
        }
        (None, None) => {}
    }

    let settings_skip = SETTINGS_UNSUP_UNTIL
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap()
        .map_or(false, |u| Instant::now() < u);
    if !settings_skip {
        match nectar_agent_do_with_timeout("phone.settings", None, Duration::from_millis(1000)) {
            Ok(settings) => {
                let vol = settings["volume"].as_i64();
                let bri = settings["brightness"].as_i64();
                let ringer = settings["ringer"].as_str().unwrap_or("normal");
                let wifi = settings["wifi"].as_bool().unwrap_or(false);
                let bt = settings["bluetooth"].as_bool().unwrap_or(false);
                let dnd = settings["dnd"].as_bool().unwrap_or(false);
                let mut s_parts = Vec::new();
                if let Some(v) = vol { s_parts.push(format!("volume {} percent", v)); }
                if let Some(b) = bri { s_parts.push(format!("brightness {} percent", b)); }
                s_parts.push(format!("ringer {}", ringer));
                s_parts.push(if wifi { "Wi-Fi on".into() } else { "Wi-Fi off".into() });
                s_parts.push(if bt { "Bluetooth on".into() } else { "Bluetooth off".into() });
                if dnd { s_parts.push("Do Not Disturb on".into()); }
                parts.push(format!("Quick settings: {}.", s_parts.join(", ")));
            }
            Err(e) if e.contains("UNSUPPORTED") => {
                *SETTINGS_UNSUP_UNTIL.get_or_init(|| Mutex::new(None)).lock().unwrap() =
                    Some(Instant::now() + Duration::from_secs(120));
            }
            Err(_) => {}
        }
    }

    if let Some(adb_info) = adb_phone_stats() {
        parts.push(format!("{}.", adb_info));
    }

    if parts.is_empty() {
        "I could not reach your phone stats right now.".into()
    } else {
        parts.join(" ")
    }
}

fn all_device_stats_sentence(cfg: Option<&NectarApiConfig>) -> String {
    format!("{} {}", pc_stats_sentence(), phone_full_stats_sentence(cfg))
}

fn phone_status_sentence(cfg: &NectarApiConfig) -> String {
    let mut online_str = String::new();
    match nectar_get_loopback(cfg, "/v1/devices") {
        Ok(v) => {
            if let Some(arr) = v["devices"].as_array() {
                if arr.is_empty() {
                    return "No phone is paired with your PC right now.".into();
                }
                let online = arr.iter().any(|d| d["online"].as_bool().unwrap_or(false));
                online_str = if online {
                    "Your phone is connected".into()
                } else {
                    "Your phone is currently offline".into()
                };
            }
        }
        Err(e) => return format!("I could not reach your phone right now: {}", e),
    }

    if let Some((pct, state, charger)) = live_phone_battery() {
        let chg = if state.eq_ignore_ascii_case("charging") {
            if charger.is_empty() || charger == "none" {
                " and charging".to_string()
            } else {
                format!(" and charging on {} power", charger)
            }
        } else if state.eq_ignore_ascii_case("full") {
            " and fully charged".to_string()
        } else {
            " and not charging".to_string()
        };
        if online_str.is_empty() {
            format!("Your phone is at {} percent battery{}.", pct, chg)
        } else {
            format!("{}, at {} percent battery{}.", online_str, pct, chg)
        }
    } else if !online_str.is_empty() {
        format!("{}.", online_str)
    } else {
        "Your phone is connected.".into()
    }
}

fn recent_clipboard_otp(cfg: &NectarApiConfig) -> Option<Vec<String>> {
    let cb = nectar_get_loopback(cfg, "/v1/clipboard").ok()?;
    let mut candidates = Vec::new();
    if let Some(txt) = cb["text"].as_str() {
        candidates.push(txt.to_string());
    }
    if let Some(hist) = cb["history"].as_array() {
        for h in hist.iter().take(6) {
            if let Some(s) = h.as_str() {
                candidates.push(s.to_string());
            } else if let Some(s) = h["text"].as_str() {
                candidates.push(s.to_string());
            }
        }
    }
    for c in candidates {
        let codes = extract_otp_codes(&c);
        if !codes.is_empty() {
            return Some(codes);
        }
        let trim = c.trim();
        if trim.len() >= 4 && trim.len() <= 8 && trim.chars().all(|ch| ch.is_ascii_digit()) {
            return Some(vec![trim.to_string()]);
        }
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NectarQuery {
    ReadNotifications {
        app_filter: Option<String>,
        include_pc: bool,
    },
    ReadOtp,
    DeviceStatus,
    PhoneStats,
    AllDeviceStats,
    OpenPhoneApp {
        target: String,
        mirror_on_pc: bool,
    },
    ReadClipboard,
}

fn extract_phone_app_target(norm: &str) -> Option<String> {
    let padded = format!(" {} ", norm);
    let triggers = [
        " on my phone",
        " on the phone",
        " on phone",
        " in a nectar link window",
        " in nectar link window",
        " in nectar link",
        " in nectarlink",
        " on pc",
        " on my pc",
    ];
    let mut trimmed = norm.to_string();
    for tr in triggers {
        if let Some(pos) = trimmed.find(tr) {
            trimmed = trimmed[..pos].trim().to_string();
            break;
        }
    }
    for verb in ["open ", "launch ", "start ", "mirror "] {
        if let Some(pos) = trimmed.find(verb) {
            let rest = trimmed[pos + verb.len()..].trim();
            let clean = rest
                .trim_start_matches("the ")
                .trim_start_matches("my ")
                .trim_end_matches(" mirror")
                .trim_end_matches(" window")
                .trim_end_matches(" app")
                .trim();
            if !clean.is_empty() {
                return Some(clean.to_string());
            }
        }
    }
    if padded.contains(" mirror ") || padded.contains(" phone screen ") {
        return Some("mirror".to_string());
    }
    None
}

/// Detects Nectar Link / phone notification / OTP / device stats / phone app commands deterministically
/// so they run 100% locally without sending notification data or OTPs to Groq cloud.
pub fn detect_nectar_intent(text: &str) -> Option<NectarQuery> {
    let cleaned: String = text
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c.is_whitespace() || c == '.' { c } else { ' ' })
        .collect();
    let norm = cleaned
        .split_whitespace()
        .map(|w| w.trim_matches('.'))
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if norm.is_empty() {
        return None;
    }
    let padded = format!(" {} ", norm);

    if padded.contains(" otp ")
        || padded.contains(" one time password ")
        || padded.contains(" verification code ")
        || padded.contains(" login code ")
        || padded.contains(" auth code ")
        || (padded.contains(" code ") && (padded.contains(" phone ") || padded.contains(" sms ") || padded.contains(" message ") || padded.contains(" nectar ")))
    {
        return Some(NectarQuery::ReadOtp);
    }

    if (padded.contains(" nectar") || padded.contains(" phone ")) && padded.contains(" clipboard ") {
        return Some(NectarQuery::ReadClipboard);
    }

    // Open apps / links on the physical phone vs explicit PC NectarLink mirror window
    let wants_pc_mirror = padded.contains(" mirror ")
        || padded.contains(" phone screen ")
        || padded.contains(" mirror window ")
        || padded.contains(" nectar link window ")
        || padded.contains(" nectarlink window ");
    if (padded.contains(" on my phone ") || padded.contains(" on the phone ") || padded.contains(" on phone ") || wants_pc_mirror || padded.contains(" open phone screen "))
        && (padded.contains(" open ") || padded.contains(" launch ") || padded.contains(" start ") || padded.contains(" mirror "))
    {
        if let Some(target) = extract_phone_app_target(&norm) {
            let is_screen = target == "mirror";
            return Some(NectarQuery::OpenPhoneApp {
                target,
                mirror_on_pc: wants_pc_mirror || is_screen,
            });
        }
    }

    // All device stats (PC + Phone) vs Phone-specific stats
    let asks_stats = padded.contains(" stats ")
        || padded.contains(" status ")
        || padded.contains(" telemetry ")
        || padded.contains(" battery ")
        || padded.contains(" charging ")
        || padded.contains(" charge ")
        || padded.contains(" percentage ")
        || padded.contains(" percent ")
        || padded.contains(" health ");
    if asks_stats && (padded.contains(" all device") || padded.contains(" all the stats ") || padded.contains(" device stats ") || padded.contains(" stats of the device ") || padded.contains(" stats of my device") || padded.contains(" both devices ")) {
        return Some(NectarQuery::AllDeviceStats);
    }
    if asks_stats && (padded.contains(" phone ") || padded.contains(" mobile ")) {
        return Some(NectarQuery::PhoneStats);
    }

    let status_question = asks_stats
        || padded.contains(" connected ")
        || padded.contains(" online ")
        || padded.contains(" offline ")
        || padded.contains(" paired ")
        || padded.contains(" check ")
        || padded.contains(" reachable ")
        || padded.contains(" how is ");
    let mentions_nectar = padded.contains(" nectar link ") || padded.contains(" nectarlink ");
    if ((mentions_nectar && (status_question || norm.split_whitespace().count() <= 4))
        || padded.contains(" phone battery ")
        || padded.contains(" phone connected ")
        || padded.contains(" phone online "))
        && !padded.contains(" notification")
        && !padded.contains(" message")
        && !padded.contains(" sms")
    {
        return Some(NectarQuery::DeviceStatus);
    }

    let wants_notif = padded.contains(" notification")
        || padded.contains(" messages ")
        || padded.contains(" sms ")
        || padded.contains(" texts ");
    let read_cues = [
        "read ", "check ", "any ", "new ", "what ", "show ", "tell ", "latest ", "unread ", "my ", "phone ", "nectar", "windows ", "pc ",
    ];
    if wants_notif && (read_cues.iter().any(|c| padded.contains(c)) || norm.split_whitespace().count() <= 4) {
        let include_pc = padded.contains(" windows ") || padded.contains(" pc ") || padded.contains(" computer ") || padded.contains(" all ");
        let mut app_filter = None;
        for app in ["whatsapp", "telegram", "messages", "sms", "gmail", "discord", "instagram", "sbi", "hdfc", "icici", "bank"] {
            if padded.contains(&format!(" {} ", app)) && app != "messages" {
                app_filter = Some(app.to_string());
                break;
            }
        }
        return Some(NectarQuery::ReadNotifications {
            app_filter,
            include_pc,
        });
    }

    None
}

pub fn handle_nectar_query_local(query: NectarQuery) -> (String, bool) {
    let cfg = load_nectar_config();
    match query {
        NectarQuery::PhoneStats => return (phone_full_stats_sentence(cfg.as_ref()), false),
        NectarQuery::AllDeviceStats => return (all_device_stats_sentence(cfg.as_ref()), false),
        NectarQuery::OpenPhoneApp { target, mirror_on_pc } => return (open_phone_app_opts(&target, mirror_on_pc), false),
        _ => {}
    }
    let Some(ref c) = cfg else {
        let notifs = collect_local_notifications(None);
        if notifs.is_empty() {
            return (
                "I could not find your Nectar Link API token file, and there are no local notifications cached right now.".into(),
                false,
            );
        }
        return format_notifications_reply(&notifs, None, true, None);
    };

    match query {
        NectarQuery::DeviceStatus => (phone_status_sentence(c), false),
        NectarQuery::PhoneStats | NectarQuery::AllDeviceStats | NectarQuery::OpenPhoneApp { .. } => unreachable!(),
        NectarQuery::ReadClipboard => match nectar_get_loopback(c, "/v1/clipboard") {
            Ok(cb) => {
                let txt = cb["text"].as_str().unwrap_or("").trim();
                if txt.is_empty() {
                    ("Your Nectar Link synced clipboard is currently empty.".into(), true)
                } else if txt.len() > 180 {
                    let preview: String = txt.chars().take(120).collect();
                    (
                        format!(
                            "Your Nectar Link clipboard has {} characters. It starts with: {}",
                            txt.len(),
                            format_digits_for_speech(&preview)
                        ),
                        true,
                    )
                } else {
                    (
                        format!("Your Nectar Link clipboard says: {}", format_digits_for_speech(txt)),
                        true,
                    )
                }
            }
            Err(e) => (format!("Could not read Nectar Link clipboard locally: {}", e), false),
        },
        NectarQuery::ReadOtp => {
            let notifs = collect_local_notifications(Some(c));
            let now_unix = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);
            for n in &notifs {
                let combined = format!("{} {}", n.title, n.body);
                let codes = extract_otp_codes(&combined);
                if !codes.is_empty() {
                    let spoken_codes: Vec<String> = codes.iter().map(|cd| format_digits_for_speech(cd)).collect();
                    let age = if n.unix_ts > 0 && now_unix > n.unix_ts {
                        let mins = (now_unix - n.unix_ts) / 60;
                        if mins <= 1 {
                            " from just now".into()
                        } else if mins < 60 {
                            format!(" from {} minutes ago", mins)
                        } else {
                            String::new()
                        }
                    } else {
                        String::new()
                    };
                    return (
                        format!(
                            "Your latest OTP from {} ({}){} is {}.",
                            n.app,
                            if n.title.is_empty() { "notification" } else { &n.title },
                            age,
                            spoken_codes.join(", or ")
                        ),
                        true,
                    );
                }
            }
            if let Some(cb_codes) = recent_clipboard_otp(c) {
                let spoken: Vec<String> = cb_codes.iter().map(|cd| format_digits_for_speech(cd)).collect();
                return (
                    format!("I found a verification code in your Nectar Link clipboard: {}.", spoken.join(", ")),
                    true,
                );
            }
            let dev_online = nectar_get_loopback(c, "/v1/devices")
                .ok()
                .and_then(|v| v["devices"].as_array().map(|a| a.iter().any(|d| d["online"].as_bool().unwrap_or(false))))
                .unwrap_or(false);
            if !dev_online {
                (
                    "I checked locally and found no OTP in your notifications or Nectar Link clipboard. Your phone is currently offline on Nectar Link.".into(),
                    true,
                )
            } else {
                (
                    "I checked locally and did not find any recent OTP in your notifications or Nectar Link clipboard.".into(),
                    true,
                )
            }
        }
        NectarQuery::ReadNotifications { app_filter, include_pc } => {
            let notifs = collect_local_notifications(Some(c));
            format_notifications_reply(&notifs, app_filter.as_deref(), include_pc, Some(c))
        }
    }
}

fn format_notifications_reply(
    all: &[LocalNotification],
    app_filter: Option<&str>,
    include_pc: bool,
    cfg: Option<&NectarApiConfig>,
) -> (String, bool) {
    let mut filtered: Vec<&LocalNotification> = all
        .iter()
        .filter(|n| {
            if let Some(af) = app_filter {
                let f = af.to_ascii_lowercase();
                n.app.to_ascii_lowercase().contains(&f)
                    || n.title.to_ascii_lowercase().contains(&f)
                    || n.body.to_ascii_lowercase().contains(&f)
            } else {
                include_pc || n.is_phone
            }
        })
        .collect();

    if filtered.is_empty() && !include_pc && app_filter.is_none() {
        let dev_note = cfg
            .map(phone_status_sentence)
            .unwrap_or_default();
        let pc_count = all.iter().filter(|n| !n.is_phone).count();
        let pc_hint = if pc_count > 0 {
            format!(" There are {} Windows PC notifications if you want me to read those.", pc_count)
        } else {
            String::new()
        };
        return (
            format!(
                "You have no new phone notifications via Nectar Link right now. {}{}",
                dev_note, pc_hint
            )
            .trim()
            .to_string(),
            true,
        );
    }

    if filtered.is_empty() {
        return ("You have no matching notifications right now.".into(), true);
    }

    let total = filtered.len();
    filtered.truncate(4);
    let mut parts = Vec::new();
    for n in filtered {
        let content = if n.body.is_empty() {
            format_digits_for_speech(&n.title)
        } else if n.title.is_empty() {
            format_digits_for_speech(&n.body)
        } else {
            format!("{}: {}", format_digits_for_speech(&n.title), format_digits_for_speech(&n.body))
        };
        let short: String = content.chars().take(160).collect();
        parts.push(format!("From {}, {}", n.app, short));
    }
    let noun = if total == 1 { "notification" } else { "notifications" };
    (
        format!(
            "You have {} local {}. {}",
            total,
            noun,
            parts.join(". Next, ")
        ),
        true,
    )
}

pub fn handle_nectar_tool(action: &str, app_filter: Option<&str>) -> (String, bool) {
    match action.to_ascii_lowercase().as_str() {
        "read_otp" | "otp" => handle_nectar_query_local(NectarQuery::ReadOtp),
        "device_status" | "status" | "devices" => handle_nectar_query_local(NectarQuery::DeviceStatus),
        "phone_stats" => handle_nectar_query_local(NectarQuery::PhoneStats),
        "all_stats" | "all_device_stats" | "device_stats" => handle_nectar_query_local(NectarQuery::AllDeviceStats),
        "open_phone_app" | "open_app_on_phone" => {
            let tgt = app_filter.unwrap_or("mirror").to_string();
            let mirror = tgt.eq_ignore_ascii_case("mirror");
            handle_nectar_query_local(NectarQuery::OpenPhoneApp {
                target: tgt,
                mirror_on_pc: mirror,
            })
        }
        "read_clipboard" | "clipboard" => handle_nectar_query_local(NectarQuery::ReadClipboard),
        "read_pc_notifications" | "windows_notifications" => handle_nectar_query_local(
            NectarQuery::ReadNotifications {
                app_filter: app_filter.map(|s| s.to_string()),
                include_pc: true,
            },
        ),
        _ => handle_nectar_query_local(NectarQuery::ReadNotifications {
            app_filter: app_filter.map(|s| s.to_string()),
            include_pc: false,
        }),
    }
}

/// Masks accidental spoken OTP/PIN/CVV/password numbers before any text can hit cloud LLMs.
pub fn scrub_sensitive_for_cloud(text: &str) -> String {
    let low = text.to_ascii_lowercase();
    let sensitive_cues = [
        "otp", "one time password", "one-time", "pin", "cvv", "password", "passcode", "verification code", "card number",
    ];
    if !sensitive_cues.iter().any(|k| low.contains(k)) {
        return text.to_string();
    }
    let mut tokens = Vec::new();
    for tok in text.split_whitespace() {
        let digits: String = tok.chars().filter(|c| c.is_ascii_digit()).collect();
        if digits.len() >= 4 {
            tokens.push("[REDACTED_SECRET]".to_string());
        } else {
            tokens.push(tok.to_string());
        }
    }
    tokens.join(" ")
}

pub fn nectar_health_summary() -> Value {
    match load_nectar_config() {
        Some(c) => {
            let dev = nectar_get_loopback(&c, "/v1/devices").ok();
            let online = dev
                .as_ref()
                .and_then(|v| v["devices"].as_array())
                .map(|a| a.iter().any(|d| d["online"].as_bool().unwrap_or(false)))
                .unwrap_or(false);
            json!({
                "configured": true,
                "port": c.port,
                "api_reachable": dev.is_some(),
                "phone_online": online,
            })
        }
        None => json!({"configured": false, "api_reachable": false}),
    }
}

/// Tracks phone battery & charger transitions to announce low-battery & premature-unplug alerts with varied lines.
pub struct PhoneBatteryMonitor {
    last_charging: Option<bool>,
    last_low_alert_secs: Option<u64>,
    last_low_alert_pct: Option<i64>,
    last_unplug_alert_secs: Option<u64>,
    low_idx: usize,
    unplug_idx: usize,
}

impl PhoneBatteryMonitor {
    pub fn new() -> Self {
        Self {
            last_charging: None,
            last_low_alert_secs: None,
            last_low_alert_pct: None,
            last_unplug_alert_secs: None,
            low_idx: 0,
            unplug_idx: 0,
        }
    }

    /// Evaluates `(pct, state_str)` at `now_secs`; returns `Some((spoken_msg, is_unplug_event))`.
    pub fn evaluate(&mut self, pct: i64, state_str: &str, now_secs: u64) -> Option<(String, bool)> {
        let is_charging = state_str.eq_ignore_ascii_case("charging")
            || state_str.eq_ignore_ascii_case("full");
        let was_charging = self.last_charging;
        self.last_charging = Some(is_charging);

        if is_charging {
            self.last_low_alert_secs = None;
            self.last_low_alert_pct = None;
            return None;
        }

        if pct >= 30 {
            self.last_low_alert_secs = None;
            self.last_low_alert_pct = None;
            return None;
        }

        // Case 1: Just unplugged while still under 30%!
        if was_charging == Some(true) {
            let cooldown_ok = self
                .last_unplug_alert_secs
                .map_or(true, |t| now_secs.saturating_sub(t) >= 90);
            if cooldown_ok {
                self.last_unplug_alert_secs = Some(now_secs);
                self.last_low_alert_secs = Some(now_secs);
                self.last_low_alert_pct = Some(pct);
                let line = self.next_unplug_line(pct);
                return Some((line, true));
            }
        }

        // Case 2: Under 30% and not charging
        let elapsed = self
            .last_low_alert_secs
            .map(|t| now_secs.saturating_sub(t))
            .unwrap_or(u64::MAX);
        let dropped_enough = self
            .last_low_alert_pct
            .map_or(false, |prev| pct <= prev - 5);
        let repeat_interval = if pct <= 15 { 600 } else { 1200 };

        if self.last_low_alert_secs.is_none() || dropped_enough || elapsed >= repeat_interval {
            self.last_low_alert_secs = Some(now_secs);
            self.last_low_alert_pct = Some(pct);
            let line = self.next_low_line(pct);
            return Some((line, false));
        }

        None
    }

    fn next_unplug_line(&mut self, pct: i64) -> String {
        let variants = [
            format!("Where are you taking your phone, sir? It is only at {} percent and not charged enough yet.", pct),
            format!("Hold on, brother — you just unplugged your phone at {} percent. Give it a bit more juice before heading off!", pct),
            format!("Easy there, lad! Your phone only reached {} percent before you pulled the charger. Best plug it back in soon.", pct),
            format!("Aye, taking your phone at {} percent? It is nowhere near charged enough yet, sir.", pct),
            format!("Mind your battery, brother — you disconnected your phone at {} percent, and it still needs a proper charge.", pct),
            format!("Not so fast, sir — your phone is still only at {} percent after unplugging. Don't let it run dry!", pct),
        ];
        let msg = variants[self.unplug_idx % variants.len()].clone();
        self.unplug_idx = self.unplug_idx.wrapping_add(1);
        msg
    }

    fn next_low_line(&mut self, pct: i64) -> String {
        let variants = [
            format!("Heads up, brother — your phone battery is low at {} percent and not charging. Might want to plug it in.", pct),
            format!("Just a heads up, sir: your phone is down to {} percent battery without a charger.", pct),
            format!("Your phone is running low at {} percent, lad. Better hook it up to power soon.", pct),
            format!("Aye, keep an eye on your phone — it is sitting at {} percent and still unplugged.", pct),
            format!("Friendly reminder from Mimir: your phone battery dipped to {} percent and could use a charge.", pct),
            format!("Your phone is down to {} percent juice, brother. Don't let it die on you.", pct),
            format!("Notice, sir: your phone has only {} percent battery left and is off the charger.", pct),
            format!("Time for a top-up soon — your phone battery is down to {} percent.", pct),
        ];
        let msg = variants[self.low_idx % variants.len()].clone();
        self.low_idx = self.low_idx.wrapping_add(1);
        msg
    }
}

#[cfg(test)]
mod tests {
    use super::{is_emulator_adb_line, is_explicit_web_url, open_phone_app_opts, PhoneBatteryMonitor};

    #[test]
    fn test_phone_app_launch_never_fakes_wa_me_links() {
        assert_eq!(is_explicit_web_url("whatsapp"), None);
        assert_eq!(is_explicit_web_url("ampere"), None);
        assert_eq!(is_explicit_web_url("youtube"), None);
        assert_eq!(is_explicit_web_url("youtube.com"), Some("https://youtube.com".to_string()));
        assert_eq!(is_explicit_web_url("https://wa.me/123"), Some("https://wa.me/123".to_string()));
        if !cfg!(test) {
            unreachable!();
        }
        // In test cfg, nectar_app_windows_available() is false -> must never emit "wa.me" or web link message for WhatsApp
        let res = open_phone_app_opts("whatsapp", false);
        assert!(!res.contains("wa.me") && !res.contains("Sent whatsapp") && !res.contains("Opening whatsapp"));

        assert_eq!(
            super::detect_nectar_intent("Can you open WhatsApp on my phone?"),
            Some(super::NectarQuery::OpenPhoneApp {
                target: "whatsapp".to_string(),
                mirror_on_pc: false,
            })
        );
        assert_eq!(
            super::detect_nectar_intent("mirror WhatsApp in nectar link window"),
            Some(super::NectarQuery::OpenPhoneApp {
                target: "whatsapp".to_string(),
                mirror_on_pc: true,
            })
        );
        assert_eq!(
            super::detect_nectar_intent("PC on NectarLink from my phone but what I meant was"),
            None
        );
        assert_eq!(
            super::detect_nectar_intent("Check NectarLink status"),
            Some(super::NectarQuery::DeviceStatus)
        );
    }

    #[test]
    fn test_adb_filters_out_emulators() {
        assert!(is_emulator_adb_line("127.0.0.1:16448", "product:e3q model:SM_S926B device:e3q"));
        assert!(is_emulator_adb_line("emulator-5554", "product:sdk_gphone64"));
        assert!(!is_emulator_adb_line("8f3a91c2", "usb:1-1 product:citrus model:M2010J19SI device:citrus"));
    }

    #[test]
    fn test_phone_battery_monitor_low_and_unplug_varied() {
        let mut mon = PhoneBatteryMonitor::new();
        assert!(mon.evaluate(45, "not_charging", 100).is_none());

        let (m1, u1) = mon.evaluate(28, "not_charging", 200).expect("first <30% alert");
        assert!(!u1 && m1.contains("28"));
        assert!(mon.evaluate(26, "not_charging", 230).is_none());

        let (m2, u2) = mon.evaluate(22, "not_charging", 260).expect(">=5% drop triggers second varied alert");
        assert!(!u2 && m2.contains("22"));
        assert_ne!(m1, m2);

        // Plug in, then unplug while still < 30%
        assert!(mon.evaluate(23, "charging", 300).is_none());
        let (mu1, iu1) = mon.evaluate(23, "not_charging", 400).expect("unplug <30% alert");
        assert!(iu1 && mu1.contains("23"));

        // Re-plug and unplug again > 90s later -> different line
        assert!(mon.evaluate(24, "charging", 450).is_none());
        let (mu2, iu2) = mon.evaluate(24, "not_charging", 520).expect("second unplug <30% varied alert");
        assert!(iu2 && mu2.contains("24"));
        assert_ne!(mu1, mu2);
    }
}

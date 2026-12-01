//! 100% local, zero-cloud Nectar Link + Windows Notification reader.
//! Data stays strictly on this PC (127.0.0.1 loopback + local read-only SQLite);
//! notification bodies and OTP codes are never sent to Groq or written to logs.

use libloading::Library;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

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

fn phone_status_sentence(cfg: &NectarApiConfig) -> String {
    match nectar_get_loopback(cfg, "/v1/devices") {
        Ok(v) => {
            if let Some(arr) = v["devices"].as_array() {
                if arr.is_empty() {
                    return "Nectar Link local API is active, with no phone paired right now.".into();
                }
                let mut parts = Vec::new();
                for d in arr {
                    let name = d["name"].as_str().unwrap_or("your phone");
                    let online = d["online"].as_bool().unwrap_or(false);
                    let bat = d["battery"]
                        .as_i64()
                        .or_else(|| d["battery"].as_f64().map(|x| x.round() as i64));
                    let bat_str = match bat {
                        Some(b) => format!(" at {} percent battery", b),
                        None => String::new(),
                    };
                    let state_str = if online { "connected" } else { "offline" };
                    parts.push(format!("{} is {}{}", name, state_str, bat_str));
                }
                format!("Nectar Link local API is active. {}.", parts.join(", "))
            } else {
                "Nectar Link local API is active.".into()
            }
        }
        Err(e) => format!("I could not reach Nectar Link on localhost: {}", e),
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
    ReadClipboard,
}

/// Detects Nectar Link / phone notification / OTP commands deterministically so they run
/// 100% locally without sending notification data or OTPs to Groq cloud.
pub fn detect_nectar_intent(text: &str) -> Option<NectarQuery> {
    let cleaned: String = text
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c.is_whitespace() { c } else { ' ' })
        .collect();
    let norm = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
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

    if padded.contains(" nectar link ") || padded.contains(" nectarlink ") || padded.contains(" phone battery ") || padded.contains(" phone connected ") || padded.contains(" phone online ") {
        if !padded.contains(" notification") && !padded.contains(" message") && !padded.contains(" sms") {
            return Some(NectarQuery::DeviceStatus);
        }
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
        NectarQuery::ReadClipboard => match nectar_get_loopback(c, "/v1/clipboard") {
            Ok(cb) => {
                let txt = cb["text"].as_str().unwrap_or("").trim();
                if txt.is_empty() {
                    ("Your Nectar Link synced clipboard is currently empty.".into(), true)
                } else if txt.len() > 180 {
                    (
                        format!(
                            "Your Nectar Link clipboard has {} characters. It starts with: {}",
                            txt.len(),
                            format_digits_for_speech(&txt[..120])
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

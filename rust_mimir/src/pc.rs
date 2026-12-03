//! Safe native Windows PC control actions for Mimir: games/apps, sound devices,
//! Bluetooth, Wi-Fi, HID peripherals, window/UI transparency, power, and full stats.

use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::Read;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{BOOL, HWND, LPARAM};
use windows_sys::Win32::System::Registry::{
    RegCloseKey, RegOpenKeyExW, RegSetValueExW, HKEY, HKEY_CURRENT_USER, KEY_SET_VALUE, REG_DWORD,
};
use windows_sys::Win32::System::Shutdown::LockWorkStation;
use windows_sys::Win32::System::SystemInformation::{
    GetTickCount64, GlobalMemoryStatusEx, MEMORYSTATUSEX,
};
use windows_sys::Win32::System::Threading::{
    AttachThreadInput, GetCurrentThreadId, GetSystemTimes, OpenProcess,
    QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    keybd_event, MapVirtualKeyW, SendInput, VkKeyScanW, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT,
    KEYEVENTF_KEYUP, KEYEVENTF_UNICODE, MAPVK_VK_TO_VSC, VK_CONTROL, VK_LWIN,
    VK_MEDIA_NEXT_TRACK, VK_MEDIA_PLAY_PAUSE, VK_MEDIA_PREV_TRACK, VK_MEDIA_STOP, VK_RETURN,
    VK_SHIFT, VK_VOLUME_DOWN, VK_VOLUME_MUTE, VK_VOLUME_UP,
};
use windows_sys::Win32::UI::Shell::ShellExecuteW;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    BringWindowToTop, EnumWindows, GetForegroundWindow, GetWindowLongW, GetWindowTextW,
    GetWindowThreadProcessId, IsWindowVisible, PostMessageW, SetForegroundWindow,
    SetLayeredWindowAttributes, SetWindowLongW, SetWindowPos, ShowWindow, GWL_EXSTYLE,
    HWND_BROADCAST, HWND_NOTOPMOST, HWND_TOPMOST, LWA_ALPHA, SC_MONITORPOWER, SWP_NOMOVE,
    SWP_NOSIZE, SW_MAXIMIZE, SW_MINIMIZE, SW_RESTORE, SW_SHOWNORMAL, WM_SETTINGCHANGE,
    WM_SYSCOMMAND, WS_EX_LAYERED, WS_EX_TOPMOST,
};

const CREATE_NO_WINDOW: u32 = 0x08000000;

struct TelemetryCache {
    prev_idle: u64,
    prev_kernel: u64,
    prev_user: u64,
    last_cpu_pct: i64,
    last_gpu_fetch: Option<Instant>,
    gpu_power_w: f64,
    gpu_temp_c: f64,
    gpu_usage: i64,
}

static TELEMETRY_CACHE: OnceLock<Mutex<TelemetryCache>> = OnceLock::new();

fn telemetry_lock() -> &'static Mutex<TelemetryCache> {
    TELEMETRY_CACHE.get_or_init(|| {
        Mutex::new(TelemetryCache {
            prev_idle: 0,
            prev_kernel: 0,
            prev_user: 0,
            last_cpu_pct: 0,
            last_gpu_fetch: None,
            gpu_power_w: 0.0,
            gpu_temp_c: 0.0,
            gpu_usage: 0,
        })
    })
}

fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn filetime_to_u64(ft: &windows_sys::Win32::Foundation::FILETIME) -> u64 {
    ((ft.dwHighDateTime as u64) << 32) | (ft.dwLowDateTime as u64)
}

fn shell_open(target: &str, args: Option<&str>) -> Result<(), String> {
    let op = to_wide("open");
    let file = to_wide(target);
    let parms = args.map(to_wide);
    let p_ptr = parms.as_ref().map_or(std::ptr::null(), |v| v.as_ptr());
    let ret = unsafe {
        ShellExecuteW(
            0 as HWND,
            op.as_ptr(),
            file.as_ptr(),
            p_ptr,
            std::ptr::null(),
            SW_SHOWNORMAL,
        )
    } as isize;
    if ret <= 32 {
        Err(format!("ShellExecuteW failed ({}) for {}", ret, target))
    } else {
        Ok(())
    }
}

fn run_ps(script: &str) -> Result<String, String> {
    // Pass UTF-16LE base64 -EncodedCommand to avoid any escaping/quoting bugs
    let utf16: Vec<u8> = script
        .encode_utf16()
        .flat_map(|u| u.to_le_bytes())
        .collect();
    let b64 = base64_encode(&utf16);
    let out = Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-EncodedCommand", &b64])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| format!("Failed spawning powershell: {}", e))?;
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    if out.status.success() {
        Ok(stdout)
    } else if !stdout.is_empty() {
        Ok(stdout)
    } else {
        Err(if stderr.is_empty() {
            format!("PowerShell exited with {}", out.status)
        } else {
            stderr
        })
    }
}

fn base64_encode(data: &[u8]) -> String {
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((data.len() + 2) / 3 * 4);
    for ch in data.chunks(3) {
        let b0 = ch[0] as u32;
        let b1 = if ch.len() > 1 { ch[1] as u32 } else { 0 };
        let b2 = if ch.len() > 2 { ch[2] as u32 } else { 0 };
        let v = (b0 << 16) | (b1 << 8) | b2;
        out.push(TBL[((v >> 18) & 0x3F) as usize] as char);
        out.push(TBL[((v >> 12) & 0x3F) as usize] as char);
        out.push(if ch.len() > 1 { TBL[((v >> 6) & 0x3F) as usize] as char } else { '=' });
        out.push(if ch.len() > 2 { TBL[(v & 0x3F) as usize] as char } else { '=' });
    }
    out
}

fn tap_vk(vk: u16, count: usize) {
    for _ in 0..count {
        unsafe {
            keybd_event(vk as u8, 0, 0, 0);
            keybd_event(vk as u8, 0, KEYEVENTF_KEYUP, 0);
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}

fn tap_win_combo(key: u8) {
    unsafe {
        keybd_event(VK_LWIN as u8, 0, 0, 0);
        keybd_event(key, 0, 0, 0);
        keybd_event(key, 0, KEYEVENTF_KEYUP, 0);
        keybd_event(VK_LWIN as u8, 0, KEYEVENTF_KEYUP, 0);
    }
}

fn open_url_in_brave(url: &str) -> Result<(), String> {
    let local_app = std::env::var("LOCALAPPDATA").unwrap_or_default();
    let brave = PathBuf::from(local_app).join(r"BraveSoftware\Brave-Browser\Application\brave.exe");
    if brave.exists() {
        shell_open(&brave.to_string_lossy(), Some(url))
    } else {
        shell_open(url, None)
    }
}

fn shared_media_agent() -> &'static ureq::Agent {
    static AGENT: OnceLock<ureq::Agent> = OnceLock::new();
    AGENT.get_or_init(|| {
        ureq::AgentBuilder::new()
            .resolver(crate::brain::resolve_ipv4_first)
            .timeout_connect(Duration::from_secs(2))
            .timeout(Duration::from_secs(3))
            .build()
    })
}

pub fn extract_first_youtube_video_id(html: &str) -> Option<String> {
    const MARKER: &str = "\"videoRenderer\":{\"videoId\":\"";
    let mut search_from = 0usize;
    while let Some(rel) = html[search_from..].find(MARKER) {
        let id_start = search_from + rel + MARKER.len();
        if let Some(cand) = html.get(id_start..id_start + 11) {
            if cand.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_') {
                return Some(cand.to_string());
            }
        }
        search_from = id_start;
    }
    None
}

pub fn resolve_youtube_top_video_url_http(query: &str) -> (String, bool) {
    let search_url = format!("https://www.youtube.com/results?search_query={}", url_encode(query));
    let Ok(resp) = shared_media_agent()
        .get(&search_url)
        .set("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64)")
        .set("Accept-Language", "en-US,en;q=0.9")
        .timeout(Duration::from_secs(4))
        .call()
    else {
        return (search_url, false);
    };

    let mut reader = resp.into_reader();
    // YouTube places ytInitialData ("videoRenderer") around 850 KB - 1.3 MB into the HTML
    let mut buf = Vec::with_capacity(1200 * 1024);
    let mut chunk = [0u8; 32 * 1024];
    while buf.len() < 2_500_000 {
        match reader.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let scan_from = buf.len().saturating_sub(96);
                buf.extend_from_slice(&chunk[..n]);
                let tail = String::from_utf8_lossy(&buf[scan_from..]);
                if let Some(vid) = extract_first_youtube_video_id(&tail) {
                    return (format!("https://www.youtube.com/watch?v={}", vid), true);
                }
            }
        }
    }
    (search_url, false)
}

pub fn resolve_youtube_top_video_url(query: &str) -> (String, bool) {
    if cfg!(test) {
        return (
            format!("https://www.youtube.com/results?search_query={}", url_encode(query)),
            false,
        );
    }
    resolve_youtube_top_video_url_http(query)
}

fn find_spotify_hwnd() -> Option<isize> {
    enumerate_visible_windows()
        .into_iter()
        .find(|w| w.exe.eq_ignore_ascii_case("Spotify.exe"))
        .map(|w| w.hwnd)
}

fn attach_and_focus_hwnd(hwnd_val: isize) {
    unsafe {
        let hwnd = hwnd_val as HWND;
        ShowWindow(hwnd, SW_RESTORE);
        let fg = GetForegroundWindow();
        let cur_tid = GetCurrentThreadId();
        let mut fg_tid = 0u32;
        if !fg.is_null() {
            fg_tid = GetWindowThreadProcessId(fg, std::ptr::null_mut());
        }
        let attached = fg_tid != 0 && fg_tid != cur_tid && AttachThreadInput(cur_tid, fg_tid, 1) != 0;
        BringWindowToTop(hwnd);
        SetForegroundWindow(hwnd);
        if attached {
            AttachThreadInput(cur_tid, fg_tid, 0);
        }
    }
}

fn tap_vk_with_scan(vk: u16) {
    unsafe {
        let scan = MapVirtualKeyW(vk as u32, MAPVK_VK_TO_VSC) as u8;
        keybd_event(vk as u8, scan, 0, 0);
        std::thread::sleep(Duration::from_millis(18));
        keybd_event(vk as u8, scan, KEYEVENTF_KEYUP, 0);
    }
}

fn tap_ctrl_key(vk: u16) {
    unsafe {
        let ctrl_scan = MapVirtualKeyW(VK_CONTROL as u32, MAPVK_VK_TO_VSC) as u8;
        let key_scan = MapVirtualKeyW(vk as u32, MAPVK_VK_TO_VSC) as u8;
        keybd_event(VK_CONTROL as u8, ctrl_scan, 0, 0);
        keybd_event(vk as u8, key_scan, 0, 0);
        std::thread::sleep(Duration::from_millis(18));
        keybd_event(vk as u8, key_scan, KEYEVENTF_KEYUP, 0);
        keybd_event(VK_CONTROL as u8, ctrl_scan, KEYEVENTF_KEYUP, 0);
    }
}

fn send_keyboard_text(text: &str) {
    for code_unit in text.encode_utf16() {
        let mapped = unsafe { VkKeyScanW(code_unit) };
        if mapped != -1 {
            let vk = (mapped & 0xFF) as u8;
            let shift = (mapped >> 8) & 0xFF;
            if (shift & 6) == 0 {
                unsafe {
                    let shift_scan = MapVirtualKeyW(VK_SHIFT as u32, MAPVK_VK_TO_VSC) as u8;
                    let key_scan = MapVirtualKeyW(vk as u32, MAPVK_VK_TO_VSC) as u8;
                    if (shift & 1) != 0 {
                        keybd_event(VK_SHIFT as u8, shift_scan, 0, 0);
                    }
                    keybd_event(vk, key_scan, 0, 0);
                    std::thread::sleep(Duration::from_millis(10));
                    keybd_event(vk, key_scan, KEYEVENTF_KEYUP, 0);
                    if (shift & 1) != 0 {
                        keybd_event(VK_SHIFT as u8, shift_scan, KEYEVENTF_KEYUP, 0);
                    }
                }
                std::thread::sleep(Duration::from_millis(25));
                continue;
            }
        }
        let inputs = [
            INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: 0,
                        wScan: code_unit,
                        dwFlags: KEYEVENTF_UNICODE,
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            },
            INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: 0,
                        wScan: code_unit,
                        dwFlags: KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            },
        ];
        unsafe {
            SendInput(
                inputs.len() as u32,
                inputs.as_ptr(),
                std::mem::size_of::<INPUT>() as i32,
            );
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}

fn read_spotify_gsmtc_state() -> (String, String) {
    let script = r#"
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function AwaitOp($op, $t) { $asTaskGeneric.MakeGenericMethod($t).Invoke($null, @($op)).GetAwaiter().GetResult() }
$null = [Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager, Windows.Media.Control, ContentType=WindowsRuntime]
$mgr = AwaitOp ([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager]::RequestAsync()) ([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager])
foreach ($s in $mgr.GetSessions()) {
    if ($s.SourceAppUserModelId -match "Spotify") {
        $pb = $s.GetPlaybackInfo()
        $mp = AwaitOp ($s.TryGetMediaPropertiesAsync()) ([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionMediaProperties])
        Write-Output "$($pb.PlaybackStatus)|$($mp.Artist) - $($mp.Title)"
        exit 0
    }
}
Write-Output "NONE|"
"#;
    if let Ok(out) = run_ps(script) {
        if let Some((st, tr)) = out.trim().split_once('|') {
            return (st.to_string(), tr.to_string());
        }
    }
    ("NONE".into(), String::new())
}

fn ensure_spotify_page_playing(hwnd_val: isize, query: &str, before_status: &str, before_track: &str) {
    let q_esc = query.replace('\'', "''");
    let b_st = before_status.replace('\'', "''");
    let b_tr = before_track.replace('\'', "''");
    let script = format!(
        r#"
$HwndVal = [long]{hwnd}
$Query = '{query}'
$BeforeStatus = '{b_st}'
$BeforeTrack = '{b_tr}'

Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
Add-Type -AssemblyName System.Runtime.WindowsRuntime
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public class SpPlayClick {{
    [DllImport("user32.dll")] public static extern bool SetCursorPos(int X, int Y);
    [DllImport("user32.dll")] public static extern void mouse_event(uint dwFlags, int dx, int dy, uint dwData, UIntPtr dwExtraInfo);
    public static void LeftClick(int x, int y) {{
        SetCursorPos(x, y);
        System.Threading.Thread.Sleep(40);
        mouse_event(0x0002, 0, 0, 0, UIntPtr.Zero);
        System.Threading.Thread.Sleep(30);
        mouse_event(0x0004, 0, 0, 0, UIntPtr.Zero);
    }}
}}
"@

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{ $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' }})[0]
function AwaitOp($op, $t) {{ $asTaskGeneric.MakeGenericMethod($t).Invoke($null, @($op)).GetAwaiter().GetResult() }}
$null = [Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager, Windows.Media.Control, ContentType=WindowsRuntime]

function Get-SpotifyPlayback {{
    try {{
        $mgr = AwaitOp ([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager]::RequestAsync()) ([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager])
        foreach ($s in $mgr.GetSessions()) {{
            if ($s.SourceAppUserModelId -match "Spotify") {{
                $pb = $s.GetPlaybackInfo()
                $mp = AwaitOp ($s.TryGetMediaPropertiesAsync()) ([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionMediaProperties])
                return @($pb.PlaybackStatus.ToString(), "$($mp.Artist) - $($mp.Title)")
            }}
        }}
    }} catch {{}}
    return @("NONE", "")
}}

$cur = Get-SpotifyPlayback
if ($cur[0] -eq "Playing" -and (($cur[1] -ne $BeforeTrack) -or ($BeforeStatus -ne "Playing"))) {{
    Write-Output ("ALREADY_PLAYING|" + $cur[1])
    exit 0
}}

$el = [System.Windows.Automation.AutomationElement]::FromHandle([IntPtr]$HwndVal)
if (-not $el) {{ exit 1 }}
$winRect = $el.Current.BoundingRectangle
$condBtn = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::Button)
$qLow = $Query.Trim().ToLowerInvariant()

for ($attempt = 0; $attempt -lt 6; $attempt++) {{
    $btns = $el.FindAll([System.Windows.Automation.TreeScope]::Descendants, $condBtn)
    $best = $null
    $bestScore = -1
    foreach ($b in $btns) {{
        $name = [string]$b.Current.Name
        if ([string]::IsNullOrWhiteSpace($name)) {{ continue }}
        $r = $b.Current.BoundingRectangle
        if ($r.IsEmpty -or $r.Width -lt 16 -or $r.Height -lt 16) {{ continue }}
        # Exclude top window/search header and bottom player transport bar (avoid resuming old queue track!)
        if ($r.Top -lt ($winRect.Top + 70)) {{ continue }}
        if ($r.Bottom -gt ($winRect.Bottom - 125)) {{ continue }}
        $low = $name.Trim().ToLowerInvariant()
        if ($low -eq "play" -or $low.StartsWith("play ")) {{
            if ($low.Contains("shuffle") -or $low.Contains("video") -or $low.Contains("device")) {{ continue }}
            $score = 10
            if (-not [string]::IsNullOrWhiteSpace($qLow) -and $low.Contains($qLow)) {{
                $score = 100
            }} elseif ($low -eq "play") {{
                $score = 60
            }}
            if ($score -gt $bestScore) {{
                $bestScore = $score
                $best = $b
                if ($score -eq 100) {{ break }}
            }}
        }}
    }}
    if ($best) {{
        $invObj = $null
        if ($best.TryGetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern, [ref]$invObj)) {{
            $invObj.Invoke()
            Start-Sleep -Milliseconds 350
            $after = Get-SpotifyPlayback
            if ($after[0] -eq "Playing" -and (($after[1] -ne $BeforeTrack) -or ($BeforeStatus -ne "Playing"))) {{
                Write-Output ("UIA_INVOKED|" + $best.Current.Name)
                exit 0
            }}
        }}
        $rc = $best.Current.BoundingRectangle
        [SpPlayClick]::LeftClick([int]($rc.Left + $rc.Width / 2), [int]($rc.Top + $rc.Height / 2))
        Write-Output ("UIA_CLICKED|" + $best.Current.Name)
        exit 0
    }}
    Start-Sleep -Milliseconds 320
}}
exit 2
"#,
        hwnd = hwnd_val,
        query = q_esc,
        b_st = b_st,
        b_tr = b_tr,
    );
    let _ = run_ps(&script);
}

fn spawn_spotify_search_and_play(query: String) {
    if cfg!(test) || query.trim().is_empty() {
        return;
    }
    std::thread::spawn(move || {
        let (before_status, before_track) = read_spotify_gsmtc_state();
        let roam_app = std::env::var("APPDATA").unwrap_or_default();
        let spot_exe = PathBuf::from(&roam_app).join(r"Spotify\Spotify.exe");
        let launch_target = if spot_exe.exists() {
            spot_exe.to_string_lossy().into_owned()
        } else {
            "spotify:".to_string()
        };
        let was_visible = find_spotify_hwnd().is_some();
        let _ = shell_open(&launch_target, None);

        let mut hwnd = None;
        for _ in 0..36 {
            if let Some(h) = find_spotify_hwnd() {
                hwnd = Some(h);
                break;
            }
            std::thread::sleep(Duration::from_millis(220));
        }
        let Some(h) = hwnd else {
            return;
        };
        // Allow Chromium/React UI & shortcuts to finish mounting on cold launch
        std::thread::sleep(Duration::from_millis(if was_visible { 350 } else { 3500 }));
        attach_and_focus_hwnd(h);
        if unsafe { GetForegroundWindow() } != h as HWND {
            std::thread::sleep(Duration::from_millis(200));
            attach_and_focus_hwnd(h);
        }
        std::thread::sleep(Duration::from_millis(250));
        // Spotify Desktop Ctrl+K focuses Quick Search; wait for modal input, type hardware VKs + Enter
        tap_ctrl_key(0x4B); // 'K'
        std::thread::sleep(Duration::from_millis(550));
        send_keyboard_text(query.trim());
        std::thread::sleep(Duration::from_millis(1350));
        tap_vk_with_scan(VK_RETURN);
        // Wait for track autoplay OR Artist/Album page render; if still paused/unchanged, click the page's Play button
        std::thread::sleep(Duration::from_millis(1200));
        ensure_spotify_page_playing(h, query.trim(), &before_status, &before_track);
    });
}

pub fn url_encode(q: &str) -> String {
    let mut out = String::with_capacity(q.len() * 2);
    for b in q.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

fn parse_vdf_quoted_strings(line: &str) -> Vec<String> {
    let mut res = Vec::new();
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '"' {
            let mut s = String::new();
            while let Some(nc) = chars.next() {
                if nc == '\\' {
                    if let Some(esc) = chars.next() {
                        s.push(esc);
                    }
                } else if nc == '"' {
                    break;
                } else {
                    s.push(nc);
                }
            }
            res.push(s);
        }
    }
    res
}

fn collect_steam_games(out: &mut BTreeMap<String, (String, Option<String>)>) {
    let vdf_path = PathBuf::from(r"C:\Program Files (x86)\Steam\steamapps\libraryfolders.vdf");
    let mut lib_paths = vec![PathBuf::from(r"C:\Program Files (x86)\Steam")];
    if let Ok(txt) = std::fs::read_to_string(&vdf_path) {
        for line in txt.lines() {
            let qs = parse_vdf_quoted_strings(line);
            if qs.len() == 2 && qs[0] == "path" {
                let p = PathBuf::from(qs[1].replace("\\\\", "\\"));
                if !lib_paths.contains(&p) {
                    lib_paths.push(p);
                }
            }
        }
    }
    for lib in lib_paths {
        let steamapps = lib.join("steamapps");
        if let Ok(rd) = std::fs::read_dir(steamapps) {
            for entry in rd.flatten() {
                let p = entry.path();
                if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
                    if fname.starts_with("appmanifest_") && fname.ends_with(".acf") {
                        if let Ok(txt) = std::fs::read_to_string(&p) {
                            let mut appid = String::new();
                            let mut name = String::new();
                            for line in txt.lines() {
                                let qs = parse_vdf_quoted_strings(line);
                                if qs.len() == 2 {
                                    if qs[0] == "appid" {
                                        appid = qs[1].clone();
                                    } else if qs[0] == "name" {
                                        name = qs[1].clone();
                                    }
                                }
                            }
                            if !appid.is_empty() && !name.is_empty() && !name.contains("Redistributable") {
                                out.insert(
                                    name.to_ascii_lowercase(),
                                    (format!("steam://rungameid/{}", appid), None),
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

fn collect_curated_apps() -> BTreeMap<String, (String, Option<String>)> {
    let mut map = BTreeMap::new();
    let local_app = std::env::var("LOCALAPPDATA").unwrap_or_default();
    let roam_app = std::env::var("APPDATA").unwrap_or_default();
    let user_prof = std::env::var("USERPROFILE").unwrap_or_default();

    let insert = |m: &mut BTreeMap<String, (String, Option<String>)>, k: &str, exe: String, args: Option<String>| {
        m.insert(k.to_string(), (exe, args));
    };

    let brave = PathBuf::from(&local_app).join(r"BraveSoftware\Brave-Browser\Application\brave.exe");
    let brave_exe = if brave.exists() { brave.to_string_lossy().into_owned() } else { "brave.exe".into() };
    insert(&mut map, "brave", brave_exe.clone(), None);
    insert(&mut map, "browser", brave_exe.clone(), None);
    insert(&mut map, "default browser", brave_exe.clone(), None);
    insert(&mut map, "my browser", brave_exe.clone(), None);
    insert(&mut map, "my default browser", brave_exe.clone(), None);
    insert(&mut map, "chrome", "chrome.exe".into(), None);
    insert(&mut map, "youtube", brave_exe.clone(), Some("https://www.youtube.com".into()));
    insert(&mut map, "youtube.com", brave_exe.clone(), Some("https://www.youtube.com".into()));
    insert(&mut map, "youtube music", brave_exe.clone(), Some("https://music.youtube.com".into()));
    insert(&mut map, "yt music", brave_exe.clone(), Some("https://music.youtube.com".into()));
    insert(&mut map, "google", brave_exe.clone(), Some("https://www.google.com".into()));
    insert(&mut map, "github", brave_exe.clone(), Some("https://github.com".into()));
    insert(&mut map, "reddit", brave_exe.clone(), Some("https://reddit.com".into()));
    insert(&mut map, "twitch", brave_exe, Some("https://twitch.tv".into()));

    let disc = PathBuf::from(&local_app).join(r"Discord\Update.exe");
    if disc.exists() {
        insert(&mut map, "discord", disc.to_string_lossy().into_owned(), Some("--processStart Discord.exe".into()));
    } else {
        insert(&mut map, "discord", "discord:".into(), None);
    }

    let spot = PathBuf::from(&roam_app).join(r"Spotify\Spotify.exe");
    insert(&mut map, "spotify", if spot.exists() { spot.to_string_lossy().into_owned() } else { "spotify:".into() }, None);
    insert(&mut map, "steam", "steam://open/main".into(), None);

    let vlc = PathBuf::from(r"C:\Program Files\VideoLAN\VLC\vlc.exe");
    insert(&mut map, "vlc", if vlc.exists() { vlc.to_string_lossy().into_owned() } else { "vlc.exe".into() }, None);

    let ins_code = PathBuf::from(&local_app).join(r"Programs\Microsoft VS Code Insiders\Code - Insiders.exe");
    let std_code = PathBuf::from(&local_app).join(r"Programs\Microsoft VS Code\Code.exe");
    let code_exe = if ins_code.exists() {
        ins_code.to_string_lossy().into_owned()
    } else if std_code.exists() {
        std_code.to_string_lossy().into_owned()
    } else {
        "code".into()
    };
    insert(&mut map, "vscode", code_exe.clone(), None);
    insert(&mut map, "vs code", code_exe.clone(), None);
    insert(&mut map, "code", code_exe, None);

    let genshin = PathBuf::from(r"E:\Games\HoYoPlay\games\Genshin Impact game\GenshinImpact.exe");
    if genshin.exists() {
        let g_exe = genshin.to_string_lossy().into_owned();
        insert(&mut map, "genshin impact", g_exe.clone(), None);
        insert(&mut map, "genshin", g_exe, None);
    }
    let riot = PathBuf::from(r"C:\Riot Games\Riot Client\RiotClientServices.exe");
    if riot.exists() {
        insert(&mut map, "valorant", riot.to_string_lossy().into_owned(), Some("--launch-product=valorant --launch-patchline=live".into()));
        insert(&mut map, "riot client", riot.to_string_lossy().into_owned(), None);
    }
    for (name, p) in [
        ("among us", r"E:\Games\Among Us\Among Us.exe"),
        ("big walk", r"E:\Games\Big Walk\Big Walk.exe"),
        ("nfc command deck", r"C:\Users\Gourav\Documents\GitHub\NFC-Command-Deck\app\NFC_Command_Deck.exe"),
    ] {
        if Path::new(p).exists() {
            insert(&mut map, name, p.to_string(), None);
        }
    }

    insert(&mut map, "terminal", "wt.exe".into(), None);
    insert(&mut map, "powershell", "powershell.exe".into(), None);
    insert(&mut map, "explorer", "explorer.exe".into(), None);
    insert(&mut map, "files", "explorer.exe".into(), None);
    insert(&mut map, "downloads", "explorer.exe".into(), Some(PathBuf::from(&user_prof).join("Downloads").to_string_lossy().into_owned()));
    insert(&mut map, "documents", "explorer.exe".into(), Some(PathBuf::from(&user_prof).join("Documents").to_string_lossy().into_owned()));
    insert(&mut map, "notepad", "notepad.exe".into(), None);
    insert(&mut map, "calculator", "calc.exe".into(), None);
    insert(&mut map, "calc", "calc.exe".into(), None);
    insert(&mut map, "task manager", "taskmgr.exe".into(), None);
    insert(&mut map, "taskmgr", "taskmgr.exe".into(), None);
    insert(&mut map, "settings", "ms-settings:".into(), None);
    insert(&mut map, "screenshot", "ms-screenclip:".into(), None);
    insert(&mut map, "home assistant", "http://192.168.1.50:8123".into(), None);
    insert(&mut map, "camera feed", "http://192.168.1.50:8123/camera-feed".into(), None);

    collect_steam_games(&mut map);
    map
}

fn find_start_app(query: &str) -> Option<(String, String)> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return None;
    }
    let script = r#"
Get-StartApps | ForEach-Object {
    "$($_.Name)`t$($_.AppID)"
}
"#;
    let out = run_ps(script).ok()?;
    let mut best: Option<(usize, String, String)> = None;
    for line in out.lines() {
        if let Some((name, appid)) = line.split_once('\t') {
            let nl = name.trim().to_ascii_lowercase();
            if nl == q {
                return Some((name.trim().to_string(), appid.trim().to_string()));
            }
            if nl.contains(&q) && !nl.contains("uninstall") && !nl.contains("help") && !nl.contains("manual") {
                let score = nl.len();
                if best.as_ref().map_or(true, |(bs, _, _)| score < *bs) {
                    best = Some((score, name.trim().to_string(), appid.trim().to_string()));
                }
            }
        }
    }
    best.map(|(_, n, id)| (n, id))
}

fn launch_start_appid(appid: &str) -> Result<(), String> {
    if appid.starts_with("steam://") || appid.starts_with("http://") || appid.starts_with("https://") {
        return shell_open(appid, None);
    }
    if Path::new(appid).exists() {
        return shell_open(appid, None);
    }
    shell_open("explorer.exe", Some(&format!("shell:AppsFolder\\{}", appid)))
}

const CORE_AUDIO_PS_HEADER: &str = r#"
Add-Type -Language CSharp -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class MimirAudio {
    [ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")] class MMDeviceEnumerator {}
    [Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IMMDeviceEnumerator {
        int EnumAudioEndpoints(int dataFlow, int dwStateMask, out IMMDeviceCollection ppDevices);
        int GetDefaultAudioEndpoint(int dataFlow, int role, out IMMDevice ppEndpoint);
    }
    [Guid("0BD7A1BE-7A1A-44DB-8397-CC5392387B5E"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IMMDeviceCollection {
        int GetCount(out uint pcDevices);
        int Item(uint nDevice, out IMMDevice ppDevice);
    }
    [Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IMMDevice {
        int Activate(ref Guid iid, uint dwClsCtx, IntPtr pActivationParams, [MarshalAs(UnmanagedType.IUnknown)] out object ppInterface);
        int OpenPropertyStore(uint stgmAccess, out IntPtr ppProperties);
        int GetId([MarshalAs(UnmanagedType.LPWStr)] out string ppstrId);
    }
    [Guid("5CDF2C82-841E-4546-9722-0CF74078229A"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IAudioEndpointVolume {
        int RegisterControlChangeNotify(IntPtr pNotify);
        int UnregisterControlChangeNotify(IntPtr pNotify);
        int GetChannelCount(out uint pnChannelCount);
        int SetMasterVolumeLevel(float fLevelDB, Guid pguidEventContext);
        int SetMasterVolumeLevelScalar(float fLevel, Guid pguidEventContext);
        int GetMasterVolumeLevel(out float pfLevelDB);
        int GetMasterVolumeLevelScalar(out float pfLevel);
        int SetChannelVolumeLevel(uint nChannel, float fLevelDB, Guid pguidEventContext);
        int SetChannelVolumeLevelScalar(uint nChannel, float fLevel, Guid pguidEventContext);
        int GetChannelVolumeLevel(uint nChannel, out float pfLevelDB);
        int GetChannelVolumeLevelScalar(uint nChannel, out float pfLevel);
        int SetMute([MarshalAs(UnmanagedType.Bool)] bool bMute, Guid pguidEventContext);
        int GetMute(out bool pbMute);
    }
    [ComImport, Guid("870af99c-171d-4f9e-af0d-e63df40c2bc9")] class PolicyConfigClient {}
    [Guid("f8679f50-850a-41cf-9c72-430f290290c8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IPolicyConfig {
        int GetMixFormat(string a, IntPtr b);
        int GetDeviceFormat(string a, int b, IntPtr c);
        int ResetDeviceFormat(string a);
        int SetDeviceFormat(string a, IntPtr b, IntPtr c);
        int GetProcessingPeriod(string a, int b, IntPtr c, IntPtr d);
        int SetProcessingPeriod(string a, IntPtr b);
        int GetShareMode(string a, IntPtr b);
        int SetShareMode(string a, IntPtr b);
        int GetPropertyValue(string a, int b, IntPtr c, IntPtr d);
        int SetPropertyValue(string a, int b, IntPtr c, IntPtr d);
        int SetDefaultEndpoint([MarshalAs(UnmanagedType.LPWStr)] string wszDeviceId, int eRole);
        int SetEndpointVisibility(string a, int b);
    }
    static IAudioEndpointVolume GetVol() {
        var en = (IMMDeviceEnumerator)(new MMDeviceEnumerator());
        IMMDevice def; en.GetDefaultAudioEndpoint(0, 1, out def);
        Guid iid = new Guid("5CDF2C82-841E-4546-9722-0CF74078229A");
        object o; def.Activate(ref iid, 1, IntPtr.Zero, out o);
        return (IAudioEndpointVolume)o;
    }
    public static string GetDefaultId() {
        var en = (IMMDeviceEnumerator)(new MMDeviceEnumerator());
        IMMDevice def; en.GetDefaultAudioEndpoint(0, 1, out def);
        string id; def.GetId(out id);
        return id;
    }
    public static void SetDefault(string id) {
        var pc = (IPolicyConfig)(new PolicyConfigClient());
        pc.SetDefaultEndpoint(id, 0);
        pc.SetDefaultEndpoint(id, 1);
        pc.SetDefaultEndpoint(id, 2);
    }
    public static int GetVolumePct() {
        float lvl; GetVol().GetMasterVolumeLevelScalar(out lvl);
        return (int)Math.Round(lvl * 100.0f);
    }
    public static bool GetMute() {
        bool m; GetVol().GetMute(out m); return m;
    }
    public static void SetVolumePct(int pct) {
        float f = Math.Max(0.0f, Math.Min(1.0f, pct / 100.0f));
        GetVol().SetMasterVolumeLevelScalar(f, Guid.Empty);
    }
    public static void SetMute(bool m) {
        GetVol().SetMute(m, Guid.Empty);
    }
}
"@
"#;

fn audio_status() -> Value {
    let script = format!(
        r#"{}
$defId = [MimirAudio]::GetDefaultId().ToLower()
$vol = [MimirAudio]::GetVolumePct()
$muted = [MimirAudio]::GetMute()
$devs = Get-PnpDevice -Class AudioEndpoint -Status OK -ErrorAction SilentlyContinue | ForEach-Object {{
    $mmId = ($_.InstanceId -replace '^SWD\\MMDEVAPI\\','').ToLower()
    [PSCustomObject]@{{
        name = $_.FriendlyName
        id = $mmId
        is_default = ($mmId -eq $defId)
        type = if ($mmId -match '\{{0\.0\.1\.') {{ 'input' }} else {{ 'output' }}
    }}
}}
[PSCustomObject]@{{
    ok = $true
    volume_pct = $vol
    muted = $muted
    default_id = $defId
    devices = @($devs)
}} | ConvertTo-Json -Depth 4 -Compress
"#,
        CORE_AUDIO_PS_HEADER
    );
    match run_ps(&script).and_then(|s| serde_json::from_str::<Value>(&s).map_err(|e| e.to_string())) {
        Ok(v) => v,
        Err(e) => json!({"ok": false, "error": e}),
    }
}

fn set_audio_device(query: &str) -> Value {
    let q = query.trim();
    if q.is_empty() {
        return json!({"ok": false, "error": "Specify which sound device to switch to."});
    }
    let script = format!(
        r#"{}
$q = "{}"
$eps = Get-PnpDevice -Class AudioEndpoint -Status OK -ErrorAction SilentlyContinue | Where-Object {{ $_.InstanceId -match '\\{{0\.0\.0\.' -and $_.FriendlyName -like "*$q*" }}
if (-not $eps) {{
    @{{ ok = $false; error = "No active playback device matching '$q'" }} | ConvertTo-Json -Compress
}} else {{
    $chosen = $eps | Select-Object -First 1
    $mmId = $chosen.InstanceId -replace '^SWD\\MMDEVAPI\\',''
    [MimirAudio]::SetDefault($mmId)
    @{{ ok = $true; switched_to = $chosen.FriendlyName; id = $mmId }} | ConvertTo-Json -Compress
}}
"#,
        CORE_AUDIO_PS_HEADER,
        q.replace('"', "")
    );
    match run_ps(&script).and_then(|s| serde_json::from_str::<Value>(&s).map_err(|e| e.to_string())) {
        Ok(v) => v,
        Err(e) => json!({"ok": false, "error": e}),
    }
}

fn set_volume_pct(pct: i32) -> Value {
    let clamped = pct.clamp(0, 100);
    let script = format!(
        r#"{}
[MimirAudio]::SetVolumePct({})
[MimirAudio]::SetMute($false)
@{{ ok = $true; volume_pct = [MimirAudio]::GetVolumePct(); muted = [MimirAudio]::GetMute() }} | ConvertTo-Json -Compress
"#,
        CORE_AUDIO_PS_HEADER, clamped
    );
    match run_ps(&script).and_then(|s| serde_json::from_str::<Value>(&s).map_err(|e| e.to_string())) {
        Ok(v) => v,
        Err(e) => json!({"ok": false, "error": e}),
    }
}

fn bluetooth_status() -> Value {
    let script = r#"
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
$null = [Windows.Devices.Radios.Radio, Windows.System.Devices, ContentType=WindowsRuntime]
$op = [Windows.Devices.Radios.Radio]::GetRadiosAsync()
$radios = $asTask.MakeGenericMethod([System.Collections.Generic.IReadOnlyList[Windows.Devices.Radios.Radio]]).Invoke($null, @($op)).GetAwaiter().GetResult()
$bt = $radios | Where-Object { $_.Kind -eq 'Bluetooth' } | Select-Object -First 1
$devs = Get-PnpDevice -Class Bluetooth -Status OK -ErrorAction SilentlyContinue | Where-Object { $_.FriendlyName -notmatch 'Generic|Enumerator|Protocol|Attribute|Information|Adapter|RFCOMM|Service' } | Select-Object -ExpandProperty FriendlyName -Unique
[PSCustomObject]@{
    ok = $true
    radio_state = if ($bt) { $bt.State.ToString() } else { "Unknown" }
    devices = @($devs)
} | ConvertTo-Json -Compress
"#;
    match run_ps(script).and_then(|s| serde_json::from_str::<Value>(&s).map_err(|e| e.to_string())) {
        Ok(v) => v,
        Err(e) => json!({"ok": false, "error": e}),
    }
}

fn toggle_radio(kind: &str, enable: bool) -> Value {
    let desired = if enable { "On" } else { "Off" };
    let script = format!(
        r#"
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{ $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' }})[0]
$null = [Windows.Devices.Radios.Radio, Windows.System.Devices, ContentType=WindowsRuntime]
$op = [Windows.Devices.Radios.Radio]::GetRadiosAsync()
$radios = $asTask.MakeGenericMethod([System.Collections.Generic.IReadOnlyList[Windows.Devices.Radios.Radio]]).Invoke($null, @($op)).GetAwaiter().GetResult()
$r = $radios | Where-Object {{ $_.Kind -eq '{}' }} | Select-Object -First 1
if (-not $r) {{
    @{{ ok = $false; error = "No {} radio found" }} | ConvertTo-Json -Compress
}} else {{
    $op2 = $r.SetStateAsync([Windows.Devices.Radios.RadioState]::"{}")
    $res = $asTask.MakeGenericMethod([Windows.Devices.Radios.RadioAccessStatus]).Invoke($null, @($op2)).GetAwaiter().GetResult()
    @{{ ok = ($res.ToString() -eq 'Allowed'); kind = "{}"; state = "{}"; status = $res.ToString() }} | ConvertTo-Json -Compress
}}
"#,
        kind, kind, desired, kind, desired
    );
    match run_ps(&script).and_then(|s| serde_json::from_str::<Value>(&s).map_err(|e| e.to_string())) {
        Ok(v) => v,
        Err(e) => json!({"ok": false, "error": e}),
    }
}

fn wifi_status() -> Value {
    let wlan_raw = Command::new("netsh")
        .args(["wlan", "show", "interfaces"])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
        .unwrap_or_default();
    let prof_raw = Command::new("netsh")
        .args(["wlan", "show", "profiles"])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
        .unwrap_or_default();

    let mut state = String::from("disconnected");
    let mut ssid = String::new();
    let mut signal = String::new();
    for line in wlan_raw.lines() {
        let t = line.trim();
        if let Some((k, v)) = t.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if kl == "state" {
                state = val.to_string();
            } else if kl == "ssid" && !val.is_empty() {
                ssid = val.to_string();
            } else if kl == "signal" {
                signal = val.to_string();
            }
        }
    }
    let nets_raw = Command::new("netsh")
        .args(["wlan", "show", "networks", "mode=bssid"])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
        .unwrap_or_default();
    let mut nearby_ssids: Vec<String> = Vec::new();
    for line in nets_raw.lines() {
        let t = line.trim();
        if t.starts_with("SSID ") {
            if let Some((_, val)) = t.split_once(':') {
                let s = val.trim();
                nearby_ssids.push(if s.is_empty() { "<Hidden>".into() } else { s.to_string() });
            }
        }
    }

    let profiles: Vec<String> = prof_raw
        .lines()
        .filter_map(|l| l.split_once("All User Profile").and_then(|(_, r)| r.split_once(':')).map(|(_, n)| n.trim().to_string()))
        .collect();

    let adapters = run_ps("Get-NetAdapter | Where-Object { $_.Status -eq 'Up' } | Select-Object Name, InterfaceDescription, LinkSpeed | ConvertTo-Json -Compress")
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .unwrap_or(json!([]));

    json!({
        "ok": true,
        "wifi_state": state,
        "wifi_ssid": ssid,
        "wifi_signal": signal,
        "nearby_network_count": nearby_ssids.len(),
        "nearby_networks": nearby_ssids,
        "saved_profiles": profiles,
        "active_adapters": adapters,
    })
}

fn hid_status() -> Value {
    let script = r#"
$hid = Get-PnpDevice -Class HIDClass,Keyboard,Mouse,XboxComposite,Ports -Status OK -ErrorAction SilentlyContinue |
    Where-Object { $_.FriendlyName -notmatch '^Microsoft Input Configuration' } |
    Select-Object Class, FriendlyName, InstanceId |
    Select-Object -First 30
@($hid) | ConvertTo-Json -Compress
"#;
    match run_ps(script).and_then(|s| serde_json::from_str::<Value>(&s).map_err(|e| e.to_string())) {
        Ok(arr) => json!({"ok": true, "devices": arr}),
        Err(e) => json!({"ok": false, "error": e}),
    }
}

#[derive(Clone)]
struct WinInfo {
    hwnd: isize,
    title: String,
    exe: String,
    topmost: bool,
}

unsafe extern "system" fn enum_win_cb(hwnd: HWND, lparam: LPARAM) -> BOOL {
    if IsWindowVisible(hwnd) == 0 {
        return 1;
    }
    let mut title_buf = [0u16; 256];
    let n = GetWindowTextW(hwnd, title_buf.as_mut_ptr(), title_buf.len() as i32);
    if n <= 0 {
        return 1;
    }
    let title = String::from_utf16_lossy(&title_buf[..n as usize]).trim().to_string();
    if title.is_empty() || title == "Program Manager" {
        return 1;
    }
    let mut pid: u32 = 0;
    GetWindowThreadProcessId(hwnd, &mut pid);
    let mut exe = String::new();
    if pid != 0 {
        let hp = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if !hp.is_null() {
            let mut pbuf = [0u16; 512];
            let mut plen = pbuf.len() as u32;
            if QueryFullProcessImageNameW(hp, 0, pbuf.as_mut_ptr(), &mut plen) != 0 {
                let full = String::from_utf16_lossy(&pbuf[..plen as usize]);
                if let Some(base) = Path::new(&full).file_name().and_then(|s| s.to_str()) {
                    exe = base.to_string();
                }
            }
            windows_sys::Win32::Foundation::CloseHandle(hp);
        }
    }
    let ex = GetWindowLongW(hwnd, GWL_EXSTYLE) as u32;
    let topmost = (ex & WS_EX_TOPMOST) != 0;
    let list = &mut *(lparam as *mut Vec<WinInfo>);
    list.push(WinInfo {
        hwnd: hwnd as isize,
        title,
        exe,
        topmost,
    });
    1
}

fn enumerate_visible_windows() -> Vec<WinInfo> {
    let mut list: Vec<WinInfo> = Vec::new();
    unsafe {
        EnumWindows(Some(enum_win_cb), &mut list as *mut Vec<WinInfo> as LPARAM);
    }
    list
}

fn find_target_hwnd(target: &str) -> Option<WinInfo> {
    let t = target.trim().to_ascii_lowercase();
    if t.is_empty() || t == "foreground" || t == "active" || t == "current" || t == "this" {
        let fg = unsafe { GetForegroundWindow() };
        if !fg.is_null() {
            let wins = enumerate_visible_windows();
            if let Some(w) = wins.into_iter().find(|w| w.hwnd == fg as isize) {
                return Some(w);
            }
            return Some(WinInfo {
                hwnd: fg as isize,
                title: "Active Window".into(),
                exe: String::new(),
                topmost: false,
            });
        }
    }
    let wins = enumerate_visible_windows();
    wins.into_iter().find(|w| {
        w.title.to_ascii_lowercase().contains(&t) || w.exe.to_ascii_lowercase().contains(&t)
    })
}

fn set_window_opacity(target: &str, percent: u8) -> Value {
    let pct = percent.clamp(15, 100);
    let Some(w) = find_target_hwnd(target) else {
        return json!({"ok": false, "error": format!("No visible window matching '{}'", target)});
    };
    let hwnd = w.hwnd as HWND;
    unsafe {
        let ex = GetWindowLongW(hwnd, GWL_EXSTYLE);
        if pct >= 100 {
            SetLayeredWindowAttributes(hwnd, 0, 255, LWA_ALPHA);
            SetWindowLongW(hwnd, GWL_EXSTYLE, ex & !(WS_EX_LAYERED as i32));
        } else {
            let alpha = ((pct as f32 / 100.0) * 255.0).round() as u8;
            SetWindowLongW(hwnd, GWL_EXSTYLE, ex | (WS_EX_LAYERED as i32));
            SetLayeredWindowAttributes(hwnd, 0, alpha, LWA_ALPHA);
        }
    }
    json!({"ok": true, "window": w.title, "exe": w.exe, "opacity_pct": pct})
}

fn set_system_transparency(enable: bool) -> Value {
    let subkey = to_wide(r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize");
    let val_name = to_wide("EnableTransparency");
    let mut hkey: HKEY = std::ptr::null_mut();
    let status = unsafe { RegOpenKeyExW(HKEY_CURRENT_USER, subkey.as_ptr(), 0, KEY_SET_VALUE, &mut hkey) };
    if status != 0 {
        return json!({"ok": false, "error": format!("RegOpenKeyExW error {}", status)});
    }
    let dword: u32 = if enable { 1 } else { 0 };
    let rc = unsafe {
        RegSetValueExW(
            hkey,
            val_name.as_ptr(),
            0,
            REG_DWORD,
            &dword as *const u32 as *const u8,
            4,
        )
    };
    unsafe { RegCloseKey(hkey) };
    let theme_msg = to_wide("ImmersiveColorSet");
    unsafe {
        PostMessageW(HWND_BROADCAST, WM_SETTINGCHANGE, 0, theme_msg.as_ptr() as LPARAM);
    }
    json!({"ok": rc == 0, "system_transparency": enable})
}

pub fn get_telemetry_snapshot(mimir_running: bool, mic_name: &str, last_backend: &str) -> Value {
    let mut cache = telemetry_lock().lock().unwrap();

    // Update CPU delta via Win32 GetSystemTimes
    let mut ft_idle = windows_sys::Win32::Foundation::FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let mut ft_kernel = windows_sys::Win32::Foundation::FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let mut ft_user = windows_sys::Win32::Foundation::FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    if unsafe { GetSystemTimes(&mut ft_idle, &mut ft_kernel, &mut ft_user) } != 0 {
        let idle = filetime_to_u64(&ft_idle);
        let kernel = filetime_to_u64(&ft_kernel);
        let user = filetime_to_u64(&ft_user);
        if cache.prev_kernel != 0 {
            let d_idle = idle.saturating_sub(cache.prev_idle);
            let d_total = kernel.saturating_sub(cache.prev_kernel) + user.saturating_sub(cache.prev_user);
            if d_total > 0 && d_total >= d_idle {
                cache.last_cpu_pct = (((d_total - d_idle) * 100) / d_total) as i64;
            }
        }
        cache.prev_idle = idle;
        cache.prev_kernel = kernel;
        cache.prev_user = user;
    }

    // Refresh GPU stats asynchronously every 30 seconds so HTTP /status stays cool and never stalls
    let need_gpu = cache
        .last_gpu_fetch
        .map_or(true, |t| t.elapsed() >= Duration::from_secs(30));
    if need_gpu {
        cache.last_gpu_fetch = Some(Instant::now());
        std::thread::spawn(|| {
            if let Ok(out) = Command::new("nvidia-smi")
                .args([
                    "--query-gpu=power.draw,temperature.gpu,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ])
                .creation_flags(CREATE_NO_WINDOW)
                .output()
            {
                if out.status.success() {
                    let s = String::from_utf8_lossy(&out.stdout);
                    let parts: Vec<&str> = s.trim().split(',').map(|x| x.trim()).collect();
                    if parts.len() >= 3 {
                        if let Ok(mut c) = telemetry_lock().lock() {
                            c.gpu_power_w = parts[0].parse().unwrap_or(c.gpu_power_w);
                            c.gpu_temp_c = parts[1].parse().unwrap_or(c.gpu_temp_c);
                            c.gpu_usage = parts[2].parse().unwrap_or(c.gpu_usage);
                        }
                    }
                }
            }
        });
    }

    let mut mem: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    mem.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    let mem_ok = unsafe { GlobalMemoryStatusEx(&mut mem) } != 0;
    let total_gb = if mem_ok { mem.ullTotalPhys as f64 / 1073741824.0 } else { 0.0 };
    let free_gb = if mem_ok { mem.ullAvailPhys as f64 / 1073741824.0 } else { 0.0 };
    let used_gb = (total_gb - free_gb).max(0.0);
    let ram_pct = if mem_ok { mem.dwMemoryLoad } else { 0 };

    let up_sec = unsafe { GetTickCount64() } / 1000;
    let days = up_sec / 86400;
    let hours = (up_sec % 86400) / 3600;
    let mins = (up_sec % 3600) / 60;
    let uptime = if days > 0 {
        format!("{}d {}h {}m", days, hours, mins)
    } else {
        format!("{}h {}m", hours, mins)
    };

    json!({
        "ok": true,
        "online": true,
        "assistant": "Mimir",
        "wake_word": "Hey Mimir",
        "engine": "rust-vosk",
        "host": "Gourav-PC",
        "cpu_usage": cache.last_cpu_pct,
        "ram_usage": ram_pct,
        "ram_used_gb": (used_gb * 100.0).round() / 100.0,
        "ram_free_gb": (free_gb * 100.0).round() / 100.0,
        "ram_total_gb": (total_gb * 100.0).round() / 100.0,
        "gpu_power_w": (cache.gpu_power_w * 10.0).round() / 10.0,
        "gpu_temp_c": (cache.gpu_temp_c * 10.0).round() / 10.0,
        "gpu_usage": cache.gpu_usage,
        "mimir_voice": mimir_running,
        "last_backend": last_backend,
        "mic": mic_name,
        "uptime": uptime,
    })
}

pub fn execute_pc_action(action: &str, target: Option<&str>, value: Option<&str>) -> Value {
    let act = action.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    let tgt = target.unwrap_or("").trim();
    let val = value.unwrap_or("").trim();

    match act.as_str() {
        "list_apps" => {
            let curated = collect_curated_apps();
            let mut names: Vec<String> = curated.keys().cloned().collect();
            if let Ok(out) = run_ps("Get-StartApps | Select-Object -ExpandProperty Name") {
                for line in out.lines().take(50) {
                    let s = line.trim();
                    if !s.is_empty() && !s.to_ascii_lowercase().contains("uninstall") {
                        names.push(s.to_string());
                    }
                }
            }
            names.truncate(65);
            json!({"ok": true, "apps_and_games": names})
        }
        "open_app" => {
            if tgt.is_empty() {
                return json!({"ok": false, "error": "Specify which app or game to open."});
            }
            let norm = tgt.to_ascii_lowercase();
            let curated = collect_curated_apps();

            let is_resume = val == "resume" || val == "play";
            if norm == "spotify" && is_resume {
                std::thread::spawn(|| {
                    std::thread::sleep(Duration::from_millis(1800));
                    tap_vk(VK_MEDIA_PLAY_PAUSE, 1);
                });
            }

            let app_arg = if !val.is_empty() && (val.starts_with("http") || val.contains('.')) && !is_resume {
                Some(val)
            } else {
                None
            };

            if let Some((exe, default_args)) = curated.get(&norm) {
                let args_to_pass = app_arg.or(default_args.as_deref());
                return match shell_open(exe, args_to_pass) {
                    Ok(()) => json!({"ok": true, "action": "open_app", "launched": tgt}),
                    Err(e) => json!({"ok": false, "error": e}),
                };
            }
            if let Some((name, (exe, default_args))) = curated.iter().find(|(k, _)| k.contains(&norm)) {
                let args_to_pass = app_arg.or(default_args.as_deref());
                return match shell_open(exe, args_to_pass) {
                    Ok(()) => json!({"ok": true, "action": "open_app", "launched": name}),
                    Err(e) => json!({"ok": false, "error": e}),
                };
            }
            if let Some((name, appid)) = find_start_app(tgt) {
                return match launch_start_appid(&appid) {
                    Ok(()) => json!({"ok": true, "action": "open_app", "launched": name}),
                    Err(e) => json!({"ok": false, "error": e}),
                };
            }
            if tgt.contains('.') || tgt.starts_with("http") {
                let mut url = tgt.to_string();
                if !url.starts_with("http://") && !url.starts_with("https://") {
                    url = format!("https://{}", url);
                }
                return match open_url_in_brave(&url) {
                    Ok(()) => json!({"ok": true, "action": "open_url", "url": url}),
                    Err(e) => json!({"ok": false, "error": e}),
                };
            }
            json!({"ok": false, "error": format!("No installed game or app matching '{}' found.", tgt)})
        }
        "close_app" => {
            // Strictly non-game utility allowlist (User rule: NEVER close games!)
            let norm = tgt.to_ascii_lowercase().replace(['-', ' '], "_");
            let img = match norm.as_str() {
                "brave" | "browser" => Some("brave.exe"),
                "chrome" | "google_chrome" => Some("chrome.exe"),
                "discord" => Some("Discord.exe"),
                "spotify" => Some("Spotify.exe"),
                "vlc" => Some("vlc.exe"),
                "notepad" => Some("notepad.exe"),
                "calculator" | "calc" => Some("CalculatorApp.exe"),
                "paint" => Some("mspaint.exe"),
                _ => None,
            };
            let Some(proc_name) = img else {
                return json!({
                    "ok": false,
                    "error": format!("Refused closing '{}': closing games and protected processes is not allowed.", tgt)
                });
            };
            match Command::new("taskkill")
                .args(["/IM", proc_name, "/F"])
                .creation_flags(CREATE_NO_WINDOW)
                .output()
            {
                Ok(o) if o.status.success() => json!({"ok": true, "closed": proc_name}),
                Ok(o) => json!({"ok": false, "error": String::from_utf8_lossy(&o.stderr).trim().to_string()}),
                Err(e) => json!({"ok": false, "error": e.to_string()}),
            }
        }
        "open_url" => {
            let mut url = tgt.to_string();
            if !url.starts_with("http://") && !url.starts_with("https://") {
                url = format!("https://{}", url);
            }
            let res = open_url_in_brave(&url);
            if val == "play" || val == "resume" {
                std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(2500));
                    tap_vk(VK_MEDIA_PLAY_PAUSE, 1);
                });
            }
            match res {
                Ok(()) => json!({"ok": true, "action": "open_url", "url": url}),
                Err(e) => json!({"ok": false, "error": e}),
            }
        }
        "web_search" | "google_search" => {
            if tgt.is_empty() {
                return json!({"ok": false, "error": "Empty search query."});
            }
            let url = format!("https://www.google.com/search?q={}", url_encode(tgt));
            match open_url_in_brave(&url) {
                Ok(()) => json!({"ok": true, "action": "web_search", "query": tgt}),
                Err(e) => json!({"ok": false, "error": e}),
            }
        }
        "youtube_search" => {
            if tgt.is_empty() {
                return json!({"ok": false, "error": "Empty YouTube query."});
            }
            let url = format!("https://www.youtube.com/results?search_query={}", url_encode(tgt));
            let res = open_url_in_brave(&url);
            if val == "play" || val == "resume" {
                std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(2500));
                    tap_vk(VK_MEDIA_PLAY_PAUSE, 1);
                });
            }
            match res {
                Ok(()) => json!({"ok": true, "action": "youtube_search", "query": tgt, "url": url}),
                Err(e) => json!({"ok": false, "error": e}),
            }
        }
        "youtube_play" => {
            if tgt.is_empty() {
                return json!({"ok": false, "error": "Empty YouTube song or video query."});
            }
            let (url, direct_watch) = resolve_youtube_top_video_url(tgt);
            let res = if cfg!(test) { Ok(()) } else { open_url_in_brave(&url) };
            match res {
                Ok(()) => json!({"ok": true, "action": "youtube_play", "query": tgt, "url": url, "direct_watch": direct_watch}),
                Err(e) => json!({"ok": false, "error": e}),
            }
        }
        "spotify_play" => {
            if tgt.is_empty() {
                return json!({"ok": false, "error": "Empty Spotify song query."});
            }
            spawn_spotify_search_and_play(tgt.to_string());
            json!({"ok": true, "action": "spotify_play", "query": tgt})
        }
        "audio_status" | "list_audio_devices" => audio_status(),
        "set_audio_device" | "switch_audio_device" => {
            let dev = if !tgt.is_empty() { tgt } else { val };
            set_audio_device(dev)
        }
        "set_volume" => {
            let num_str = if !val.is_empty() { val } else { tgt };
            let pct: i32 = num_str.trim_end_matches('%').trim().parse().unwrap_or(-1);
            if !(0..=100).contains(&pct) {
                return json!({"ok": false, "error": "Specify volume percentage from 0 to 100."});
            }
            set_volume_pct(pct)
        }
        "volume_mute" | "mute" | "unmute" => {
            tap_vk(VK_VOLUME_MUTE, 1);
            json!({"ok": true, "action": "volume_mute"})
        }
        "volume_up" => {
            let steps: usize = if !val.is_empty() { val } else { tgt }.parse().unwrap_or(5).clamp(1, 15);
            tap_vk(VK_VOLUME_UP, steps);
            json!({"ok": true, "action": "volume_up", "steps": steps})
        }
        "volume_down" => {
            let steps: usize = if !val.is_empty() { val } else { tgt }.parse().unwrap_or(5).clamp(1, 15);
            tap_vk(VK_VOLUME_DOWN, steps);
            json!({"ok": true, "action": "volume_down", "steps": steps})
        }
        "media_play_pause" | "play_pause" => {
            tap_vk(VK_MEDIA_PLAY_PAUSE, 1);
            json!({"ok": true, "action": "media_play_pause"})
        }
        "media_next" | "next_track" => {
            tap_vk(VK_MEDIA_NEXT_TRACK, 1);
            json!({"ok": true, "action": "media_next"})
        }
        "media_prev" | "previous_track" => {
            tap_vk(VK_MEDIA_PREV_TRACK, 1);
            json!({"ok": true, "action": "media_prev"})
        }
        "media_stop" => {
            tap_vk(VK_MEDIA_STOP, 1);
            json!({"ok": true, "action": "media_stop"})
        }
        "bluetooth_status" => bluetooth_status(),
        "bluetooth_on" | "bluetooth_enable" => toggle_radio("Bluetooth", true),
        "bluetooth_off" | "bluetooth_disable" => toggle_radio("Bluetooth", false),
        "wifi_status" => wifi_status(),
        "wifi_on" | "wifi_enable" => toggle_radio("WiFi", true),
        "wifi_off" | "wifi_disable" => toggle_radio("WiFi", false),
        "wifi_connect" => {
            let ssid = if !tgt.is_empty() { tgt } else { val };
            if ssid.is_empty() {
                return json!({"ok": false, "error": "Specify saved Wi-Fi SSID."});
            }
            match Command::new("netsh")
                .args(["wlan", "connect", &format!("name={}", ssid)])
                .creation_flags(CREATE_NO_WINDOW)
                .output()
            {
                Ok(o) => json!({"ok": o.status.success(), "output": String::from_utf8_lossy(&o.stdout).trim()}),
                Err(e) => json!({"ok": false, "error": e.to_string()}),
            }
        }
        "wifi_disconnect" => {
            match Command::new("netsh")
                .args(["wlan", "disconnect"])
                .creation_flags(CREATE_NO_WINDOW)
                .output()
            {
                Ok(o) => json!({"ok": o.status.success(), "output": String::from_utf8_lossy(&o.stdout).trim()}),
                Err(e) => json!({"ok": false, "error": e.to_string()}),
            }
        }
        "hid_status" | "usb_devices" => hid_status(),
        "list_windows" => {
            let list: Vec<Value> = enumerate_visible_windows()
                .into_iter()
                .take(25)
                .map(|w| json!({"title": w.title, "exe": w.exe, "topmost": w.topmost}))
                .collect();
            json!({"ok": true, "windows": list})
        }
        "set_window_transparency" => {
            let pct: u8 = if !val.is_empty() { val } else { "75" }
                .trim_end_matches('%')
                .trim()
                .parse()
                .unwrap_or(75);
            set_window_opacity(if tgt.is_empty() { "foreground" } else { tgt }, pct)
        }
        "system_transparency" => {
            let on = !matches!(val.to_ascii_lowercase().as_str(), "off" | "false" | "0" | "disable");
            set_system_transparency(on)
        }
        "pin_window" | "always_on_top" => {
            let Some(w) = find_target_hwnd(tgt) else {
                return json!({"ok": false, "error": format!("No window matching '{}'", tgt)});
            };
            let enable = !matches!(val.to_ascii_lowercase().as_str(), "off" | "false" | "0" | "unpin");
            unsafe {
                SetWindowPos(
                    w.hwnd as HWND,
                    if enable { HWND_TOPMOST } else { HWND_NOTOPMOST },
                    0, 0, 0, 0,
                    SWP_NOMOVE | SWP_NOSIZE,
                );
            }
            json!({"ok": true, "window": w.title, "always_on_top": enable})
        }
        "focus_window" => {
            let Some(w) = find_target_hwnd(tgt) else {
                return json!({"ok": false, "error": format!("No window matching '{}'", tgt)});
            };
            unsafe {
                ShowWindow(w.hwnd as HWND, SW_RESTORE);
                SetForegroundWindow(w.hwnd as HWND);
            }
            json!({"ok": true, "focused": w.title})
        }
        "minimize_window" => {
            let Some(w) = find_target_hwnd(tgt) else {
                return json!({"ok": false, "error": format!("No window matching '{}'", tgt)});
            };
            unsafe { ShowWindow(w.hwnd as HWND, SW_MINIMIZE) };
            json!({"ok": true, "minimized": w.title})
        }
        "maximize_window" => {
            let Some(w) = find_target_hwnd(tgt) else {
                return json!({"ok": false, "error": format!("No window matching '{}'", tgt)});
            };
            unsafe { ShowWindow(w.hwnd as HWND, SW_MAXIMIZE) };
            json!({"ok": true, "maximized": w.title})
        }
        "show_desktop" | "minimize_all" => {
            tap_win_combo(b'D');
            json!({"ok": true, "action": "show_desktop"})
        }
        "lock_screen" | "lock_pc" | "lock" => {
            let ok = unsafe { LockWorkStation() } != 0;
            json!({"ok": ok, "action": "lock_screen"})
        }
        "screen_off" | "monitor_off" | "display_off" => {
            unsafe {
                PostMessageW(HWND_BROADCAST, WM_SYSCOMMAND, SC_MONITORPOWER as usize, 2);
            }
            json!({"ok": true, "action": "screen_off"})
        }
        "shutdown" => {
            let _ = Command::new("shutdown.exe")
                .args(["/s", "/t", "30", "/c", "Mimir scheduled PC shutdown in 30 seconds."])
                .creation_flags(CREATE_NO_WINDOW)
                .spawn();
            json!({"ok": true, "action": "shutdown", "delay_seconds": 30})
        }
        "restart" => {
            let _ = Command::new("shutdown.exe")
                .args(["/r", "/t", "30", "/c", "Mimir scheduled PC restart in 30 seconds."])
                .creation_flags(CREATE_NO_WINDOW)
                .spawn();
            json!({"ok": true, "action": "restart", "delay_seconds": 30})
        }
        "cancel_shutdown" | "abort_shutdown" => {
            let ok = Command::new("shutdown.exe")
                .args(["/a"])
                .creation_flags(CREATE_NO_WINDOW)
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            json!({"ok": ok, "action": "cancel_shutdown"})
        }
        "pc_stats" | "system_stats" => {
            let mut base = get_telemetry_snapshot(true, "", "");
            if let Ok(disks_json) = run_ps("Get-PSDrive -PSProvider FileSystem | Where-Object { $_.Used -ne $null } | Select-Object Name, @{n='free_gb';e={[math]::Round($_.Free/1GB,1)}}, @{n='used_gb';e={[math]::Round($_.Used/1GB,1)}} | ConvertTo-Json -Compress") {
                if let Ok(dv) = serde_json::from_str::<Value>(&disks_json) {
                    base["disks"] = dv;
                }
            }
            base
        }
        "create_restore_point" | "make_restore_point" | "restore_point" => {
            create_windows_restore_point()
        }
        _ => json!({"ok": false, "error": format!("Unsupported pc_control action '{}'", action)}),
    }
}

pub fn create_windows_restore_point() -> Value {
    let ts_full = crate::ha::HaClient::now_ist_string();
    let desc = if let Some(rest) = tgt_override_clean(&ts_full) {
        format!("Reminder {}", rest)
    } else {
        format!("Reminder {}", ts_full)
    };
    let tmp = std::env::temp_dir();
    let script_path = tmp.join("mimir_create_restore.ps1");
    let status_path = tmp.join("mimir_create_restore_status.txt");
    let _ = std::fs::remove_file(&status_path);

    let safe_desc = desc.replace('\'', "''");
    let safe_status = status_path.to_string_lossy().replace('\'', "''");
    let script = format!(
        "$ErrorActionPreference = 'Stop'\ntry {{\n  Enable-ComputerRestore -Drive 'C:\\' -ErrorAction SilentlyContinue\n  Checkpoint-Computer -Description '{d}' -RestorePointType 'MODIFY_SETTINGS'\n  Set-Content -Path '{s}' -Value 'OK'\n}} catch {{\n  Set-Content -Path '{s}' -Value ('ERR: ' + $_.Exception.Message)\n}}\n",
        d = safe_desc,
        s = safe_status
    );
    if let Err(e) = std::fs::write(&script_path, &script) {
        return json!({"ok": false, "error": e.to_string()});
    }

    let is_admin = run_ps("([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)")
        .map(|s| s.trim().eq_ignore_ascii_case("True"))
        .unwrap_or(false);

    let run_res = if is_admin {
        Command::new("powershell")
            .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File", &script_path.to_string_lossy()])
            .creation_flags(CREATE_NO_WINDOW)
            .status()
            .map(|s| s.success())
            .map_err(|e| e.to_string())
    } else {
        let elev_cmd = format!(
            "Start-Process powershell -Verb RunAs -Wait -WindowStyle Hidden -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File \"{}\"'",
            script_path.to_string_lossy().replace('\'', "''")
        );
        run_ps(&elev_cmd).map(|_| true)
    };

    if let Err(e) = run_res {
        return json!({"ok": false, "description": desc, "error": format!("Administrator approval needed to create restore point: {}", e)});
    }
    let st = std::fs::read_to_string(&status_path).unwrap_or_default();
    let trimmed = st.trim();
    if trimmed == "OK" {
        json!({"ok": true, "action": "create_restore_point", "description": desc})
    } else {
        json!({
            "ok": false,
            "description": desc,
            "error": if trimmed.is_empty() { "Restore point creation did not complete or was cancelled." } else { trimmed }
        })
    }
}

fn tgt_override_clean(ts: &str) -> Option<String> {
    let s = ts.replace(':', "-").trim().to_string();
    if s.is_empty() { None } else { Some(s) }
}

pub fn open_brave_timer(base_dir: &Path, secs: u64, label: &str) {
    let html = base_dir.join("timer_ui.html");
    let url = if html.exists() {
        let p_str = html.to_string_lossy().replace('\\', "/");
        format!("file:///{}?secs={}&label={}", p_str, secs, url_encode(label))
    } else {
        format!("https://www.google.com/search?q=timer+{}+seconds", secs)
    };
    let _ = execute_pc_action("open_url", Some(&url), None);
}

fn clean_conversational_phrase(norm: &str) -> String {
    let mut cur = crate::brain::strip_wake_prefix(norm).to_ascii_lowercase();
    for _ in 0..3 {
        let prev_len = cur.len();
        cur = crate::brain::strip_wake_prefix(&cur).to_ascii_lowercase();
        let mut clean = cur.trim();
        for prefix in [
            "can you please ",
            "could you please ",
            "would you please ",
            "can you ",
            "could you ",
            "would you ",
            "will you ",
            "please ",
            "hey mimir please ",
            "hey mimir ",
            "mimir please ",
            "mimir ",
            "you can ",
            "i want you to ",
            "go ahead and ",
        ] {
            if let Some(rest) = clean.strip_prefix(prefix) {
                clean = rest.trim();
            }
        }
        for suffix in [
            " please",
            " for me",
            " there",
            " on my pc",
            " right now",
            " now",
        ] {
            if let Some(rest) = clean.strip_suffix(suffix) {
                clean = rest.trim();
            }
        }
        cur = clean.to_string();
        if cur.len() == prev_len {
            break;
        }
    }
    cur
}

fn normalize_song_query(raw: &str) -> &str {
    let mut q = raw.trim();
    for lead in ["the song ", "song ", "the track ", "track ", "some "] {
        if let Some(rest) = q.strip_prefix(lead) {
            let trimmed = rest.trim();
            if !trimmed.is_empty() {
                q = trimmed;
                break;
            }
        }
    }
    q
}

fn is_generic_resume_media_query(q: &str) -> bool {
    matches!(
        q.trim(),
        "" | "music"
            | "song"
            | "songs"
            | "some music"
            | "my music"
            | "a song"
            | "track"
            | "tracks"
            | "playback"
            | "audio"
            | "it"
            | "this"
            | "that"
            | "again"
            | "resume"
            | "playing"
            | "spotify"
    )
}

enum BrowserIntent {
    OpenUrl { url: String, reply: String },
    YoutubePlay { query: String, reply: String },
}

fn extract_browser_intent(norm: &str) -> Option<BrowserIntent> {
    let clean_owned = clean_conversational_phrase(norm);
    let clean = clean_owned.as_str();

    let is_yt = clean.contains("youtube") || clean.contains("youtube.com");

    // 1. YouTube Music / Personalized Music Section
    if is_yt {
        let is_personalized_music = clean.contains("some music")
            || clean.contains("personalized music")
            || clean.contains("personalized")
            || clean.contains("music section")
            || clean.contains("my music")
            || clean == "open youtube music"
            || clean == "play music on youtube"
            || clean == "open youtube and play music"
            || clean == "open youtube and play some music"
            || clean.starts_with("open youtube and play some music")
            || clean.starts_with("open youtube and play music from the music section")
            || clean.starts_with("play some music on youtube")
            || clean.starts_with("play music on youtube");

        if is_personalized_music {
            return Some(BrowserIntent::OpenUrl {
                url: "https://music.youtube.com".to_string(),
                reply: "Opening YouTube Music and starting your personalized music section now.".to_string(),
            });
        }
    }

    // 2. YouTube Search or Direct Video/Song Play
    let mut yt_query = None;
    let mut is_play_action = false;

    if clean.starts_with("open youtube and search for ") {
        yt_query = Some(clean["open youtube and search for ".len()..].trim());
    } else if clean.starts_with("open youtube and search a video for ") {
        yt_query = Some(clean["open youtube and search a video for ".len()..].trim());
    } else if clean.starts_with("open youtube and search video for ") {
        yt_query = Some(clean["open youtube and search video for ".len()..].trim());
    } else if clean.starts_with("open youtube and search a video of ") {
        yt_query = Some(clean["open youtube and search a video of ".len()..].trim());
    } else if clean.starts_with("open youtube and search ") {
        yt_query = Some(clean["open youtube and search ".len()..].trim());
    } else if clean.starts_with("search a video for ") {
        let q = clean["search a video for ".len()..].trim();
        yt_query = Some(q.strip_suffix(" on youtube").unwrap_or(q).trim());
    } else if clean.starts_with("search a video of ") {
        let q = clean["search a video of ".len()..].trim();
        yt_query = Some(q.strip_suffix(" on youtube").unwrap_or(q).trim());
    } else if clean.starts_with("search video for ") {
        let q = clean["search video for ".len()..].trim();
        yt_query = Some(q.strip_suffix(" on youtube").unwrap_or(q).trim());
    } else if clean.starts_with("search youtube for ") {
        yt_query = Some(clean["search youtube for ".len()..].trim());
    } else if clean.starts_with("search on youtube for ") {
        yt_query = Some(clean["search on youtube for ".len()..].trim());
    } else if clean.starts_with("search for ") && clean.ends_with(" on youtube") {
        let q = &clean["search for ".len()..clean.len() - " on youtube".len()];
        yt_query = Some(q.trim());
    } else if clean.starts_with("search ") && clean.ends_with(" on youtube") {
        let q = &clean["search ".len()..clean.len() - " on youtube".len()];
        yt_query = Some(q.trim());
    } else if let Some(rest) = clean.strip_prefix("play ") {
        for pat in [" on youtube", " in youtube", " from youtube"] {
            if let Some(q) = rest.strip_suffix(pat) {
                is_play_action = true;
                yt_query = Some(normalize_song_query(q));
                break;
            }
        }
    } else if let Some(q) = clean.strip_prefix("open youtube and play ") {
        let q = normalize_song_query(q);
        if q != "music" && q != "some music" && q != "my music" {
            is_play_action = true;
            yt_query = Some(q);
        }
    } else if let Some(q) = clean.strip_prefix("on youtube play ").or_else(|| clean.strip_prefix("youtube play ")) {
        let q = normalize_song_query(q);
        if !q.is_empty() && q != "music" && q != "some music" {
            is_play_action = true;
            yt_query = Some(q);
        }
    }

    if let Some(q) = yt_query {
        let trimmed_q = q.trim();
        if trimmed_q.is_empty() || trimmed_q == "this" {
            return Some(BrowserIntent::OpenUrl {
                url: "https://www.youtube.com".to_string(),
                reply: "Opening YouTube for your search now.".to_string(),
            });
        }
        if is_play_action {
            return Some(BrowserIntent::YoutubePlay {
                query: trimmed_q.to_string(),
                reply: format!("Playing {} on YouTube now.", trimmed_q),
            });
        }
        let url = format!("https://www.youtube.com/results?search_query={}", url_encode(trimmed_q));
        return Some(BrowserIntent::OpenUrl {
            url,
            reply: format!("Searching YouTube for {} now.", trimmed_q),
        });
    }

    // 3. Google Web Search
    if clean.starts_with("search google for ") {
        let q = clean["search google for ".len()..].trim();
        if !q.is_empty() {
            let url = format!("https://www.google.com/search?q={}", url_encode(q));
            return Some(BrowserIntent::OpenUrl {
                url,
                reply: format!("Searching Google for {} now.", q),
            });
        }
    } else if clean.starts_with("google ") {
        let q = clean["google ".len()..].trim();
        if !q.is_empty() && q != "chrome" {
            let url = format!("https://www.google.com/search?q={}", url_encode(q));
            return Some(BrowserIntent::OpenUrl {
                url,
                reply: format!("Searching Google for {} now.", q),
            });
        }
    }

    None
}

fn extract_spotify_song_query(clean: &str) -> Option<String> {
    let explicit_prefix = clean
        .strip_prefix("open spotify and play ")
        .or_else(|| clean.strip_prefix("launch spotify and play "))
        .or_else(|| clean.strip_prefix("start spotify and play "))
        .or_else(|| clean.strip_prefix("on spotify play "))
        .or_else(|| clean.strip_prefix("spotify play "));
    let candidate = if let Some(q) = explicit_prefix {
        normalize_song_query(q)
    } else {
        let rest = clean
            .strip_prefix("play ")
            .or_else(|| clean.find(" play ").map(|i| clean[i + 6..].trim()))?;
        let mut found = None;
        for pat in [" on spotify", " in spotify", " from spotify"] {
            if let Some(q) = rest.strip_suffix(pat) {
                found = Some(normalize_song_query(q));
                break;
            }
        }
        found?
    };

    if is_generic_resume_media_query(candidate) {
        None
    } else {
        Some(candidate.to_string())
    }
}

pub fn detect_pc_intent(text: &str) -> Option<String> {
    let lower = text.to_ascii_lowercase();
    let spaced: String = lower
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c.is_whitespace() || c == '.' || c == '/' || c == ':' || c == '%' {
                c
            } else {
                ' '
            }
        })
        .collect();
    let words: Vec<String> = spaced
        .split_whitespace()
        .map(|w| {
            w.trim_matches(['.', '/', ':']).to_string()
        })
        .filter(|w| !w.is_empty())
        .collect();
    let norm = words.join(" ");
    if norm.is_empty() {
        return None;
    }

    let padded = format!(" {} ", norm);

    // Phone-targeted requests route to NectarLink / Phone handler rather than PC
    if padded.contains(" on my phone ")
        || padded.contains(" on the phone ")
        || padded.contains(" on phone ")
        || padded.contains(" my phone ")
        || padded.contains(" mobile ")
    {
        return None;
    }

    let clean_phrase = clean_conversational_phrase(&norm);

    // 1. Compound: Spotify Play a Specific Song OR Open Spotify & Resume
    if padded.contains(" spotify ") && (padded.contains(" resume ") || padded.contains(" play ") || padded.contains(" playing ")) {
        if let Some(song) = extract_spotify_song_query(&clean_phrase) {
            let _ = execute_pc_action("spotify_play", Some(&song), None);
            return Some(format!("Playing {} on Spotify now.", song));
        }
        let _ = execute_pc_action("open_app", Some("spotify"), Some("resume"));
        return Some("Spotify is launching now and resuming playback.".to_string());
    }

    // 2. YouTube Direct Play, YouTube Search, YouTube Personalized Music & Web Search
    if let Some(intent) = extract_browser_intent(&norm) {
        match intent {
            BrowserIntent::OpenUrl { url, reply } => {
                let is_music = url.contains("music.youtube.com");
                let val_arg = if is_music { Some("play") } else { None };
                if !cfg!(test) {
                    let _ = execute_pc_action("open_url", Some(&url), val_arg);
                }
                return Some(reply);
            }
            BrowserIntent::YoutubePlay { query, reply } => {
                let _ = execute_pc_action("youtube_play", Some(&query), None);
                return Some(reply);
            }
        }
    }

    // 2. Open Brave / Default Browser / YouTube / Apps / Sites
    // e.g. "open brave", "you can open my default browser and open youtube.com there", "open youtube"
    if padded.contains(" open ") || padded.contains(" launch ") || padded.contains(" start ") {
        if padded.contains(" youtube ") || padded.contains(" youtube.com ") {
            let _ = execute_pc_action("open_app", Some("brave"), Some("https://www.youtube.com"));
            return Some("Opening YouTube in your default browser now.".to_string());
        }
        if padded.contains(" brave ") {
            let _ = execute_pc_action("open_app", Some("brave"), None);
            return Some("Opening Brave on your PC.".to_string());
        }
        if padded.contains(" default browser ") || padded.contains(" my browser ") || padded.contains(" the browser ") || padded.contains(" browser ") {
            let _ = execute_pc_action("open_app", Some("brave"), None);
            return Some("Opening your default browser now.".to_string());
        }
        if padded.contains(" spotify ") {
            let _ = execute_pc_action("open_app", Some("spotify"), None);
            return Some("Opening Spotify on your PC.".to_string());
        }
        if padded.contains(" discord ") {
            let _ = execute_pc_action("open_app", Some("discord"), None);
            return Some("Opening Discord on your PC.".to_string());
        }
        if padded.contains(" valorant ") {
            let _ = execute_pc_action("open_app", Some("valorant"), None);
            return Some("Launching Valorant on your PC.".to_string());
        }
        if padded.contains(" steam ") {
            let _ = execute_pc_action("open_app", Some("steam"), None);
            return Some("Opening Steam on your PC.".to_string());
        }
        if padded.contains(" chrome ") {
            let _ = execute_pc_action("open_app", Some("chrome"), None);
            return Some("Opening Chrome on your PC.".to_string());
        }
        if padded.contains(" code ") || padded.contains(" vscode ") || padded.contains(" vs code ") {
            let _ = execute_pc_action("open_app", Some("vscode"), None);
            return Some("Opening VS Code on your PC.".to_string());
        }
        if padded.contains(" terminal ") {
            let _ = execute_pc_action("open_app", Some("terminal"), None);
            return Some("Opening Terminal on your PC.".to_string());
        }
        if padded.contains(" calculator ") || padded.contains(" calc ") {
            let _ = execute_pc_action("open_app", Some("calculator"), None);
            return Some("Opening Calculator on your PC.".to_string());
        }
        if padded.contains(" notepad ") {
            let _ = execute_pc_action("open_app", Some("notepad"), None);
            return Some("Opening Notepad on your PC.".to_string());
        }
        if padded.contains(" vlc ") {
            let _ = execute_pc_action("open_app", Some("vlc"), None);
            return Some("Opening VLC on your PC.".to_string());
        }
        if padded.contains(" settings ") {
            let _ = execute_pc_action("open_app", Some("settings"), None);
            return Some("Opening Settings on your PC.".to_string());
        }
        for word in norm.split_whitespace() {
            if word.ends_with(".com") || word.ends_with(".org") || word.ends_with(".net") || word.ends_with(".io") {
                let _ = execute_pc_action("open_url", Some(word), None);
                return Some(format!("Opening {} in your browser now.", word));
            }
        }
    }

    // 3. Default Music Player = Spotify when a song is requested without naming a platform
    // (e.g. "Play Starboy", "Can you play Blinding Lights?"), while preserving games & generic "play music" resume
    if let Some(raw_play) = clean_phrase.strip_prefix("play ") {
        let song_q = normalize_song_query(raw_play);
        let q_pad = format!(" {} ", song_q);
        let non_spotify_target = q_pad.contains(" youtube ")
            || q_pad.contains(" tv ")
            || q_pad.contains(" brave ")
            || q_pad.contains(" chrome ")
            || q_pad.contains(" browser ")
            || q_pad.contains(" vlc ")
            || q_pad.contains(" speaker ")
            || q_pad.contains(" speakers ")
            || song_q.starts_with("a video ")
            || song_q.starts_with("video ");
        if !is_generic_resume_media_query(song_q) && !non_spotify_target {
            let curated = collect_curated_apps();
            if curated.contains_key(song_q) {
                if !cfg!(test) {
                    let _ = execute_pc_action("open_app", Some(song_q), None);
                }
                return Some(format!("Launching {} on your PC.", song_q));
            }
            let _ = execute_pc_action("spotify_play", Some(song_q), None);
            return Some(format!("Playing {} on Spotify now.", song_q));
        }
    }

    // 4. Media Controls
    // "resume playing", "resume music", "resume playback", "play music", "play song", "unpause"
    if padded.contains(" resume playing ")
        || padded.contains(" resume music ")
        || padded.contains(" resume playback ")
        || padded.contains(" unpause ")
        || padded.contains(" play music ")
        || padded.contains(" play song ")
        || (padded.contains(" resume ") && !padded.contains(" antigravity "))
    {
        let _ = execute_pc_action("media_play_pause", None, None);
        return Some("Resuming playback.".to_string());
    }

    // "pause", "pause music", "stop music", "pause playback"
    if padded.contains(" pause ")
        || padded.contains(" pause music ")
        || padded.contains(" pause song ")
        || padded.contains(" stop music ")
        || padded.contains(" pause playback ")
    {
        let _ = execute_pc_action("media_play_pause", None, None);
        return Some("Pausing playback.".to_string());
    }

    // "next track", "next song", "skip song"
    if padded.contains(" next song ") || padded.contains(" next track ") || padded.contains(" skip song ") || padded.contains(" skip track ") {
        let _ = execute_pc_action("media_next", None, None);
        return Some("Skipping to the next track.".to_string());
    }

    // "previous track", "previous song"
    if padded.contains(" previous song ") || padded.contains(" previous track ") || padded.contains(" prev song ") {
        let _ = execute_pc_action("media_prev", None, None);
        return Some("Playing previous track.".to_string());
    }

    // 4. Volume Controls
    if padded.contains(" mute ") && !padded.contains(" unmute ") {
        let _ = execute_pc_action("volume_mute", None, None);
        return Some("Toggled mute on your PC.".to_string());
    }
    if padded.contains(" unmute ") {
        let _ = execute_pc_action("volume_mute", None, None);
        return Some("Unmuted your PC.".to_string());
    }
    if padded.contains(" volume up ") || padded.contains(" louder ") || padded.contains(" increase volume ") {
        let v = execute_pc_action("volume_up", None, Some("10"));
        let pct = v["volume_pct"].as_i64().unwrap_or(50);
        return Some(format!("Volume increased to {} percent.", pct));
    }
    if padded.contains(" volume down ") || padded.contains(" quieter ") || padded.contains(" decrease volume ") || padded.contains(" lower volume ") {
        let v = execute_pc_action("volume_down", None, Some("10"));
        let pct = v["volume_pct"].as_i64().unwrap_or(40);
        return Some(format!("Volume decreased to {} percent.", pct));
    }
    if padded.contains(" volume ") {
        for word in norm.split_whitespace() {
            let clean_num = word.trim_end_matches('%');
            if let Ok(pct) = clean_num.parse::<i32>() {
                if (0..=100).contains(&pct) {
                    let _ = execute_pc_action("set_volume", Some(&pct.to_string()), None);
                    return Some(format!("Volume set to {} percent.", pct));
                }
            }
        }
    }

    // 5. Lock screen
    if padded.contains(" lock screen ") || padded.contains(" lock my pc ") || padded.contains(" lock the pc ") {
        let _ = execute_pc_action("lock_screen", None, None);
        return Some("Locking your PC screen now.".to_string());
    }

    // 6. Windows Restore Point ("make a restore point", "create a restore point")
    if (padded.contains(" restore point ") || padded.contains(" restorepoint "))
        && (padded.contains(" make ") || padded.contains(" create ") || padded.contains(" take ") || padded.contains(" set "))
        && !padded.contains(" schedule")
        && !padded.contains(" calendar")
        && !padded.contains(" remind")
    {
        let res = execute_pc_action("create_restore_point", None, None);
        if res["ok"].as_bool() == Some(true) {
            let desc = res["description"].as_str().unwrap_or("Reminder");
            return Some(format!("Done, brother — created Windows restore point '{}'.", desc));
        }
        let err = res["error"].as_str().unwrap_or("Failed creating restore point.");
        return Some(format!("I could not create the restore point: {}", err));
    }

    None
}

#[cfg(test)]
mod pc_tests {
    use super::*;

    #[test]
    fn test_detect_pc_intent() {
        assert_eq!(
            detect_pc_intent("Open brave."),
            Some("Opening Brave on your PC.".to_string())
        );
        assert_eq!(
            detect_pc_intent("You can open my default browser and open youtube.com there."),
            Some("Opening YouTube in your default browser now.".to_string())
        );
        assert_eq!(
            detect_pc_intent("Can you open Spotify and resume playing? What do you know?"),
            Some("Spotify is launching now and resuming playback.".to_string())
        );
        assert_eq!(
            detect_pc_intent("Can you increase the volume to 25%?"),
            Some("Volume set to 25 percent.".to_string())
        );
        assert_eq!(
            detect_pc_intent("resume playing"),
            Some("Resuming playback.".to_string())
        );
        assert_eq!(
            detect_pc_intent("open youtube and search for this"),
            Some("Opening YouTube for your search now.".to_string())
        );
        assert_eq!(
            detect_pc_intent("open youtube and search for interstellar theme"),
            Some("Searching YouTube for interstellar theme now.".to_string())
        );
        assert_eq!(
            detect_pc_intent("search a video for quantum computing"),
            Some("Searching YouTube for quantum computing now.".to_string())
        );
        assert_eq!(
            detect_pc_intent("search for cute puppies on youtube"),
            Some("Searching YouTube for cute puppies now.".to_string())
        );
        assert_eq!(
            detect_pc_intent("open youtube and play some music, and it starts playing music from the music section of my youtube"),
            Some("Opening YouTube Music and starting your personalized music section now.".to_string())
        );
        assert_eq!(
            detect_pc_intent("open youtube and play some music"),
            Some("Opening YouTube Music and starting your personalized music section now.".to_string())
        );
        assert_eq!(
            detect_pc_intent("play some music on youtube"),
            Some("Opening YouTube Music and starting your personalized music section now.".to_string())
        );
        assert_eq!(
            detect_pc_intent("play starboy on youtube"),
            Some("Playing starboy on YouTube now.".to_string())
        );
        assert_eq!(
            detect_pc_intent("Play Starboy"),
            Some("Playing starboy on Spotify now.".to_string())
        );
        assert_eq!(
            detect_pc_intent("Can you play Starboy on Spotify?"),
            Some("Playing starboy on Spotify now.".to_string())
        );
        assert_eq!(
            detect_pc_intent("Open Spotify and play Blinding Lights please"),
            Some("Playing blinding lights on Spotify now.".to_string())
        );
        assert_eq!(
            detect_pc_intent("Can you play the song Tum Hi Ho on YouTube?"),
            Some("Playing tum hi ho on YouTube now.".to_string())
        );
        assert_eq!(
            detect_pc_intent("play music"),
            Some("Resuming playback.".to_string())
        );
        assert_eq!(
            detect_pc_intent("Hey Meme, can you play Starboy on Spotify?"),
            Some("Playing starboy on Spotify now.".to_string())
        );
        assert_eq!(
            detect_pc_intent("Hey Mimia, play Starboy."),
            Some("Playing starboy on Spotify now.".to_string())
        );
        assert_eq!(
            detect_pc_intent("Hey, me, me. Hey, me, me. Play Starboy."),
            Some("Playing starboy on Spotify now.".to_string())
        );
        assert_eq!(
            crate::brain::strip_wake_prefix("Hey, me, me. Hey, me, me. Play Starboy."),
            "Play Starboy."
        );
        assert_eq!(
            extract_first_youtube_video_id(
                r#"{"videoRenderer":{"videoId":"xizN47Box_Y","title":{"runs":[{"text":"Starboy"}]}}}"#
            ),
            Some("xizN47Box_Y".to_string())
        );
        let (yt_url, direct_watch) = resolve_youtube_top_video_url_http("starboy");
        println!("Live YouTube top video resolution -> direct_watch={}, url={}", direct_watch, yt_url);
        assert!(
            direct_watch && yt_url.starts_with("https://www.youtube.com/watch?v="),
            "Expected direct YouTube watch URL, got: {}",
            yt_url
        );
    }
}

//! Home Assistant REST client, IST time/date formatting, and background-warmed RAM cache.

use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Default)]
struct HaLiveCache {
    summary: Option<(Instant, String)>,
    forecast: Option<(Instant, String)>,
    cal_range: Option<(Instant, String, String, Vec<(String, Option<String>, String)>)>,
    down_until: Option<Instant>,
}

pub struct HaClient {
    pub url: String,
    pub token: String,
    agent: ureq::Agent,
    cache_path: Option<PathBuf>,
    cache: Arc<Mutex<HaLiveCache>>,
}

impl HaClient {
    pub fn new(url: String, token: String) -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_millis(450))
            .timeout(Duration::from_secs(3))
            .build();
        Self {
            url: url.trim_end_matches('/').to_string(),
            token,
            agent,
            cache_path: None,
            cache: Arc::new(Mutex::new(HaLiveCache::default())),
        }
    }

    pub fn with_cache_dir(mut self, dir: PathBuf) -> Self {
        self.cache_path = Some(dir.join("ha_devices_cache.txt"));
        self
    }

    pub fn start_background_refresh(&self, should_stop: impl Fn() -> bool + Send + 'static) {
        if !self.enabled() {
            return;
        }
        let url = self.url.clone();
        let token = self.token.clone();
        let cache = self.cache.clone();
        let cache_path = self.cache_path.clone();
        let agent = self.agent.clone();
        std::thread::spawn(move || {
            let mut last_cal_refresh = Instant::now() - Duration::from_secs(120);
            while !should_stop() {
                let is_down = cache
                    .lock()
                    .unwrap()
                    .down_until
                    .map_or(false, |u| Instant::now() < u);
                if !is_down {
                    let _ = Self::refresh_summary_live(&agent, &url, &token, &cache, cache_path.as_ref());
                    if last_cal_refresh.elapsed() >= Duration::from_secs(90) {
                        let start_ymd = current_ist_ymd();
                        let end_ymd = add_days_ymd(&start_ymd, 35).unwrap_or_else(|| start_ymd.clone());
                        let evs = Self::fetch_calendar_range_http(&agent, &url, &token, &start_ymd, &end_ymd);
                        if !evs.is_empty() || !should_stop() {
                            cache.lock().unwrap().cal_range =
                                Some((Instant::now(), start_ymd, end_ymd, evs));
                        }
                        last_cal_refresh = Instant::now();
                    }
                }
                for _ in 0..20 {
                    if should_stop() {
                        return;
                    }
                    std::thread::sleep(Duration::from_secs(1));
                }
            }
        });
    }

    fn load_disk_cache(&self) -> String {
        if let Some(ref p) = self.cache_path {
            if let Ok(s) = std::fs::read_to_string(p) {
                if !s.trim().is_empty() {
                    return format!("[Cached Home Assistant snapshot while HP laptop is asleep]\n{}", s);
                }
            }
        }
        String::new()
    }

    pub fn enabled(&self) -> bool {
        !self.url.is_empty() && !self.token.is_empty()
    }

    pub fn now_ist_string() -> String {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64;
        format_ist_datetime(secs, true)
    }

    fn fetch_forecast_cached(
        agent: &ureq::Agent,
        url: &str,
        token: &str,
        cache: &Arc<Mutex<HaLiveCache>>,
    ) -> String {
        if let Some((ts, ref cached)) = cache.lock().unwrap().forecast {
            if ts.elapsed() < Duration::from_secs(900) {
                return cached.clone();
            }
        }
        let body = json!({"entity_id": "weather.home", "type": "daily"});
        let resp = agent
            .post(&format!("{}/api/services/weather/get_forecasts?return_response", url))
            .set("Authorization", &format!("Bearer {}", token))
            .timeout(Duration::from_secs(2))
            .send_json(body);

        if let Ok(r) = resp {
            if let Ok(val) = r.into_json::<Value>() {
                if let Some(arr) = val["service_response"]["weather.home"]["forecast"].as_array() {
                    let mut out = Vec::new();
                    for day in arr.iter().take(5) {
                        let dt_raw = day["datetime"].as_str().unwrap_or("");
                        let d_label = parse_iso_to_ist(dt_raw, false)
                            .unwrap_or_else(|| dt_raw.chars().take(10).collect());
                        out.push(format!(
                            "  * {}: {}, High {} C, Low {} C, Humidity {}%, Precip {} mm",
                            d_label,
                            day["condition"].as_str().unwrap_or("unknown"),
                            fmt_val(&day["temperature"]),
                            fmt_val(&day["templow"]),
                            fmt_val(&day["humidity"]),
                            fmt_val(&day["precipitation"]),
                        ));
                    }
                    let txt = out.join("\n");
                    if !txt.is_empty() {
                        cache.lock().unwrap().forecast = Some((Instant::now(), txt.clone()));
                        return txt;
                    }
                }
            }
        }
        cache
            .lock()
            .unwrap()
            .forecast
            .as_ref()
            .map(|x| x.1.clone())
            .unwrap_or_default()
    }

    fn refresh_summary_live(
        agent: &ureq::Agent,
        url: &str,
        token: &str,
        cache: &Arc<Mutex<HaLiveCache>>,
        cache_path: Option<&PathBuf>,
    ) -> Option<String> {
        let resp = agent
            .get(&format!("{}/api/states", url))
            .set("Authorization", &format!("Bearer {}", token))
            .timeout(Duration::from_secs(2))
            .call();

        let list: Vec<Value> = match resp {
            Ok(r) => {
                cache.lock().unwrap().down_until = None;
                match r.into_json() {
                    Ok(v) => v,
                    Err(_) => return None,
                }
            }
            Err(_) => {
                cache.lock().unwrap().down_until = Some(Instant::now() + Duration::from_secs(45));
                return None;
            }
        };
        if list.is_empty() {
            return Some(String::new());
        }

        let mut map = std::collections::BTreeMap::new();
        for item in &list {
            if let Some(eid) = item["entity_id"].as_str() {
                map.insert(eid.to_string(), item);
            }
        }

        let mut lines = Vec::new();
        let prefixes = [
            "switch.", "fan.", "light.", "media_player.",
            "climate.", "cover.", "lock.", "script.", "camera.", "input_boolean.",
        ];
        let mut dev_lines = Vec::new();
        for (eid, e) in &map {
            if prefixes.iter().any(|p| eid.starts_with(p)) {
                let fn_name = e["attributes"]["friendly_name"].as_str().unwrap_or("");
                let state = e["state"].as_str().unwrap_or("");
                let extra = if let Some(pct) = e["attributes"]["percentage"].as_i64() {
                    format!(", pct={}", pct)
                } else {
                    String::new()
                };
                dev_lines.push(format!("- {} ({}): {}{}", eid, fn_name, state, extra));
            }
        }
        if !dev_lines.is_empty() {
            lines.push(format!("Controllable devices:\n{}", dev_lines.join("\n")));
        }

        if let Some(sun) = map.get("sun.sun") {
            let sa = &sun["attributes"];
            lines.push(format!(
                "Sun: currently {}. Next sunrise: {}. Next sunset: {}.",
                sun["state"].as_str().unwrap_or("unknown"),
                parse_iso_to_ist(sa["next_rising"].as_str().unwrap_or(""), true).unwrap_or_default(),
                parse_iso_to_ist(sa["next_setting"].as_str().unwrap_or(""), true).unwrap_or_default(),
            ));
        }

        if let Some(we) = map.get("weather.home") {
            let wa = &we["attributes"];
            lines.push(format!(
                "Current weather: {}, Temp {} C, Humidity {}%, Wind {} km/h.",
                we["state"].as_str().unwrap_or(""),
                fmt_val(&wa["temperature"]),
                fmt_val(&wa["humidity"]),
                fmt_val(&wa["wind_speed"]),
            ));
            let fc = Self::fetch_forecast_cached(agent, url, token, cache);
            if !fc.is_empty() {
                lines.push(format!("Daily weather forecast:\n{}", fc));
            }
        }

        let wanted = [
            "sensor.laptop_cpu_temperature", "sensor.laptop_fan_status", "sensor.laptop_cpu_usage",
            "sensor.laptop_ram_used_total", "sensor.laptop_disk_usage", "sensor.laptop_uptime",
            "binary_sensor.gourav_pc_online", "sensor.gourav_pc_cpu_usage", "sensor.gourav_pc_gpu_temperature",
            "sensor.gourav_pc_gpu_power", "sensor.gourav_pc_power", "sensor.gourav_pc_ram_used_total",
            "sensor.gourav_pc_cost_monthly", "sensor.home_estimated_power_power", "sensor.home_estimated_power_energy_daily",
            "sensor.hp_laptop_server_power", "sensor.lg_55_tv_power", "sensor.lg_55_tv_cost_monthly",
            "sensor.silent_fan_power", "sensor.silent_fan_cost_monthly", "sensor.home_total_units_daily",
            "sensor.home_total_units_monthly", "sensor.home_projected_units_monthly",
            "sensor.hpsebl_estimated_monthly_bill", "sensor.hpsebl_projected_monthly_bill", "sensor.hpsebl_active_slab_rate",
            "sensor.internet_download_speed", "sensor.internet_upload_speed", "sensor.internet_ping",
            "sensor.gourav_s_phone_battery_level", "sensor.gourav_s_phone_battery_state", "sensor.gourav_s_phone_charger_type",
            "device_tracker.gourav_s_phone", "sensor.kuldeep_s_tv_battery_level", "sensor.kuldeep_s_tv_battery_state",
        ];
        let mut slines = Vec::new();
        for sid in wanted {
            if let Some(se) = map.get(sid) {
                let u = se["attributes"]["unit_of_measurement"].as_str().unwrap_or("");
                let fn_name = se["attributes"]["friendly_name"].as_str().unwrap_or(sid);
                let st = se["state"].as_str().unwrap_or("");
                slines.push(format!("- {}: {} {}", fn_name, st, u).trim().to_string());
            }
        }
        if !slines.is_empty() {
            lines.push(format!("Live Home/Server/PC/Power Sensors:\n{}", slines.join("\n")));
        }

        let summary = lines.join("\n");
        if !summary.is_empty() {
            cache.lock().unwrap().summary = Some((Instant::now(), summary.clone()));
            if let Some(p) = cache_path {
                let _ = std::fs::write(p, &summary);
            }
        }
        Some(summary)
    }

    pub fn get_summary(&mut self) -> String {
        if !self.enabled() {
            return String::new();
        }
        {
            let guard = self.cache.lock().unwrap();
            if let Some(until) = guard.down_until {
                if Instant::now() < until {
                    return self.load_disk_cache();
                }
            }
            if let Some((ts, ref cached)) = guard.summary {
                if ts.elapsed() < Duration::from_secs(180) {
                    return cached.clone();
                }
            }
        }
        Self::refresh_summary_live(
            &self.agent,
            &self.url,
            &self.token,
            &self.cache,
            self.cache_path.as_ref(),
        )
        .unwrap_or_else(|| self.load_disk_cache())
    }

    fn fetch_calendar_range_http(
        agent: &ureq::Agent,
        url: &str,
        token: &str,
        start_ymd: &str,
        end_ymd: &str,
    ) -> Vec<(String, Option<String>, String)> {
        let Ok(r) = agent
            .get(&format!("{}/api/calendars", url))
            .set("Authorization", &format!("Bearer {}", token))
            .timeout(Duration::from_secs(3))
            .call()
        else {
            return Vec::new();
        };
        let Ok(cals) = r.into_json::<Vec<Value>>() else {
            return Vec::new();
        };
        let start = format!("{}T00:00:00%2B05:30", start_ymd);
        let end = format!("{}T23:59:59%2B05:30", end_ymd);
        let mut out = Vec::new();
        for c in cals {
            let Some(eid) = c["entity_id"].as_str() else { continue };
            let cal_url = format!("{}/api/calendars/{}?start={}&end={}", url, eid, start, end);
            if let Ok(er) = agent
                .get(&cal_url)
                .set("Authorization", &format!("Bearer {}", token))
                .timeout(Duration::from_secs(3))
                .call()
            {
                if let Ok(evs) = er.into_json::<Vec<Value>>() {
                    for ev in evs {
                        let summary = ev["summary"].as_str().unwrap_or("").trim().to_string();
                        if summary.is_empty() {
                            continue;
                        }
                        let st = ev["start"]["dateTime"]
                            .as_str()
                            .or_else(|| ev["start"]["date"].as_str())
                            .or_else(|| ev["start"].as_str())
                            .unwrap_or("");
                        if let Some((ev_ymd, tm)) = parse_ha_event_ymd_time_ist(st, start_ymd) {
                            out.push((ev_ymd, tm, summary));
                        }
                    }
                }
            }
        }
        out
    }

    pub fn list_calendar_events_range(
        &self,
        start_ymd: &str,
        end_ymd: &str,
    ) -> Vec<(String, Option<String>, String)> {
        if !self.enabled() {
            return Vec::new();
        }
        {
            let guard = self.cache.lock().unwrap();
            if let Some((ts, ref c_start, ref c_end, ref evs)) = guard.cal_range {
                if ts.elapsed() < Duration::from_secs(120)
                    && c_start.as_str() <= start_ymd
                    && end_ymd <= c_end.as_str()
                {
                    return evs
                        .iter()
                        .filter(|(d, _, _)| d.as_str() >= start_ymd && d.as_str() <= end_ymd)
                        .cloned()
                        .collect();
                }
            }
        }
        let fetch_end = add_days_ymd(start_ymd, 35)
            .filter(|e| e.as_str() >= end_ymd)
            .unwrap_or_else(|| end_ymd.to_string());
        let evs = Self::fetch_calendar_range_http(&self.agent, &self.url, &self.token, start_ymd, &fetch_end);
        let filtered = evs
            .iter()
            .filter(|(d, _, _)| d.as_str() >= start_ymd && d.as_str() <= end_ymd)
            .cloned()
            .collect();
        self.cache.lock().unwrap().cal_range =
            Some((Instant::now(), start_ymd.to_string(), fetch_end, evs));
        filtered
    }

    pub fn create_calendar_event(&self, title: &str, date_ymd: &str, time_hh_mm: Option<(u32, u32)>) -> bool {
        if !self.enabled() {
            return false;
        }
        let Ok(r) = self
            .agent
            .get(&format!("{}/api/calendars", self.url))
            .set("Authorization", &format!("Bearer {}", self.token))
            .timeout(Duration::from_secs(2))
            .call()
        else {
            return false;
        };
        let Ok(cals) = r.into_json::<Vec<Value>>() else {
            return false;
        };
        let Some(eid) = pick_writable_calendar_id(&cals) else {
            return false;
        };
        let payload = if let Some((hh, mm)) = time_hh_mm {
            let (end_ymd, eh, em) = add_minutes_ymd_hm(date_ymd, hh, mm, 30)
                .unwrap_or_else(|| (date_ymd.to_string(), hh, mm));
            json!({
                "entity_id": eid,
                "summary": title,
                "start_date_time": format!("{} {:02}:{:02}:00", date_ymd, hh, mm),
                "end_date_time": format!("{} {:02}:{:02}:00", end_ymd, eh, em),
            })
        } else {
            let end_ymd = add_days_ymd(date_ymd, 1).unwrap_or_else(|| date_ymd.to_string());
            json!({
                "entity_id": eid,
                "summary": title,
                "start_date": date_ymd,
                "end_date": end_ymd,
            })
        };
        let ok = self
            .agent
            .post(&format!("{}/api/services/calendar/create_event", self.url))
            .set("Authorization", &format!("Bearer {}", self.token))
            .timeout(Duration::from_secs(4))
            .send_json(payload)
            .map(|res| res.status() < 300)
            .unwrap_or(false);
        if ok {
            self.cache.lock().unwrap().cal_range = None;
        }
        ok
    }

    pub fn call_service(&self, domain: &str, service: &str, entity_id: &str, data: Option<&Value>) -> Value {
        if !self.enabled() {
            return json!({"ok": false, "error": "HA token missing"});
        }
        let mut payload = serde_json::Map::new();
        payload.insert("entity_id".into(), Value::String(entity_id.to_string()));
        if let Some(Value::Object(obj)) = data {
            for (k, v) in obj {
                payload.insert(k.clone(), v.clone());
            }
        }
        let resp = self
            .agent
            .post(&format!("{}/api/services/{}/{}", self.url, domain, service))
            .set("Authorization", &format!("Bearer {}", self.token))
            .timeout(Duration::from_secs(4))
            .send_json(Value::Object(payload));
        match resp {
            Ok(r) => json!({"ok": r.status() < 300, "status": r.status()}),
            Err(e) => json!({"ok": false, "error": e.to_string()}),
        }
    }
}

fn fmt_val(v: &Value) -> String {
    if let Some(f) = v.as_f64() {
        if (f.fract()).abs() < 1e-6 { format!("{}", f as i64) } else { format!("{:.1}", f) }
    } else if let Some(s) = v.as_str() {
        s.to_string()
    } else {
        "?".to_string()
    }
}

fn parse_iso_to_ist(iso: &str, with_time: bool) -> Option<String> {
    if iso.len() < 19 {
        return None;
    }
    let yr: i64 = iso.get(0..4)?.parse().ok()?;
    let mo: i64 = iso.get(5..7)?.parse().ok()?;
    let da: i64 = iso.get(8..10)?.parse().ok()?;
    let hh: i64 = iso.get(11..13)?.parse().ok()?;
    let mm: i64 = iso.get(14..16)?.parse().ok()?;
    let ss: i64 = iso.get(17..19)?.parse().ok()?;

    // Parse timezone offset (+00:00, Z, +05:30, etc.)
    let rest = &iso[19..];
    let mut tz_off_secs = 0i64;
    if let Some(pos) = rest.find('+').or_else(|| rest.find('-')) {
        let sign = if &rest[pos..pos + 1] == "-" { -1 } else { 1 };
        let tpart = &rest[pos + 1..];
        let oh: i64 = tpart.get(0..2).and_then(|s| s.parse().ok()).unwrap_or(0);
        let om: i64 = tpart.get(3..5).and_then(|s| s.parse().ok()).unwrap_or(0);
        tz_off_secs = sign * (oh * 3600 + om * 60);
    }
    let days = days_from_civil(yr, mo, da);
    let unix_utc = days * 86400 + hh * 3600 + mm * 60 + ss - tz_off_secs;
    Some(format_ist_datetime(unix_utc, with_time))
}

pub fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = y - if m <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

pub fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    (y + if m <= 2 { 1 } else { 0 }, m, d)
}

fn format_ist_datetime(unix_utc: i64, with_time: bool) -> String {
    let ist = unix_utc + 19800; // +05:30 IST
    let days = ist.div_euclid(86400);
    let rem = ist.rem_euclid(86400);
    let (yr, mo, da) = civil_from_days(days);
    let dow_idx = (days + 4).rem_euclid(7) as usize;
    let dows = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
    let mos = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    if !with_time {
        return format!("{} {:02} {}", dows[dow_idx], da, mos[mo as usize]);
    }
    let h24 = rem / 3600;
    let m = (rem % 3600) / 60;
    let ampm = if h24 >= 12 { "PM" } else { "AM" };
    let h12 = match h24 % 12 {
        0 => 12,
        x => x,
    };
    format!("{} {:02} {} {} at {:02}:{:02} {}", dows[dow_idx], da, mos[mo as usize], yr, h12, m, ampm)
}

pub fn format_clock_12h(hh: u32, mm: u32) -> String {
    let ampm = if hh >= 12 { "PM" } else { "AM" };
    let h12 = match hh % 12 {
        0 => 12,
        x => x,
    };
    format!("{}:{:02} {}", h12, mm, ampm)
}

pub fn current_ist_ymd() -> String {
    current_ist_ymd_offset(0)
}

pub fn current_ist_ymd_offset(day_delta: i64) -> String {
    let now_utc = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() as i64;
    let ist = now_utc + 19800;
    let days = ist.div_euclid(86400) + day_delta;
    let (yr, mo, da) = civil_from_days(days);
    format!("{:04}-{:02}-{:02}", yr, mo, da)
}

pub fn next_ist_timestamp_for_hh_mm(hh: u32, mm: u32, tomorrow_forced: bool) -> (i64, u64) {
    let now_utc = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() as i64;
    let ist = now_utc + 19800;
    let mut days = ist.div_euclid(86400);
    let sec_today = ist.rem_euclid(86400);
    let target_sec = (hh as i64) * 3600 + (mm as i64) * 60;
    if tomorrow_forced || target_sec <= sec_today {
        days += 1;
    }
    let target_ist = days * 86400 + target_sec;
    let target_utc = target_ist - 19800;
    let delta_secs = (target_utc - now_utc).max(1) as u64;
    (target_utc, delta_secs)
}

/// Fetches phone battery %, charging state, and charger type from Home Assistant companion sensors.
pub fn fetch_phone_battery_from_env() -> Option<(i64, String, String)> {
    static BAT_AGENT: std::sync::OnceLock<ureq::Agent> = std::sync::OnceLock::new();
    static BAT_CACHE: std::sync::OnceLock<Mutex<Option<(Instant, (i64, String, String))>>> =
        std::sync::OnceLock::new();
    let cache = BAT_CACHE.get_or_init(|| Mutex::new(None));
    if let Some((ts, ref val)) = *cache.lock().unwrap() {
        if ts.elapsed() < Duration::from_secs(8) {
            return Some(val.clone());
        }
    }

    let env_path = PathBuf::from(r"C:\Users\Gourav\Documents\GitHub\Mimir\.env");
    let raw = std::fs::read_to_string(env_path).ok()?;
    let mut url = String::new();
    let mut tok = String::new();
    for line in raw.lines() {
        if let Some((k, v)) = line.trim().split_once('=') {
            if k.trim() == "HA_URL" { url = v.trim().trim_end_matches('/').to_string(); }
            if k.trim() == "HA_TOKEN" { tok = v.trim().to_string(); }
        }
    }
    if url.is_empty() || tok.is_empty() {
        return None;
    }
    let agent = BAT_AGENT.get_or_init(|| {
        ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_millis(450))
            .timeout(Duration::from_millis(900))
            .build()
    });
    let get_state = |eid: &str| -> Option<String> {
        let r = agent
            .get(&format!("{}/api/states/{}", url, eid))
            .set("Authorization", &format!("Bearer {}", tok))
            .call()
            .ok()?;
        let v: Value = r.into_json().ok()?;
        v["state"].as_str().map(|s| s.to_string())
    };
    let lvl = get_state("sensor.gourav_s_phone_battery_level")?.parse::<f64>().ok()?.round() as i64;
    let state = get_state("sensor.gourav_s_phone_battery_state").unwrap_or_else(|| "unknown".into());
    let charger = get_state("sensor.gourav_s_phone_charger_type").unwrap_or_default();
    let res = (lvl, state, charger);
    *cache.lock().unwrap() = Some((Instant::now(), res.clone()));
    Some(res)
}

fn pick_writable_calendar_id(cals: &[Value]) -> Option<&str> {
    let is_readonly_or_system = |eid: &str| {
        let low = eid.to_ascii_lowercase();
        low.contains("birthday")
            || low.contains("holiday")
            || low.contains("working_location")
            || low.contains("contacts")
            || low.contains("tasks")
    };
    cals.iter()
        .filter_map(|c| c["entity_id"].as_str())
        .find(|eid| !is_readonly_or_system(eid))
        .or_else(|| cals.first().and_then(|c| c["entity_id"].as_str()))
}

fn parse_ymd(ymd: &str) -> Option<(i64, i64, i64)> {
    let mut parts = ymd.trim().split('-');
    let y = parts.next()?.parse::<i64>().ok()?;
    let m = parts.next()?.parse::<i64>().ok()?;
    let d = parts.next()?.parse::<i64>().ok()?;
    Some((y, m, d))
}

pub(crate) fn add_days_ymd(ymd: &str, delta_days: i64) -> Option<String> {
    let (y, m, d) = parse_ymd(ymd)?;
    let (ny, nm, nd) = civil_from_days(days_from_civil(y, m, d) + delta_days);
    Some(format!("{:04}-{:02}-{:02}", ny, nm, nd))
}

fn parse_ha_event_ymd_time_ist(st: &str, fallback_ymd: &str) -> Option<(String, Option<String>)> {
    let s = st.trim();
    if s.is_empty() {
        return None;
    }
    let Some(tpos) = s.find('T') else {
        let d = s.get(0..10).unwrap_or(fallback_ymd).to_string();
        return Some((d, None));
    };
    let dpart = &s[..tpos];
    let (y, m, d) = parse_ymd(dpart)?;
    let tp = &s[tpos + 1..];
    let hh = tp.get(0..2).and_then(|x| x.parse::<i64>().ok())?;
    let mm = tp.get(3..5).and_then(|x| x.parse::<i64>().ok())?;
    let rest = tp.get(5..).unwrap_or("");
    let tz_off_mins = if rest.ends_with('Z') {
        Some(0)
    } else if let Some(sign_pos) = rest.find(['+', '-']) {
        let sign = if &rest[sign_pos..sign_pos + 1] == "-" { -1 } else { 1 };
        let tz = &rest[sign_pos + 1..];
        let oh = tz.get(0..2).and_then(|x| x.parse::<i64>().ok());
        let om = tz
            .trim_start_matches(|c: char| c.is_ascii_digit())
            .trim_start_matches(':')
            .get(0..2)
            .and_then(|x| x.parse::<i64>().ok())
            .or_else(|| tz.get(3..5).and_then(|x| x.parse::<i64>().ok()));
        oh.zip(om).map(|(h, m)| sign * (h * 60 + m))
    } else {
        None
    };

    if let Some(off) = tz_off_mins {
        let total_ist_mins = days_from_civil(y, m, d) * 1440 + hh * 60 + mm + (330 - off);
        let (iy, im, id) = civil_from_days(total_ist_mins.div_euclid(1440));
        let rem = total_ist_mins.rem_euclid(1440);
        return Some((
            format!("{:04}-{:02}-{:02}", iy, im, id),
            Some(format_clock_12h((rem / 60) as u32, (rem % 60) as u32)),
        ));
    }
    Some((
        dpart.to_string(),
        Some(format_clock_12h(hh as u32, mm as u32)),
    ))
}

fn add_minutes_ymd_hm(ymd: &str, hh: u32, mm: u32, add_mins: i64) -> Option<(String, u32, u32)> {
    let (y, m, d) = parse_ymd(ymd)?;
    let total_mins = days_from_civil(y, m, d) * 1440 + (hh as i64) * 60 + (mm as i64) + add_mins;
    let new_days = total_mins.div_euclid(1440);
    let rem_mins = total_mins.rem_euclid(1440);
    let (ny, nm, nd) = civil_from_days(new_days);
    Some((
        format!("{:04}-{:02}-{:02}", ny, nm, nd),
        (rem_mins / 60) as u32,
        (rem_mins % 60) as u32,
    ))
}

#[cfg(test)]
fn parse_ha_event_time_ist(st: &str) -> Option<String> {
    let tpos = st.find('T')?;
    let tp = &st[tpos + 1..];
    let hh = tp.get(0..2).and_then(|x| x.parse::<i64>().ok())?;
    let mm = tp.get(3..5).and_then(|x| x.parse::<i64>().ok())?;
    let rest = tp.get(5..).unwrap_or("");
    let tz_off_mins = if rest.ends_with('Z') {
        Some(0)
    } else if let Some(sign_pos) = rest.find(['+', '-']) {
        let sign = if &rest[sign_pos..sign_pos + 1] == "-" { -1 } else { 1 };
        let tz = &rest[sign_pos + 1..];
        let oh = tz.get(0..2).and_then(|x| x.parse::<i64>().ok());
        let om = tz
            .trim_start_matches(|c: char| c.is_ascii_digit())
            .trim_start_matches(':')
            .get(0..2)
            .and_then(|x| x.parse::<i64>().ok())
            .or_else(|| tz.get(3..5).and_then(|x| x.parse::<i64>().ok()));
        oh.zip(om).map(|(h, m)| sign * (h * 60 + m))
    } else {
        None
    };

    if let Some(off) = tz_off_mins {
        let ist_mins = (hh * 60 + mm + (330 - off)).rem_euclid(1440);
        return Some(format_clock_12h((ist_mins / 60) as u32, (ist_mins % 60) as u32));
    }
    Some(format_clock_12h(hh as u32, mm as u32))
}

#[cfg(test)]
mod tests {
    use super::{add_days_ymd, add_minutes_ymd_hm, parse_ha_event_time_ist, pick_writable_calendar_id};
    use serde_json::json;

    #[test]
    fn test_ha_calendar_helpers() {
        let cals = vec![
            json!({"entity_id": "calendar.birthdays", "name": "Birthdays"}),
            json!({"entity_id": "calendar.holidays_in_india", "name": "Holidays in india"}),
            json!({"entity_id": "calendar.parul", "name": "Parul"}),
        ];
        assert_eq!(pick_writable_calendar_id(&cals), Some("calendar.parul"));
        assert_eq!(add_days_ymd("2026-12-31", 1).as_deref(), Some("2027-01-01"));
        assert_eq!(
            add_minutes_ymd_hm("2026-12-03", 23, 45, 30),
            Some(("2026-12-04".to_string(), 0, 15))
        );
        assert_eq!(
            parse_ha_event_time_ist("2026-12-03T10:00:00Z").as_deref(),
            Some("3:30 PM")
        );
        assert_eq!(
            parse_ha_event_time_ist("2026-12-03T19:30:00+05:30").as_deref(),
            Some("7:30 PM")
        );
    }
}

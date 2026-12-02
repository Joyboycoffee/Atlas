//! Home Assistant REST client, IST time/date formatting, and cached forecast builder.

use serde_json::{json, Value};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub struct HaClient {
    pub url: String,
    pub token: String,
    agent: ureq::Agent,
    forecast_cache: Option<(Instant, String)>,
    summary_cache: Option<(Instant, String)>,
    down_until: Option<Instant>,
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
            forecast_cache: None,
            summary_cache: None,
            down_until: None,
        }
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

    fn get_forecast(&mut self) -> String {
        if let Some((ts, ref cached)) = self.forecast_cache {
            if ts.elapsed() < Duration::from_secs(900) {
                return cached.clone();
            }
        }
        let body = json!({"entity_id": "weather.home", "type": "daily"});
        let resp = self
            .agent
            .post(&format!("{}/api/services/weather/get_forecasts?return_response", self.url))
            .set("Authorization", &format!("Bearer {}", self.token))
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
                        self.forecast_cache = Some((Instant::now(), txt.clone()));
                        return txt;
                    }
                }
            }
        }
        self.forecast_cache.as_ref().map(|x| x.1.clone()).unwrap_or_default()
    }

    pub fn get_summary(&mut self) -> String {
        if !self.enabled() {
            return String::new();
        }
        if let Some(until) = self.down_until {
            if Instant::now() < until {
                return String::new();
            }
        }
        if let Some((ts, ref cached)) = self.summary_cache {
            if ts.elapsed() < Duration::from_secs(15) {
                return cached.clone();
            }
        }
        let resp = self
            .agent
            .get(&format!("{}/api/states", self.url))
            .set("Authorization", &format!("Bearer {}", self.token))
            .timeout(Duration::from_secs(2))
            .call();

        let list: Vec<Value> = match resp {
            Ok(r) => {
                self.down_until = None;
                match r.into_json() {
                    Ok(v) => v,
                    Err(_) => return String::new(),
                }
            }
            Err(_) => {
                self.down_until = Some(Instant::now() + Duration::from_secs(45));
                return String::new();
            }
        };
        if list.is_empty() {
            return String::new();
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
            let fc = self.get_forecast();
            if !fc.is_empty() {
                lines.push(format!("Daily weather forecast:\n{}", fc));
            }
        }

        let wanted = [
            "sensor.laptop_cpu_temperature", "sensor.laptop_fan_status", "sensor.laptop_cpu_usage",
            "sensor.laptop_ram_used_total", "sensor.laptop_disk_usage", "sensor.laptop_uptime",
            "binary_sensor.gourav_pc_online", "sensor.gourav_pc_cpu_usage", "sensor.gourav_pc_gpu_temperature",
            "sensor.gourav_pc_gpu_power", "sensor.gourav_pc_power", "sensor.gourav_pc_ram_used_total",
            "sensor.home_estimated_power_power", "sensor.hp_laptop_server_power", "sensor.lg_55_tv_power",
            "sensor.silent_fan_power", "sensor.home_total_units_daily", "sensor.home_total_units_monthly",
            "sensor.home_projected_units_monthly", "sensor.hpsebl_estimated_monthly_bill",
            "sensor.hpsebl_projected_monthly_bill", "sensor.hpsebl_active_slab_rate",
            "sensor.internet_download_speed", "sensor.internet_upload_speed", "sensor.internet_ping",
            "sensor.gourav_s_phone_battery_level",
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
            self.summary_cache = Some((Instant::now(), summary.clone()));
        }
        summary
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

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = y - if m <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

fn civil_from_days(z: i64) -> (i64, i64, i64) {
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

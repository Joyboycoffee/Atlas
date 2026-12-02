//! Persistent Native Timer, Clock-Time Reminder & Daily Recurring Alarm Engine for Mimir.
//! Supports countdown timers ("start a timer for 5 minutes"), clock-time reminders ("remind me at 9 pm"),
//! daily recurring reminders ("tell me everyday that i'm getting late at 8 am"), smart cancellation
//! ("turn off reminder about late forever"), and persistence to `mimir_reminders.json`.

use crate::ha::{format_clock_12h, next_ist_timestamp_for_hh_mm};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Timer {
    pub id: u64,
    pub label: String,
    pub duration_secs: u64,
    #[serde(skip, default = "Instant::now")]
    pub target_instant: Instant,
    pub target_unix_secs: i64,
    pub target_time_str: String,
    pub is_reminder: bool,
    pub repeat_daily: bool,
    pub daily_hh_mm: Option<(u32, u32)>,
    pub completed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimerSummary {
    pub id: u64,
    pub label: String,
    pub duration_secs: u64,
    pub remaining_secs: i64,
    pub target_time: String,
    pub is_reminder: bool,
    pub repeat_daily: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct PersistedTimers {
    next_id: u64,
    timers: Vec<Timer>,
}

#[derive(Default)]
pub struct TimerManager {
    next_id: u64,
    pub timers: Vec<Timer>,
    store_path: Option<PathBuf>,
}

impl TimerManager {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            timers: Vec::new(),
            store_path: None,
        }
    }

    pub fn load(path: PathBuf) -> Self {
        let mut mgr = Self {
            next_id: 1,
            timers: Vec::new(),
            store_path: Some(path.clone()),
        };
        if let Ok(raw) = std::fs::read_to_string(&path) {
            if let Ok(parsed) = serde_json::from_str::<PersistedTimers>(&raw) {
                mgr.next_id = parsed.next_id.max(1);
                let now_epoch = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() as i64;
                let now_inst = Instant::now();
                for mut t in parsed.timers {
                    if t.repeat_daily {
                        if let Some((hh, mm)) = t.daily_hh_mm {
                            // If recurring reminder expired while PC was off, advance to next upcoming slot
                            while t.target_unix_secs <= now_epoch - 60 {
                                let (next_ts, _) = next_ist_timestamp_for_hh_mm(hh, mm, false);
                                t.target_unix_secs = next_ts;
                            }
                        }
                    } else if t.target_unix_secs <= now_epoch - 300 {
                        // Drop stale one-shot countdowns long past due on restart
                        continue;
                    }
                    let delta = (t.target_unix_secs - now_epoch).max(1) as u64;
                    t.target_instant = now_inst + Duration::from_secs(delta);
                    mgr.timers.push(t);
                }
            }
        }
        mgr.save();
        mgr
    }

    fn save(&self) {
        if let Some(ref p) = self.store_path {
            let payload = PersistedTimers {
                next_id: self.next_id,
                timers: self.timers.clone(),
            };
            if let Ok(json) = serde_json::to_string_pretty(&payload) {
                let _ = std::fs::write(p, json);
            }
        }
    }

    pub fn add_timer(
        &mut self,
        duration_secs: u64,
        label: &str,
        is_reminder: bool,
    ) -> (Timer, String) {
        let id = self.next_id.max(1);
        self.next_id = id + 1;

        let target_instant = Instant::now() + Duration::from_secs(duration_secs);
        let now_epoch = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() as i64;
        let target_unix_secs = now_epoch + duration_secs as i64;
        let ist_secs = (target_unix_secs + 19800).rem_euclid(86400) as u32;
        let target_str = format_clock_12h(ist_secs / 3600, (ist_secs % 3600) / 60);

        let clean_label = if label.trim().is_empty() {
            format_duration_friendly(duration_secs)
        } else {
            label.trim().to_string()
        };

        let timer = Timer {
            id,
            label: clean_label.clone(),
            duration_secs,
            target_instant,
            target_unix_secs,
            target_time_str: target_str.clone(),
            is_reminder,
            repeat_daily: false,
            daily_hh_mm: None,
            completed: false,
        };

        self.timers.push(timer.clone());
        self.save();

        let friendly_dur = format_duration_friendly(duration_secs);
        let confirmation = if is_reminder {
            format!(
                "Reminder set for {} at {}. I will remind you to {}.",
                friendly_dur, target_str, clean_label
            )
        } else {
            format!("Timer set for {}. It will go off at {}.", friendly_dur, target_str)
        };

        (timer, confirmation)
    }

    pub fn add_scheduled_reminder(
        &mut self,
        hh: u32,
        mm: u32,
        label: &str,
        repeat_daily: bool,
        tomorrow_forced: bool,
    ) -> (Timer, String) {
        let id = self.next_id.max(1);
        self.next_id = id + 1;

        let (target_unix_secs, delta_secs) = next_ist_timestamp_for_hh_mm(hh, mm, tomorrow_forced);
        let target_instant = Instant::now() + Duration::from_secs(delta_secs);
        let target_str = format_clock_12h(hh, mm);
        let clean_label = if label.trim().is_empty() {
            "your reminder".to_string()
        } else {
            label.trim().to_string()
        };

        let timer = Timer {
            id,
            label: clean_label.clone(),
            duration_secs: delta_secs,
            target_instant,
            target_unix_secs,
            target_time_str: target_str.clone(),
            is_reminder: true,
            repeat_daily,
            daily_hh_mm: if repeat_daily { Some((hh, mm)) } else { None },
            completed: false,
        };
        self.timers.push(timer.clone());
        self.save();

        let confirmation = if repeat_daily {
            format!("Daily reminder set for {} every day: {}.", target_str, clean_label)
        } else {
            format!("Reminder set for {}: {}.", target_str, clean_label)
        };
        (timer, confirmation)
    }

    pub fn cancel_timer(&mut self, query: &str) -> (bool, String) {
        let q = query.trim().to_ascii_lowercase();
        if self.timers.is_empty() {
            return (false, "You don't have any active timers or reminders right now.".to_string());
        }

        if q.contains("all") || q.contains("everything") {
            let count = self.timers.len();
            self.timers.clear();
            self.save();
            return (
                true,
                if count == 1 {
                    "Cancelled your active timer.".to_string()
                } else {
                    format!("Cancelled all {} active timers.", count)
                },
            );
        }

        let stop = [
            "turn", "off", "cancel", "stop", "clear", "delete", "remove", "abort", "dismiss",
            "disable", "timer", "timers", "reminder", "reminders", "alarm", "alarms", "about",
            "for", "forever", "daily", "everyday", "every", "day", "my", "the", "at", "please",
            "am", "pm", "morning", "evening", "night",
        ];
        let kw: Vec<String> = q
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|w| w.len() >= 2 && !stop.contains(w))
            .map(|w| w.to_string())
            .collect();
        let time_hint = parse_clock_time_hh_mm(&q).map(|(h, m)| format_clock_12h(h, m).to_ascii_lowercase());

        let mut best_idx = None;
        let mut best_score = 0i32;
        for (idx, t) in self.timers.iter().enumerate() {
            let lbl = t.label.to_ascii_lowercase();
            let tm = t.target_time_str.to_ascii_lowercase();
            let mut score = 0i32;
            for k in &kw {
                if lbl.contains(k.as_str()) {
                    score += 10;
                } else if t.duration_secs.to_string() == *k {
                    score += 5;
                }
            }
            if let Some(ref th) = time_hint {
                if tm == *th {
                    score += 6;
                } else if let (Some(h_q), Some(h_t)) = (th.split(':').next(), tm.split(':').next()) {
                    if h_q == h_t {
                        score += 2; // matches hour even if speaker swapped am/pm
                    }
                }
            }
            if score > best_score {
                best_score = score;
                best_idx = Some(idx);
            }
        }

        if let Some(idx) = best_idx {
            let removed = self.timers.remove(idx);
            self.save();
            if removed.is_reminder {
                return (
                    true,
                    format!(
                        "Turned off {}reminder '{}' at {} permanently.",
                        if removed.repeat_daily { "daily " } else { "" },
                        removed.label,
                        removed.target_time_str
                    ),
                );
            }
            let friendly = format_duration_friendly(removed.duration_secs);
            return (true, format!("Cancelled your {} timer.", friendly));
        }

        let removed = self.timers.remove(0);
        self.save();
        if removed.is_reminder {
            return (true, format!("Cancelled your reminder '{}'.", removed.label));
        }
        let friendly = format_duration_friendly(removed.duration_secs);
        (true, format!("Cancelled your {} timer.", friendly))
    }

    pub fn list_timers(&self) -> Vec<TimerSummary> {
        let now = Instant::now();
        self.timers
            .iter()
            .map(|t| {
                let remaining = if t.target_instant > now {
                    (t.target_instant - now).as_secs() as i64
                } else {
                    -((now - t.target_instant).as_secs() as i64)
                };
                TimerSummary {
                    id: t.id,
                    label: t.label.clone(),
                    duration_secs: t.duration_secs,
                    remaining_secs: remaining,
                    target_time: t.target_time_str.clone(),
                    is_reminder: t.is_reminder,
                    repeat_daily: t.repeat_daily,
                }
            })
            .collect()
    }

    pub fn status_summary(&self) -> String {
        if self.timers.is_empty() {
            return "You don't have any active timers or reminders.".to_string();
        }
        let now = Instant::now();
        let mut parts = Vec::new();
        for t in &self.timers {
            let rem_secs = if t.target_instant > now {
                (t.target_instant - now).as_secs()
            } else {
                0
            };
            let rem_str = format_duration_friendly(rem_secs);
            if t.repeat_daily {
                parts.push(format!("daily reminder '{}' at {}", t.label, t.target_time_str));
            } else if t.is_reminder {
                parts.push(format!("reminder for '{}' with {} remaining", t.label, rem_str));
            } else {
                parts.push(format!("{} timer with {} remaining", format_duration_friendly(t.duration_secs), rem_str));
            }
        }
        format!("You have {}.", parts.join(", and "))
    }

    pub fn today_reminders_labels(&self) -> Vec<String> {
        let now_ist = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() as i64 + 19800;
        let today_day = now_ist.div_euclid(86400);
        let mut out = Vec::new();
        for t in &self.timers {
            if t.is_reminder {
                let t_day = (t.target_unix_secs + 19800).div_euclid(86400);
                if t.repeat_daily || t_day == today_day {
                    out.push(format!("{} at {}", t.label, t.target_time_str));
                }
            }
        }
        out
    }

    /// Polls and drains expired countdowns/one-shot reminders, while rescheduling recurring daily reminders.
    pub fn poll_expired(&mut self) -> Vec<Timer> {
        let now = Instant::now();
        let mut expired = Vec::new();
        let mut idx = 0;
        let mut changed = false;
        while idx < self.timers.len() {
            if now >= self.timers[idx].target_instant {
                changed = true;
                let mut fired = self.timers[idx].clone();
                fired.completed = true;
                expired.push(fired);
                if self.timers[idx].repeat_daily {
                    if let Some((hh, mm)) = self.timers[idx].daily_hh_mm {
                        let (next_unix, delta) = next_ist_timestamp_for_hh_mm(hh, mm, true);
                        self.timers[idx].target_unix_secs = next_unix;
                        self.timers[idx].target_instant = Instant::now() + Duration::from_secs(delta);
                    } else {
                        self.timers[idx].target_unix_secs += 86400;
                        self.timers[idx].target_instant += Duration::from_secs(86400);
                    }
                    idx += 1;
                } else {
                    self.timers.remove(idx);
                }
            } else {
                idx += 1;
            }
        }
        if changed {
            self.save();
        }
        expired
    }
}

pub fn format_duration_friendly(secs: u64) -> String {
    if secs == 0 {
        return "0 seconds".to_string();
    }
    let hours = secs / 3600;
    let mins = (secs % 3600) / 60;
    let s = secs % 60;

    let mut parts = Vec::new();
    if hours > 0 {
        parts.push(if hours == 1 { "1 hour".to_string() } else { format!("{} hours", hours) });
    }
    if mins > 0 {
        parts.push(if mins == 1 { "1 minute".to_string() } else { format!("{} minutes", mins) });
    }
    if s > 0 && hours == 0 {
        parts.push(if s == 1 { "1 second".to_string() } else { format!("{} seconds", s) });
    }
    if parts.is_empty() {
        "less than a second".to_string()
    } else {
        parts.join(" and ")
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum TimerIntent {
    SetTimer { duration_secs: u64, label: String, is_reminder: bool },
    SetScheduled { hh: u32, mm: u32, label: String, repeat_daily: bool, tomorrow_forced: bool },
    CancelTimer { query: String },
    StatusQuery,
}

/// Parses spoken or numeric clock times ("8 am", "8:30 pm", "20:00", "8 in the morning", "eight am").
pub fn parse_clock_time_hh_mm(text: &str) -> Option<(u32, u32)> {
    let lower = text.to_ascii_lowercase();
    if lower.contains("midnight") {
        return Some((0, 0));
    }
    if lower.contains("noon") {
        return Some((12, 0));
    }
    let words: Vec<&str> = lower.split_whitespace().collect();
    for i in 0..words.len() {
        let tok = words[i].trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != ':');
        // Handle HH:MM [am|pm]
        if let Some((hs, ms)) = tok.split_once(':') {
            if let (Ok(mut h), Ok(m)) = (hs.parse::<u32>(), ms.parse::<u32>()) {
                if h <= 23 && m < 60 {
                    let next = words.get(i + 1).copied().unwrap_or("");
                    if next == "pm" || next == "p.m." {
                        if h < 12 { h += 12; }
                    } else if next == "am" || next == "a.m." {
                        if h == 12 { h = 0; }
                    }
                    return Some((h, m));
                }
            }
        }
        // Handle compact 8am / 8pm
        for (suf, is_pm) in [("pm", true), ("am", false)] {
            if let Some(prefix) = tok.strip_suffix(suf) {
                if let Ok(mut h) = prefix.parse::<u32>() {
                    if (1..=12).contains(&h) {
                        if is_pm && h < 12 { h += 12; }
                        if !is_pm && h == 12 { h = 0; }
                        return Some((h, 0));
                    }
                }
            }
        }
        // Handle "<num> am/pm" or "<num> in the morning/evening"
        if let Some(h_u64) = word_to_num(tok) {
            if (1..=23).contains(&h_u64) {
                let next1 = words.get(i + 1).copied().unwrap_or("");
                let next2 = words.get(i + 2).copied().unwrap_or("");
                let mut hh = h_u64 as u32;
                let mut mm = 0u32;
                let mut period = next1;
                if let Some(m_u64) = word_to_num(next1) {
                    if m_u64 < 60 && (next2 == "am" || next2 == "pm") {
                        mm = m_u64 as u32;
                        period = next2;
                    }
                }
                if period == "am" || period == "a.m." || (next1 == "in" && words.get(i + 3) == Some(&"morning")) {
                    if hh == 12 { hh = 0; }
                    return Some((hh, mm));
                }
                if period == "pm"
                    || period == "p.m."
                    || (next1 == "in" && words.get(i + 3) == Some(&"evening"))
                    || (next1 == "at" && next2 == "night")
                {
                    if hh < 12 { hh += 12; }
                    return Some((hh, mm));
                }
            }
        }
    }
    None
}

/// Parses common speech patterns for timers, clock-time reminders, and daily recurring reminders.
pub fn parse_timer_intent(text: &str) -> Option<TimerIntent> {
    let lower: String = text
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c.is_whitespace() || c == ':' { c } else { ' ' })
        .collect();
    let norm = lower.split_whitespace().collect::<Vec<_>>().join(" ");
    if norm.is_empty() {
        return None;
    }

    let padded = format!(" {} ", norm);

    // Cancel / turn off intents ("turn off reminder about 8 pm late", "cancel timer")
    let cancel_verbs = ["cancel", "stop", "clear", "delete", "remove", "abort", "dismiss", "turn off", "disable"];
    let timer_nouns = ["timer", "timers", "reminder", "reminders", "alarm", "alarms"];
    let has_cancel_verb = cancel_verbs.iter().any(|v| padded.contains(&format!(" {} ", v)));
    let has_timer_noun = timer_nouns.iter().any(|n| padded.contains(&format!(" {} ", n)));

    if has_cancel_verb && has_timer_noun {
        return Some(TimerIntent::CancelTimer { query: norm });
    }

    // Status / query intents
    let status_cues = [
        "how much time is left",
        "how much time left",
        "how much time on my timer",
        "how much time is remaining",
        "timer status",
        "check timer",
        "check the timer",
        "check my timer",
        "do i have any timers",
        "any timers running",
        "what timers are running",
        "list timers",
        "list reminders",
        "my reminders",
        "remaining time on timer",
    ];
    if status_cues.iter().any(|c| padded.contains(c)) {
        return Some(TimerIntent::StatusQuery);
    }

    // Scheduled / daily recurring reminders ("tell me everyday that im getting late at 8 am", "remind me at 9 pm")
    let repeat_daily = padded.contains(" everyday ")
        || padded.contains(" every day ")
        || padded.contains(" every morning ")
        || padded.contains(" every evening ")
        || padded.contains(" every night ")
        || padded.contains(" daily ");
    let is_reminder = padded.contains(" remind ")
        || padded.contains(" reminder ")
        || padded.contains(" tell me ")
        || padded.contains(" alert me ")
        || repeat_daily;
    let is_timer = padded.contains(" timer ") || padded.contains(" alarm ") || padded.contains(" countdown ");

    if !is_reminder && !is_timer {
        if !padded.contains(" minute") && !padded.contains(" second") && !padded.contains(" hour") {
            return None;
        }
        if !padded.contains(" in ") && !padded.contains(" after ") && !padded.contains(" for ") {
            return None;
        }
    }

    // Check clock-time reminder first (e.g. "at 8 am", "at 8:30 pm") when not explicitly a relative duration ("in 5 minutes")
    let has_clock = parse_clock_time_hh_mm(&norm);
    if (is_reminder || padded.contains(" alarm ")) && !padded.contains(" calendar") && !padded.contains(" schedule") {
        if let Some((hh, mm)) = has_clock {
            let tomorrow_forced = padded.contains(" tomorrow ");
            let label = extract_scheduled_label(&norm);
            return Some(TimerIntent::SetScheduled {
                hh,
                mm,
                label,
                repeat_daily,
                tomorrow_forced,
            });
        }
    }

    // Fallback: parse relative countdown duration
    let duration_secs = extract_duration_seconds(&norm)?;
    if duration_secs == 0 {
        return None;
    }

    let label = if is_reminder {
        extract_reminder_label(&norm)
    } else {
        format_duration_friendly(duration_secs)
    };

    Some(TimerIntent::SetTimer {
        duration_secs,
        label,
        is_reminder,
    })
}

fn extract_scheduled_label(norm: &str) -> String {
    let mut s = norm.to_string();
    for cue in [" that ", " to ", " about "] {
        if let Some(pos) = s.find(cue) {
            s = s[pos + cue.len()..].trim().to_string();
            break;
        }
    }
    // Strip trailing time/recurrence clauses cleanly
    let words: Vec<&str> = s.split_whitespace().collect();
    let mut kept = Vec::new();
    let mut skip_next = false;
    for (i, &w) in words.iter().enumerate() {
        if skip_next {
            skip_next = false;
            continue;
        }
        if w == "everyday" || w == "daily" || w == "tomorrow" {
            continue;
        }
        if w == "every" && matches!(words.get(i + 1).copied(), Some("day" | "morning" | "evening" | "night")) {
            skip_next = true;
            continue;
        }
        if w == "at" {
            if let Some(nw) = words.get(i + 1) {
                if nw.chars().next().map_or(false, |c| c.is_ascii_digit()) || word_to_num(nw).is_some() {
                    break;
                }
            }
        }
        if w == "am" || w == "pm" {
            if kept.last().and_then(|lw: &&str| lw.trim_end_matches(':').chars().all(|c| c.is_ascii_digit() || c == ':').then_some(())).is_some() {
                kept.pop();
            }
            continue;
        }
        kept.push(w);
    }
    let res = kept.join(" ").trim().to_string();
    if res.is_empty() {
        "your reminder".to_string()
    } else {
        res
    }
}

fn word_to_num(w: &str) -> Option<u64> {
    match w {
        "one" | "a" | "an" => Some(1),
        "two" => Some(2),
        "three" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        "fifteen" => Some(15),
        "twenty" => Some(20),
        "thirty" => Some(30),
        "forty" => Some(40),
        "fifty" => Some(50),
        "sixty" => Some(60),
        _ => w.parse::<u64>().ok(),
    }
}

pub fn extract_duration_seconds(text: &str) -> Option<u64> {
    let lower = text.to_ascii_lowercase();
    let words: Vec<&str> = lower.split_whitespace().collect();

    // Check special phrases
    if lower.contains("half an hour") || lower.contains("half hour") {
        return Some(1800);
    }
    if lower.contains("an hour") || lower.contains("one hour") {
        return Some(3600);
    }

    let mut total_secs: u64 = 0;
    let mut found = false;

    for i in 0..words.len() {
        let w = words[i];
        let mult = if w.starts_with("sec") {
            Some(1)
        } else if w.starts_with("min") {
            Some(60)
        } else if w.starts_with("hour") || w.starts_with("hr") {
            Some(3600)
        } else {
            None
        };

        if let Some(m) = mult {
            // Check previous word for number
            if i > 0 {
                let prev = words[i - 1];
                if let Some(num) = word_to_num(prev) {
                    total_secs += num * m;
                    found = true;
                } else if prev == "half" && i >= 2 {
                    // e.g. "two and a half minutes"
                    if let Some(num) = word_to_num(words[i - 2]) {
                        total_secs += num * m + (m / 2);
                        found = true;
                    }
                }
            }
        }
    }

    if found && total_secs > 0 {
        Some(total_secs)
    } else {
        None
    }
}

fn extract_reminder_label(text: &str) -> String {
    // Look for "to <action>" or "about <action>"
    let lower = text.to_ascii_lowercase();
    if let Some(to_pos) = lower.find(" to ") {
        let label = text[to_pos + 4..].trim();
        if !label.is_empty() {
            return label.to_string();
        }
    }
    if let Some(about_pos) = lower.find(" about ") {
        let label = text[about_pos + 7..].trim();
        if !label.is_empty() {
            return label.to_string();
        }
    }
    // Fallback: look for "that <action>"
    if let Some(that_pos) = lower.find(" that ") {
        let label = text[that_pos + 6..].trim();
        if !label.is_empty() {
            return label.to_string();
        }
    }
    "your reminder".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_timer_intent() {
        assert_eq!(
            parse_timer_intent("Can you remind me after 5 minutes?"),
            Some(TimerIntent::SetTimer {
                duration_secs: 300,
                label: "your reminder".to_string(),
                is_reminder: true
            })
        );

        assert_eq!(
            parse_timer_intent("Can you set a timer for 5 minutes please?"),
            Some(TimerIntent::SetTimer {
                duration_secs: 300,
                label: "5 minutes".to_string(),
                is_reminder: false
            })
        );

        assert_eq!(
            parse_timer_intent("remind me in 10 minutes to turn off the stove"),
            Some(TimerIntent::SetTimer {
                duration_secs: 600,
                label: "turn off the stove".to_string(),
                is_reminder: true
            })
        );

        assert_eq!(
            parse_timer_intent("set a 30 second timer"),
            Some(TimerIntent::SetTimer {
                duration_secs: 30,
                label: "30 seconds".to_string(),
                is_reminder: false
            })
        );

        assert_eq!(
            parse_timer_intent("cancel the timer"),
            Some(TimerIntent::CancelTimer {
                query: "cancel the timer".to_string()
            })
        );

        assert_eq!(
            parse_timer_intent("how much time is left on my timer"),
            Some(TimerIntent::StatusQuery)
        );

        assert_eq!(
            parse_timer_intent("tell me everyday that im getting late at 8 am"),
            Some(TimerIntent::SetScheduled {
                hh: 8,
                mm: 0,
                label: "im getting late".to_string(),
                repeat_daily: true,
                tomorrow_forced: false,
            })
        );

        assert_eq!(
            parse_timer_intent("turn off reminder about 8 pm late"),
            Some(TimerIntent::CancelTimer {
                query: "turn off reminder about 8 pm late".to_string()
            })
        );
    }

    #[test]
    fn test_timer_manager_lifecycle() {
        let mut mgr = TimerManager::new();
        let (t, conf) = mgr.add_timer(300, "5 minutes", false);
        assert_eq!(t.id, 1);
        assert!(conf.contains("Timer set for 5 minutes"));
        assert_eq!(mgr.timers.len(), 1);

        let status = mgr.status_summary();
        assert!(status.contains("5 minutes timer"));

        let (cancelled, cancel_msg) = mgr.cancel_timer("cancel timer");
        assert!(cancelled);
        assert!(cancel_msg.contains("Cancelled your 5 minutes timer"));
        assert_eq!(mgr.timers.len(), 0);

        let (_r1, r1_conf) = mgr.add_scheduled_reminder(8, 0, "im getting late", true, false);
        assert!(r1_conf.contains("Daily reminder set for 8:00 AM"));
        assert_eq!(mgr.timers.len(), 1);
        let (ok, msg) = mgr.cancel_timer("turn off reminder about 8 pm late");
        assert!(ok);
        assert!(msg.contains("Turned off daily reminder"));
        assert_eq!(mgr.timers.len(), 0);
    }
}

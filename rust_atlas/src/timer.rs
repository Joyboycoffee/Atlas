//! Native In-Memory Timer & Reminder Engine for Jarvis.
//! Handles natural language timer requests ("set a timer for 5 minutes", "remind me in 10 minutes to take medicine",
//! "cancel timer", "how much time is left") with instant local processing and background countdown alerts.

use std::time::{Duration, Instant};

#[derive(Debug, Clone, serde::Serialize)]
pub struct Timer {
    pub id: u64,
    pub label: String,
    pub duration_secs: u64,
    #[serde(skip)]
    pub target_instant: Instant,
    pub target_time_str: String,
    pub is_reminder: bool,
    pub completed: bool,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TimerSummary {
    pub id: u64,
    pub label: String,
    pub duration_secs: u64,
    pub remaining_secs: i64,
    pub target_time: String,
    pub is_reminder: bool,
}

#[derive(Default)]
pub struct TimerManager {
    next_id: u64,
    pub timers: Vec<Timer>,
}

impl TimerManager {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            timers: Vec::new(),
        }
    }

    pub fn add_timer(
        &mut self,
        duration_secs: u64,
        label: &str,
        is_reminder: bool,
    ) -> (Timer, String) {
        let id = self.next_id;
        self.next_id += 1;

        let target_instant = Instant::now() + Duration::from_secs(duration_secs);
        let now_epoch = std::time::SystemTime::now();
        let target_epoch = now_epoch + Duration::from_secs(duration_secs);

        // Format target time in IST (UTC+5:30)
        let ist_offset = Duration::from_secs(5 * 3600 + 30 * 60);
        let ist_time = target_epoch + ist_offset;
        let secs = match ist_time.duration_since(std::time::UNIX_EPOCH) {
            Ok(d) => d.as_secs(),
            Err(_) => 0,
        };
        let sec_of_day = secs % 86400;
        let hours = (sec_of_day / 3600) % 24;
        let minutes = (sec_of_day % 3600) / 60;
        let (h12, ampm) = match hours {
            0 => (12, "AM"),
            1..=11 => (hours, "AM"),
            12 => (12, "PM"),
            _ => (hours - 12, "PM"),
        };
        let target_str = format!("{}:{:02} {}", h12, minutes, ampm);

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
            target_time_str: target_str.clone(),
            is_reminder,
            completed: false,
        };

        self.timers.push(timer.clone());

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

    pub fn cancel_timer(&mut self, query: &str) -> (bool, String) {
        let q = query.trim().to_ascii_lowercase();
        if self.timers.is_empty() {
            return (false, "You don't have any active timers or reminders right now.".to_string());
        }

        if q.contains("all") || q.contains("everything") {
            let count = self.timers.len();
            self.timers.clear();
            return (
                true,
                if count == 1 {
                    "Cancelled your active timer.".to_string()
                } else {
                    format!("Cancelled all {} active timers.", count)
                },
            );
        }

        // Try matching by id or label
        let mut idx_to_remove = None;
        for (idx, t) in self.timers.iter().enumerate() {
            if q.contains(&t.label.to_ascii_lowercase()) || q.contains(&t.duration_secs.to_string()) {
                idx_to_remove = Some(idx);
                break;
            }
        }

        if let Some(idx) = idx_to_remove {
            let removed = self.timers.remove(idx);
            let friendly = format_duration_friendly(removed.duration_secs);
            return (true, format!("Cancelled your {} timer.", friendly));
        }

        // If only 1 timer exists, cancel that one
        if self.timers.len() == 1 {
            let removed = self.timers.remove(0);
            let friendly = format_duration_friendly(removed.duration_secs);
            return (true, format!("Cancelled your {} timer.", friendly));
        }

        // Cancel the most recently created or nearest timer
        let removed = self.timers.remove(0);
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
            if t.is_reminder {
                parts.push(format!("reminder for '{}' with {} remaining", t.label, rem_str));
            } else {
                parts.push(format!("{} timer with {} remaining", format_duration_friendly(t.duration_secs), rem_str));
            }
        }
        format!("You have {}.", parts.join(", and "))
    }

    /// Polls and drains any expired timers.
    pub fn poll_expired(&mut self) -> Vec<Timer> {
        let now = Instant::now();
        let mut expired = Vec::new();
        self.timers.retain(|t| {
            if now >= t.target_instant {
                let mut exp = t.clone();
                exp.completed = true;
                expired.push(exp);
                false
            } else {
                true
            }
        });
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
    CancelTimer { query: String },
    StatusQuery,
}

/// Parses common speech patterns for timers and reminders.
pub fn parse_timer_intent(text: &str) -> Option<TimerIntent> {
    let lower: String = text
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c.is_whitespace() { c } else { ' ' })
        .collect();
    let norm = lower.split_whitespace().collect::<Vec<_>>().join(" ");
    if norm.is_empty() {
        return None;
    }

    let padded = format!(" {} ", norm);

    // Cancel intents
    let cancel_verbs = ["cancel", "stop", "clear", "delete", "remove", "abort", "dismiss"];
    let timer_nouns = ["timer", "timers", "reminder", "reminders", "alarm", "alarms"];
    let has_cancel_verb = cancel_verbs.iter().any(|v| padded.contains(&format!(" {} ", v)));
    let has_timer_noun = timer_nouns.iter().any(|n| padded.contains(&format!(" {} ", n)));

    if has_cancel_verb && has_timer_noun {
        return Some(TimerIntent::CancelTimer { query: norm.clone() });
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
        "remaining time on timer",
    ];
    if status_cues.iter().any(|c| padded.contains(c)) {
        return Some(TimerIntent::StatusQuery);
    }

    // Set timer or reminder intents
    let is_reminder = padded.contains(" remind ") || padded.contains(" reminder ");
    let is_timer = padded.contains(" timer ") || padded.contains(" alarm ") || padded.contains(" countdown ");

    if !is_reminder && !is_timer {
        // Also check if text matches "after X minutes" or "in X minutes" directly
        if !padded.contains(" minute") && !padded.contains(" second") && !padded.contains(" hour") {
            return None;
        }
        if !padded.contains(" in ") && !padded.contains(" after ") && !padded.contains(" for ") {
            return None;
        }
    }

    // Parse duration from text
    let duration_secs = extract_duration_seconds(&norm)?;
    if duration_secs == 0 {
        return None;
    }

    // Extract reminder label if present (e.g. "remind me in 5 minutes to take medicine" -> "take medicine")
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
    }
}

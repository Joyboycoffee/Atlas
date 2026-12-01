//! Direct Integration with Antigravity Language Server and Agent Workflows.
//! Provides:
//! 1. Hub discovery from %LOCALAPPDATA%\.gemini\antigravity\daemon\hub_*.json
//! 2. State tracking via ConversationService: detects RUN_STATE_RUNNING -> RUN_STATE_IDLE transitions
//! 3. Clean human summary extraction (filters out CLI tool results, codes, etc.)
//! 4. Prompt submission to Antigravity (CreateConversation) with voice confirmation workflow
//! 5. Intent detection for Mimir so Mimir understands all questions and instructions about Antigravity!

use std::path::PathBuf;
use std::time::Duration;
use serde_json::Value;

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct AntigravityHub {
    pub http_port: u16,
    pub csrf_token: String,
    pub pid: u32,
}

pub fn get_antigravity_hub() -> Option<AntigravityHub> {
    let daemon_dir = PathBuf::from(r"C:\Users\Gourav\.gemini\antigravity\daemon");
    if !daemon_dir.exists() {
        return None;
    }
    let mut newest: Option<(PathBuf, std::time::SystemTime)> = None;
    if let Ok(entries) = std::fs::read_dir(&daemon_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.file_name().and_then(|n| n.to_str()).map_or(false, |s| s.starts_with("hub_") && s.ends_with(".json")) {
                if let Ok(meta) = p.metadata() {
                    if let Ok(mod_time) = meta.modified() {
                        if newest.as_ref().map_or(true, |(_, m)| mod_time > *m) {
                            newest = Some((p, mod_time));
                        }
                    }
                }
            }
        }
    }
    let (p, _) = newest?;
    let content = std::fs::read_to_string(p).ok()?;
    let v: Value = serde_json::from_str(&content).ok()?;
    let port = v["httpPort"].as_u64()? as u16;
    let csrf_token = v["csrfToken"].as_str()?.to_string();
    let pid = v["pid"].as_u64()? as u32;
    Some(AntigravityHub {
        http_port: port,
        csrf_token,
        pid,
    })
}

pub fn list_conversations(hub: &AntigravityHub) -> Result<Vec<Value>, String> {
    let url = format!("http://127.0.0.1:{}/product.v1.ConversationService/ListConversations", hub.http_port);
    let r = ureq::post(&url)
        .set("Content-Type", "application/json")
        .set("Connect-Protocol-Version", "1")
        .set("x-antigravity-csrf-token", &hub.csrf_token)
        .timeout(Duration::from_secs(2))
        .send_bytes(b"{}")
        .map_err(|e| format!("ListConversations HTTP error: {}", e))?;
    let v: Value = r.into_json().map_err(|e| e.to_string())?;
    Ok(v["conversations"].as_array().cloned().unwrap_or_default())
}

#[allow(dead_code)]
pub fn get_conversation(hub: &AntigravityHub, conv_id: &str) -> Result<Value, String> {
    let url = format!("http://127.0.0.1:{}/product.v1.ConversationService/GetConversation", hub.http_port);
    let body = serde_json::json!({"conversationId": conv_id});
    let r = ureq::post(&url)
        .set("Content-Type", "application/json")
        .set("Connect-Protocol-Version", "1")
        .set("x-antigravity-csrf-token", &hub.csrf_token)
        .timeout(Duration::from_secs(2))
        .send_json(body)
        .map_err(|e| format!("GetConversation HTTP error: {}", e))?;
    let v: Value = r.into_json().map_err(|e| e.to_string())?;
    Ok(v)
}

pub fn send_antigravity_prompt(hub: &AntigravityHub, prompt: &str) -> Result<String, String> {
    let url = format!("http://127.0.0.1:{}/product.v1.ConversationService/CreateConversation", hub.http_port);
    let body = serde_json::json!({
        "title": format!("Voice Prompt: {}", prompt.chars().take(40).collect::<String>()),
        "prompt": [{"text": prompt}]
    });
    let r = ureq::post(&url)
        .set("Content-Type", "application/json")
        .set("Connect-Protocol-Version", "1")
        .set("x-antigravity-csrf-token", &hub.csrf_token)
        .timeout(Duration::from_secs(4))
        .send_json(body)
        .map_err(|e| format!("CreateConversation HTTP error: {}", e))?;
    let v: Value = r.into_json().map_err(|e| e.to_string())?;
    let conv_id = v["conversation"]["id"].as_str().unwrap_or("").to_string();
    Ok(conv_id)
}

pub fn is_human_assistant_reply(content: &str) -> bool {
    let lower = content.to_ascii_lowercase();
    if lower.contains("command exited with code")
        || lower.contains("created at:")
        || lower.contains("showing lines")
        || lower.contains("tool is running as a background task")
        || lower.contains("fatal: ")
    {
        return false;
    }
    content.split_whitespace().count() >= 3
}

pub fn clean_user_prompt(text: &str) -> String {
    let mut s = text.trim();
    let lower = s.to_ascii_lowercase();
    let prefixes = [
        "give antigravity a prompt to ",
        "give antigravity prompt to ",
        "tell antigravity to ",
        "tell it to ",
        "ask antigravity to ",
        "ask it to ",
        "give prompt to ",
        "give it a prompt to ",
        "give a prompt to ",
        "prompt antigravity to ",
        "prompt it to ",
        "prompt to ",
        "send prompt to ",
        "tell him to ",
        "ask him to ",
    ];
    for p in prefixes {
        if lower.starts_with(p) {
            s = &s[p.len()..];
            break;
        }
    }
    s.trim().to_string()
}

fn strip_inline_markdown(s: &str) -> String {
    let mut res = String::new();
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '`' || c == '*' || c == '_' || c == '~' {
            continue;
        }
        if c == '[' {
            let mut label = String::new();
            let mut closed = false;
            while let Some(&nc) = chars.peek() {
                if nc == ']' {
                    chars.next();
                    closed = true;
                    break;
                }
                label.push(chars.next().unwrap());
            }
            if closed && chars.peek() == Some(&'(') {
                chars.next();
                while let Some(nc) = chars.next() {
                    if nc == ')' {
                        break;
                    }
                }
                res.push_str(&label);
            } else {
                res.push('[');
                res.push_str(&label);
            }
            continue;
        }
        res.push(c);
    }
    res
}

pub fn clean_summary_for_speech(raw: &str) -> String {
    let mut clean = String::new();
    let mut in_code = false;
    for line in raw.lines() {
        let t = line.trim();
        if t.starts_with("```") {
            in_code = !in_code;
            continue;
        }
        if in_code || t.is_empty() || t.starts_with('#') || t.starts_with('|') || t.starts_with('-') || t.starts_with('*') {
            continue;
        }
        let lower = t.to_ascii_lowercase();
        if lower.starts_with("created at:")
            || lower.starts_with("completed at:")
            || lower.starts_with("showing lines")
            || lower.starts_with("command exited with code")
            || lower.starts_with("tool is running")
            || lower.starts_with("at line:1")
            || lower.starts_with("select-string")
            || lower.starts_with("fatal:")
            || lower.starts_with("error:")
            || lower.starts_with("get-content")
            || lower.starts_with("find-childitem")
        {
            continue;
        }
        let stripped = strip_inline_markdown(t);
        if !stripped.is_empty() {
            clean.push_str(&stripped);
            clean.push(' ');
        }
        if clean.len() >= 240 {
            break;
        }
    }
    let res = clean.trim();
    if res.is_empty() {
        "Antigravity has finished the requested task.".to_string()
    } else {
        res.to_string()
    }
}

pub fn find_newest_transcript(brain_root: &std::path::Path) -> Option<PathBuf> {
    if !brain_root.exists() {
        return None;
    }
    let mut newest: Option<(PathBuf, std::time::SystemTime)> = None;
    if let Ok(entries) = std::fs::read_dir(brain_root) {
        for entry in entries.flatten() {
            let t_path = entry.path().join(r".system_generated\logs\transcript.jsonl");
            if t_path.exists() {
                if let Ok(meta) = t_path.metadata() {
                    if let Ok(mod_time) = meta.modified() {
                        if newest.as_ref().map_or(true, |(_, m)| mod_time > *m) {
                            newest = Some((t_path, mod_time));
                        }
                    }
                }
            }
        }
    }
    newest.map(|(p, _)| p)
}

#[derive(Debug, Clone)]
pub struct AntigravityTaskSummary {
    pub prompt: String,
    pub summary: String,
    pub is_running: bool,
}

pub fn get_last_antigravity_task() -> Option<AntigravityTaskSummary> {
    let brain_root = PathBuf::from(r"C:\Users\Gourav\.gemini\antigravity\brain");
    let t_path = find_newest_transcript(&brain_root)?;
    let content = std::fs::read_to_string(&t_path).ok()?;

    let mut user_prompts: Vec<(usize, u64, String)> = Vec::new();
    let mut lines_data: Vec<Value> = Vec::new();

    for line in content.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(t) {
            let src = v.get("source").and_then(|s| s.as_str()).unwrap_or("");
            let typ = v.get("type").and_then(|t| t.as_str()).unwrap_or("");
            if src == "USER_EXPLICIT" || typ == "USER_INPUT" {
                let mut raw_content = v.get("content").and_then(|c| c.as_str()).unwrap_or("").to_string();
                if let Some(start) = raw_content.find("<USER_REQUEST>") {
                    let after = &raw_content[start + "<USER_REQUEST>".len()..];
                    if let Some(end) = after.find("</USER_REQUEST>") {
                        raw_content = after[..end].trim().to_string();
                    } else {
                        raw_content = after.trim().to_string();
                    }
                }
                let step = v.get("step_index").and_then(|s| s.as_u64()).unwrap_or(0);
                if !raw_content.is_empty() {
                    user_prompts.push((lines_data.len(), step, raw_content));
                }
            }
            lines_data.push(v);
        }
    }

    if user_prompts.is_empty() {
        return None;
    }

    let is_hub_running = get_antigravity_hub().and_then(|hub| {
        list_conversations(&hub).ok().map(|convs| {
            convs.iter().any(|c| {
                c["state"]["runState"].as_str() == Some("RUN_STATE_RUNNING")
                    || c["runState"].as_str() == Some("RUN_STATE_RUNNING")
            })
        })
    }).unwrap_or(false);

    let (last_idx, _, last_prompt) = user_prompts.last().unwrap().clone();

    // Collect human model turns following the latest user prompt
    let mut model_turns: Vec<String> = Vec::new();
    for v in &lines_data[last_idx..] {
        let src = v.get("source").and_then(|s| s.as_str()).unwrap_or("");
        let has_tools = v.get("tool_calls").and_then(|tc| tc.as_array()).map_or(false, |a| !a.is_empty());
        if src == "MODEL" && !has_tools {
            let c = v.get("content").and_then(|s| s.as_str()).unwrap_or("").trim();
            if is_human_assistant_reply(c) {
                let cleaned = clean_summary_for_speech(c);
                if !cleaned.is_empty() {
                    model_turns.push(cleaned);
                }
            }
        }
    }

    if !model_turns.is_empty() && !is_hub_running {
        // Last prompt has concluded!
        Some(AntigravityTaskSummary {
            prompt: last_prompt,
            summary: model_turns.last().unwrap().clone(),
            is_running: false,
        })
    } else if user_prompts.len() >= 2 {
        // Active prompt is still executing; look up previous completed prompt
        let (prev_idx, _, prev_prompt) = user_prompts[user_prompts.len() - 2].clone();
        let mut prev_model_turns: Vec<String> = Vec::new();
        for v in &lines_data[prev_idx..last_idx] {
            let src = v.get("source").and_then(|s| s.as_str()).unwrap_or("");
            let has_tools = v.get("tool_calls").and_then(|tc| tc.as_array()).map_or(false, |a| !a.is_empty());
            if src == "MODEL" && !has_tools {
                let c = v.get("content").and_then(|s| s.as_str()).unwrap_or("").trim();
                if is_human_assistant_reply(c) {
                    let cleaned = clean_summary_for_speech(c);
                    if !cleaned.is_empty() {
                        prev_model_turns.push(cleaned);
                    }
                }
            }
        }
        let prev_summary = prev_model_turns.last().cloned().unwrap_or_else(|| "Completed earlier tasks.".to_string());
        Some(AntigravityTaskSummary {
            prompt: last_prompt,
            summary: format!("Antigravity is currently working on this prompt. The previous completed prompt was: '{}', where it reported: {}", prev_prompt, prev_summary),
            is_running: true,
        })
    } else {
        Some(AntigravityTaskSummary {
            prompt: last_prompt,
            summary: "Antigravity is currently working on this prompt.".to_string(),
            is_running: true,
        })
    }
}

#[allow(dead_code)]
pub fn extract_last_assistant_text(conv_id: &str) -> Option<String> {
    let transcript_path = PathBuf::from(format!(
        r"C:\Users\Gourav\.gemini\antigravity\brain\{}\.system_generated\logs\transcript.jsonl",
        conv_id
    ));
    if !transcript_path.exists() {
        return None;
    }
    let content = std::fs::read_to_string(&transcript_path).ok()?;
    for line in content.lines().rev() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(t) {
            if v["source"] == "MODEL" {
                let has_tools = v.get("tool_calls").and_then(|tc| tc.as_array()).map_or(false, |a| !a.is_empty());
                if !has_tools {
                    let content_str = v["content"].as_str().unwrap_or("");
                    if is_human_assistant_reply(content_str) {
                        let cleaned = clean_summary_for_speech(content_str);
                        if !cleaned.is_empty() && !cleaned.contains("Command exited") {
                            return Some(cleaned);
                        }
                    }
                }
            }
        }
    }
    None
}

#[derive(Debug, PartialEq, Eq)]
pub enum AntigravityIntent {
    Status,
    LastPrompt,
    SendPrompt(String),
    ExplainAntigravity,
}

pub fn detect_antigravity_intent(text: &str) -> Option<AntigravityIntent> {
    let lower: String = text
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c.is_whitespace() { c } else { ' ' })
        .collect();
    let norm = lower.split_whitespace().collect::<Vec<_>>().join(" ");
    if norm.is_empty() {
        return None;
    }

    let is_ag = norm.contains("antigravity") || norm.contains("anti gravity") || norm.contains("antigality");
    let is_prompt_query = norm.contains("last prompt")
        || norm.contains("last result")
        || norm.contains("last task")
        || norm.contains("last output")
        || norm.contains("last reply")
        || norm.contains("last response")
        || norm.contains("what was the last prompt")
        || norm.contains("whats the last prompt")
        || norm.contains("what did antigravity say")
        || norm.contains("what did it say")
        || norm.contains("what did antigravity reply")
        || norm.contains("what was the last antigravity reply")
        || norm.contains("tell me what antigravity said")
        || norm.contains("read the last antigravity reply")
        || norm.contains("read antigravity logs")
        || norm.contains("read the antigravity logs")
        || norm.contains("antigality wizard")
        || norm.contains("antigravity wizard");

    if !is_ag && !is_prompt_query {
        return None;
    }

    let padded = format!(" {} ", norm);

    // 1. Check for last prompt / last reply / last result first
    if padded.contains(" last prompt ")
        || padded.contains(" last result ")
        || padded.contains(" last task ")
        || padded.contains(" last output ")
        || padded.contains(" last reply ")
        || padded.contains(" last response ")
        || padded.contains(" last turn ")
        || padded.contains(" last work ")
        || padded.contains(" what did antigravity do ")
        || padded.contains(" what did it do ")
        || padded.contains(" what did antigravity say ")
        || padded.contains(" what did antigravity reply ")
        || padded.contains(" what did it say ")
        || padded.contains(" what did it reply ")
        || padded.contains(" what was the last antigravity reply ")
        || padded.contains(" tell me what antigravity said ")
        || padded.contains(" read the last antigravity reply ")
        || padded.contains(" read antigravity reply ")
        || padded.contains(" read antigravity logs ")
        || padded.contains(" read the antigravity logs ")
        || padded.contains(" what antigravity said ")
        || padded.contains(" antigality wizard ")
        || padded.contains(" antigravity wizard ")
        || (padded.contains(" last ") && (padded.contains(" antigravity ") || padded.contains(" anti gravity ")))
        || ((padded.contains(" what was ") || padded.contains(" whats ") || padded.contains(" what is ")) && (padded.contains(" prompt ") || padded.contains(" reply ") || padded.contains(" response ")))
    {
        return Some(AntigravityIntent::LastPrompt);
    }

    // 2. Check for status ("what is antigravity doing", "is it finished", etc.)
    if padded.contains(" status ")
        || padded.contains(" doing ")
        || padded.contains(" working ")
        || padded.contains(" progress ")
        || padded.contains(" running ")
        || padded.contains(" is done ")
        || padded.contains(" finished ")
    {
        return Some(AntigravityIntent::Status);
    }

    // 3. Explain Antigravity
    if padded.contains(" what is ")
        || padded.contains(" fix ")
        || padded.contains(" who is ")
        || padded.contains(" clarify ")
        || padded.contains(" meaning of ")
    {
        return Some(AntigravityIntent::ExplainAntigravity);
    }

    // 4. Send prompt to Antigravity
    if padded.contains(" prompt ") || padded.contains(" tell antigravity ") || padded.contains(" ask antigravity ") || padded.contains(" give ") || padded.contains(" send ") {
        // Extract prompt part after keywords
        let keywords = [
            "give antigravity a prompt to ",
            "give antigravity prompt to ",
            "send prompt to antigravity to ",
            "tell antigravity to ",
            "ask antigravity to ",
            "prompt antigravity to ",
            "prompt antigravity ",
            "tell antigravity ",
            "ask antigravity ",
        ];
        for kw in keywords {
            if let Some(pos) = lower.find(kw) {
                let prompt_text = text[pos + kw.len()..].trim();
                if !prompt_text.is_empty() {
                    return Some(AntigravityIntent::SendPrompt(prompt_text.to_string()));
                }
            }
        }
        return Some(AntigravityIntent::SendPrompt("".to_string()));
    }

    Some(AntigravityIntent::ExplainAntigravity)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detect_antigravity_intent() {
        assert_eq!(
            detect_antigravity_intent("What was the last prompt on antigravity?"),
            Some(AntigravityIntent::LastPrompt)
        );
        assert_eq!(
            detect_antigravity_intent("what was the last antigravity reply to me"),
            Some(AntigravityIntent::LastPrompt)
        );
        assert_eq!(
            detect_antigravity_intent("what did antigravity say"),
            Some(AntigravityIntent::LastPrompt)
        );
        assert_eq!(
            detect_antigravity_intent("tell me what antigravity said"),
            Some(AntigravityIntent::LastPrompt)
        );
        assert_eq!(
            detect_antigravity_intent("read the last antigravity reply"),
            Some(AntigravityIntent::LastPrompt)
        );
        assert_eq!(
            detect_antigravity_intent("What's the last Antigality Wizard?"),
            Some(AntigravityIntent::LastPrompt)
        );
        assert_eq!(
            detect_antigravity_intent("What was the last prompt?"),
            Some(AntigravityIntent::LastPrompt)
        );
        assert_eq!(
            detect_antigravity_intent("fix this anti-gravity completion"),
            Some(AntigravityIntent::ExplainAntigravity)
        );
        assert_eq!(
            detect_antigravity_intent("what is antigravity doing right now?"),
            Some(AntigravityIntent::Status)
        );
        assert_eq!(
            detect_antigravity_intent("tell antigravity to run the build"),
            Some(AntigravityIntent::SendPrompt("run the build".to_string()))
        );
    }
}

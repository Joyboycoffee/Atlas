//! Groq ultra-fast STT + LLM brain with automatic on-demand local RTX 3070 Vulkan fallback.

use crate::ha::HaClient;
use serde_json::{json, Value};
use std::os::windows::process::CommandExt;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const CREATE_NO_WINDOW: u32 = 0x08000000;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum AiMode {
    FastCloud, // 0 MB idle RAM, ~0.7s Groq roundtrip, auto-fallback local
    LocalGpu,  // RTX 3070 Vulkan Qwen3-4B (auto-unloads quickly after idle)
}

pub struct LocalLlmManager {
    pub server_exe: String,
    pub model_path: String,
    pub port: u16,
    pub idle_secs: u64,
    proc: Mutex<Option<Child>>,
    last_used: Mutex<Instant>,
}

impl LocalLlmManager {
    pub fn new(server_exe: String, model_path: String, port: u16, idle_secs: u64) -> Self {
        Self {
            server_exe,
            model_path,
            port,
            idle_secs,
            proc: Mutex::new(None),
            last_used: Mutex::new(Instant::now()),
        }
    }

    pub fn is_running(&self) -> bool {
        let mut g = self.proc.lock().unwrap();
        if let Some(ref mut ch) = *g {
            match ch.try_wait() {
                Ok(None) => return true,
                _ => *g = None,
            }
        }
        false
    }

    pub fn wait_ready(&self, timeout_secs: u64) -> bool {
        {
            *self.last_used.lock().unwrap() = Instant::now();
            let mut g = self.proc.lock().unwrap();
            let alive = match *g {
                Some(ref mut c) => matches!(c.try_wait(), Ok(None)),
                None => false,
            };
            if !alive {
                let child = Command::new(&self.server_exe)
                    .args([
                        "-m", &self.model_path,
                        "-dev", "Vulkan0",
                        "-ngl", "99",
                        "-fa", "on",
                        "-c", "4096",
                        "--jinja",
                        "--reasoning", "off",
                        "--no-webui",
                        "--host", "127.0.0.1",
                        "--port", &self.port.to_string(),
                    ])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .creation_flags(CREATE_NO_WINDOW)
                    .spawn();
                match child {
                    Ok(c) => *g = Some(c),
                    Err(_) => return false,
                }
            }
        }

        let url = format!("http://127.0.0.1:{}/health", self.port);
        let deadline = Instant::now() + Duration::from_secs(timeout_secs);
        while Instant::now() < deadline {
            if let Ok(r) = ureq::get(&url).timeout(Duration::from_millis(500)).call() {
                if r.status() == 200 {
                    *self.last_used.lock().unwrap() = Instant::now();
                    return true;
                }
            }
            if !self.is_running() {
                return false;
            }
            std::thread::sleep(Duration::from_millis(120));
        }
        false
    }

    pub fn maybe_unload_if_idle(&self) -> bool {
        if self.idle_secs == 0 || !self.is_running() {
            return false;
        }
        let elapsed = self.last_used.lock().unwrap().elapsed();
        if elapsed >= Duration::from_secs(self.idle_secs) {
            self.unload_now();
            return true;
        }
        false
    }

    pub fn unload_now(&self) {
        let mut g = self.proc.lock().unwrap();
        if let Some(mut c) = g.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

pub fn groq_stt(groq_key: &str, wav_bytes: &[u8]) -> Result<String, String> {
    if groq_key.is_empty() {
        return Err("Missing GROQ_API_KEY".into());
    }
    let boundary = "----AtlasWavBoundary987654";
    let mut body = Vec::with_capacity(wav_bytes.len() + 512);
    let append_field = |buf: &mut Vec<u8>, name: &str, val: &str| {
        buf.extend_from_slice(format!("--{}\r\nContent-Disposition: form-data; name=\"{}\"\r\n\r\n{}\r\n", boundary, name, val).as_bytes());
    };
    append_field(&mut body, "model", "whisper-large-v3-turbo");
    append_field(&mut body, "language", "en");
    append_field(&mut body, "response_format", "json");
    body.extend_from_slice(format!("--{}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"speech.wav\"\r\nContent-Type: audio/wav\r\n\r\n", boundary).as_bytes());
    body.extend_from_slice(wav_bytes);
    body.extend_from_slice(format!("\r\n--{}--\r\n", boundary).as_bytes());

    let r = ureq::post("https://api.groq.com/openai/v1/audio/transcriptions")
        .set("Authorization", &format!("Bearer {}", groq_key))
        .set("Content-Type", &format!("multipart/form-data; boundary={}", boundary))
        .timeout(Duration::from_secs(12))
        .send_bytes(&body)
        .map_err(|e| format!("Groq STT HTTP error: {}", e))?;

    let v: Value = r.into_json().map_err(|e| e.to_string())?;
    let raw = v["text"].as_str().unwrap_or("").trim();
    Ok(strip_wake_prefix(raw))
}

pub fn strip_wake_prefix(text: &str) -> String {
    let lower = text.to_ascii_lowercase();
    let prefixes = [
        "hey atlas,", "hey atlas.", "hey atlas ", "hi atlas,", "hi atlas ",
        "atlas,", "atlas.", "atlas:", "atlas ",
        "he at last,", "he at last ", "at last,", "at last ",
    ];
    for p in prefixes {
        if lower.starts_with(p) {
            let trimmed = text[p.len()..].trim_start_matches(|c: char| c == ',' || c == '.' || c == ':' || c == ' ');
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }
    text.to_string()
}

pub struct AtlasBrain {
    pub groq_key: String,
    pub ha: HaClient,
    pub local_llm: Arc<LocalLlmManager>,
    pub mode: AiMode,
    history: Vec<Value>,
    last_turn: Instant,
    pub pending_goodnight: bool,
    pub last_backend: String,
}

impl AtlasBrain {
    pub fn new(groq_key: String, ha: HaClient, local_llm: Arc<LocalLlmManager>, mode: AiMode) -> Self {
        Self {
            groq_key,
            ha,
            local_llm,
            mode,
            history: Vec::new(),
            last_turn: Instant::now() - Duration::from_secs(300),
            pending_goodnight: false,
            last_backend: "none".into(),
        }
    }

    fn tools(&self) -> Value {
        let mut arr = Vec::new();
        if self.ha.enabled() {
            arr.push(json!({
                "type": "function",
                "function": {
                    "name": "ha_call_service",
                    "description": "Control a Home Assistant device (examples: switch/turn_on, switch/turn_off, fan/turn_on, fan/turn_off, fan/set_percentage, media_player/turn_off).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "domain": {"type": "string", "description": "Domain like switch, fan, light, media_player"},
                            "service": {"type": "string", "description": "Service like turn_on, turn_off, toggle, set_percentage"},
                            "entity_id": {"type": "string", "description": "Exact entity_id from Controllable devices"},
                            "data": {"type": "object", "description": "Optional payload like {\"percentage\": 50}"}
                        },
                        "required": ["domain", "service", "entity_id"]
                    }
                }
            }));
        }
        arr.push(json!({
            "type": "function",
            "function": {
                "name": "good_night",
                "description": "Run the Good Night shutdown routine when the user explicitly says good night: arms a 10-second cancellable PC shutdown countdown and powers off the HP home server.",
                "parameters": {"type": "object", "properties": {}}
            }
        }));
        Value::Array(arr)
    }

    fn chat_completion(&self, backend: &str, messages: &[Value], tools: Option<&Value>, max_tokens: u32) -> Result<Value, String> {
        let (url, auth, model) = if backend == "local" {
            if !self.local_llm.wait_ready(15) {
                return Err("Local RTX llama-server failed to start".into());
            }
            (format!("http://127.0.0.1:{}/v1/chat/completions", self.local_llm.port), None, "Qwen3-4B-Instruct")
        } else {
            if self.groq_key.is_empty() {
                return Err("No GROQ_API_KEY".into());
            }
            ("https://api.groq.com/openai/v1/chat/completions".to_string(), Some(format!("Bearer {}", self.groq_key)), "qwen/qwen3.8-27b")
        };

        let mut body = json!({
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.25,
        });
        if let Some(t) = tools {
            body["tools"] = t.clone();
        }

        let mut req = ureq::post(&url)
            .set("Content-Type", "application/json")
            .timeout(Duration::from_secs(15));
        if let Some(ref a) = auth {
            req = req.set("Authorization", a);
        }

        let r = req.send_json(body).map_err(|e| format!("{} error: {}", backend, e))?;
        let v: Value = r.into_json().map_err(|e| e.to_string())?;
        if backend == "local" {
            *self.local_llm.last_used.lock().unwrap() = Instant::now();
        }
        Ok(v["choices"][0]["message"].clone())
    }

    fn run_tool(&mut self, name: &str, args: &Value) -> Value {
        if name == "good_night" {
            self.pending_goodnight = true;
            return json!({"ok": true, "pc_timer_seconds": 10, "server_poweroff": true});
        }
        if name == "ha_call_service" {
            let d = args["domain"].as_str().unwrap_or("");
            let s = args["service"].as_str().unwrap_or("");
            let e = args["entity_id"].as_str().unwrap_or("");
            let data = if args["data"].is_object() { Some(&args["data"]) } else { None };
            return self.ha.call_service(d, s, e, data);
        }
        json!({"ok": false, "error": format!("Unknown tool {}", name)})
    }

    pub fn ask(&mut self, user_text: &str) -> Result<String, String> {
        if self.last_turn.elapsed() > Duration::from_secs(120) {
            self.history.clear();
        }

        let now_str = HaClient::now_ist_string();
        let ha_state = self.ha.get_summary();
        let ha_block = if ha_state.is_empty() {
            "\nLive Home Assistant context: UNAVAILABLE (never invent sensor numbers, bills, forecasts, or entity_ids).".to_string()
        } else {
            format!("\nLive Home Assistant context (ONLY cite exact numbers/times/entities from here):\n{}", ha_state)
        };

        let sys_prompt = format!(
            "You are Atlas, Gourav's sharp, fast, helpful male personal assistant on his Windows PC. \
            Current local date and time (IST) is {}.{}\n\
            STRICT RULES:\n\
            1. Use exact entity_ids from Controllable devices when calling ha_call_service.\n\
            2. NEVER invent bills, units, temperatures, weather, or sunrise/sunset times.\n\
            3. Only confirm tool actions actually executed.\n\
            4. Reply in 1 to 2 clear natural spoken sentences. Never say entity_ids aloud. \
            Keep clock times like 6:59 AM as digits and write symbols in words (rupees, percent, degrees Celsius). \
            No markdown, bullet points, asterisks, emojis, or thinking tags.",
            now_str, ha_block
        );

        let mut messages = vec![json!({"role": "system", "content": sys_prompt})];
        let start = self.history.len().saturating_sub(6);
        messages.extend_from_slice(&self.history[start..]);
        messages.push(json!({"role": "user", "content": user_text}));
        let tools = self.tools();

        let order = match self.mode {
            AiMode::FastCloud => ["groq", "local"],
            AiMode::LocalGpu => ["local", "groq"],
        };

        let mut last_err = String::new();
        for backend in order {
            match self.chat_completion(backend, &messages, Some(&tools), 320) {
                Ok(mut msg) => {
                    if let Some(tcs) = msg["tool_calls"].as_array().cloned() {
                        let mut convo = messages.clone();
                        convo.push(msg.clone());
                        for tc in tcs {
                            let fname = tc["function"]["name"].as_str().unwrap_or("");
                            let raw_args = tc["function"]["arguments"].as_str().unwrap_or("{}");
                            let parsed: Value = serde_json::from_str(raw_args).unwrap_or(json!({}));
                            let res = self.run_tool(fname, &parsed);
                            println!("[{}] Tool {}({}) -> {}", backend, fname, parsed, res);
                            convo.push(json!({
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "content": res.to_string(),
                            }));
                        }
                        match self.chat_completion(backend, &convo, None, 220) {
                            Ok(m2) => msg = m2,
                            Err(e) => {
                                last_err = e;
                                continue;
                            }
                        }
                    }

                    let raw_reply = msg["content"].as_str().unwrap_or("");
                    let reply = clean_reply(raw_reply);
                    if !reply.is_empty() {
                        self.last_backend = backend.to_string();
                        self.history.push(json!({"role": "user", "content": user_text}));
                        self.history.push(json!({"role": "assistant", "content": reply}));
                        self.last_turn = Instant::now();
                        return Ok(reply);
                    }
                }
                Err(e) => {
                    println!("[{}] LLM attempt failed: {}", backend, e);
                    last_err = e;
                }
            }
        }
        Err(format!("All AI backends failed: {}", last_err))
    }
}

fn clean_reply(s: &str) -> String {
    let mut out = s.to_string();
    // Strip any accidental <think>...</think>
    while let (Some(a), Some(b)) = (out.find("<think>"), out.find("</think>")) {
        if b > a {
            out.replace_range(a..b + 8, "");
        } else {
            break;
        }
    }
    out.replace("**", "")
        .replace('`', "")
        .replace('₹', " rupees")
        .replace("°C", " degrees Celsius")
        .replace('%', " percent")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

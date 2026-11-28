//! Pure Groq ultra-fast STT + smart conversational brain for Jarvis with HA and PC control.

use crate::ha::HaClient;
use crate::pc::execute_pc_action;
use serde_json::{json, Value};
use std::time::{Duration, Instant};

pub fn groq_stt(groq_key: &str, wav_bytes: &[u8]) -> Result<String, String> {
    if groq_key.is_empty() {
        return Err("Missing GROQ_API_KEY".into());
    }
    let boundary = "----JarvisWavBoundary987654";
    let mut body = Vec::with_capacity(wav_bytes.len() + 512);
    let append_field = |buf: &mut Vec<u8>, name: &str, val: &str| {
        buf.extend_from_slice(
            format!(
                "--{}\r\nContent-Disposition: form-data; name=\"{}\"\r\n\r\n{}\r\n",
                boundary, name, val
            )
            .as_bytes(),
        );
    };
    append_field(&mut body, "model", "whisper-large-v3-turbo");
    append_field(&mut body, "language", "en");
    append_field(&mut body, "response_format", "json");
    body.extend_from_slice(
        format!(
            "--{}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"speech.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
            boundary
        )
        .as_bytes(),
    );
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

pub fn detect_advanced_mode_intent(text: &str) -> Option<(bool, bool)> {
    let cleaned: String = text
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c.is_whitespace() { c } else { ' ' })
        .collect();
    let norm = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    if norm.is_empty() {
        return None;
    }

    let question_prefixes = [
        "what ",
        "why ",
        "how ",
        "when ",
        "where ",
        "who ",
        "is advanced",
        "is advance",
        "are you in advanced",
        "are you in advance",
        "do you have advanced",
        "explain ",
    ];
    if question_prefixes.iter().any(|q| norm.starts_with(q)) {
        return None;
    }

    let padded = format!(" {} ", norm);
    let mode_nouns = [
        "advanced mode",
        "advance mode",
        "live conversation mode",
        "live conversation",
        "live mode",
        "continuous mode",
        "conversation mode",
        "hands free mode",
        "endless mode",
    ];
    let has_noun = mode_nouns.iter().any(|n| padded.contains(&format!(" {} ", n)));

    let standby_phrases = [
        "go back to standby",
        "return to standby",
        "back to standby",
        "standby mode",
        "wake word mode",
        "back to wake word",
        "normal mode",
    ];
    let is_standby = standby_phrases
        .iter()
        .any(|p| padded.contains(&format!(" {} ", p)));

    let off_cues = [
        "turn off",
        "switch off",
        "shut off",
        "shut down",
        "disable",
        "deactivate",
        "exit",
        "stop",
        "leave",
        "quit",
        "close",
        "end",
        "cancel",
    ];
    let on_cues = [
        "turn on",
        "switch on",
        "enable",
        "activate",
        "start",
        "enter",
        "begin",
    ];

    let has_off = is_standby
        || (has_noun
            && (off_cues.iter().any(|c| padded.contains(&format!(" {} ", c)))
                || padded.contains(" mode off ")
                || norm.ends_with(" off")));
    let has_on = !has_off
        && has_noun
        && (on_cues.iter().any(|c| padded.contains(&format!(" {} ", c)))
            || padded.contains(" mode on ")
            || norm.ends_with(" on"));

    let enabled = if has_off {
        false
    } else if has_on {
        true
    } else {
        return None;
    };

    let has_compound = padded.contains(" and ")
        || padded.contains(" then ")
        || padded.contains(" also ")
        || padded.contains(" plus ");
    let noise_words = [
        "hey", "hi", "jarvis", "please", "can", "could", "would", "will", "you", "the", "to",
        "for", "me", "now", "right", "just", "okay", "ok", "alright", "actually",
    ];
    let core_count = norm
        .split_whitespace()
        .filter(|w| !noise_words.contains(w))
        .count();
    let standalone = !has_compound && core_count <= 5;
    Some((enabled, standalone))
}

pub fn strip_wake_prefix(text: &str) -> String {
    let lower = text.to_ascii_lowercase();
    let prefixes = [
        "hey, jarvis,",
        "hey, jarvis.",
        "hey, jarvis ",
        "hey jarvis,",
        "hey jarvis.",
        "hey jarvis:",
        "hey jarvis!",
        "hey jarvis ",
        "hi jarvis,",
        "hi jarvis ",
        "jarvis,",
        "jarvis.",
        "jarvis:",
        "jarvis!",
        "jarvis ",
    ];
    for p in prefixes {
        if lower.starts_with(p) {
            let trimmed = text[p.len()..].trim_start_matches(|c: char| {
                c == ',' || c == '.' || c == ':' || c == '!' || c == ' '
            });
            return trimmed.to_string();
        }
    }
    text.to_string()
}

pub struct JarvisBrain {
    pub groq_key: String,
    pub ha: HaClient,
    history: Vec<Value>,
    last_turn: Instant,
    pub pending_goodnight: bool,
    pub pending_advanced_mode: Option<bool>,
    pub advanced_mode_active: bool,
    pub last_backend: String,
}

impl JarvisBrain {
    pub fn new(groq_key: String, ha: HaClient) -> Self {
        Self {
            groq_key,
            ha,
            history: Vec::new(),
            last_turn: Instant::now() - Duration::from_secs(300),
            pending_goodnight: false,
            pending_advanced_mode: None,
            advanced_mode_active: false,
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
                    "description": "Control a Home Assistant smart-home device (examples: switch/turn_on, switch/turn_off, fan/turn_on, fan/turn_off, fan/set_percentage, media_player/turn_off).",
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
                "name": "pc_control",
                "description": "Control Gourav's Windows PC safely: open games & apps, inspect sound devices & switch default speaker/headphones or set volume, inspect/toggle Bluetooth & Wi-Fi & connect Wi-Fi, inspect HID/USB devices, adjust window transparency/always-on-top or Windows UI transparency, lock/turn off screen, schedule/cancel shutdown, or read live PC stats. NEVER closes games.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": [
                                "list_apps", "open_app", "close_app", "open_url", "web_search", "youtube_search",
                                "audio_status", "set_audio_device", "set_volume", "volume_up", "volume_down", "volume_mute",
                                "media_play_pause", "media_next", "media_prev", "media_stop",
                                "bluetooth_status", "bluetooth_on", "bluetooth_off",
                                "wifi_status", "wifi_on", "wifi_off", "wifi_connect", "wifi_disconnect",
                                "hid_status",
                                "list_windows", "set_window_transparency", "system_transparency",
                                "pin_window", "focus_window", "minimize_window", "maximize_window", "show_desktop",
                                "lock_screen", "screen_off", "shutdown", "restart", "cancel_shutdown", "pc_stats"
                            ]
                        },
                        "target": {"type": "string", "description": "App/game name, audio device substring (e.g. 'realtek', 'usb'), URL, search query, Wi-Fi SSID, window title/exe or 'foreground'."},
                        "value": {"type": "string", "description": "Optional value: volume '0'..'100', transparency percent '15'..'100', 'on'/'off', or volume steps."}
                    },
                    "required": ["action"]
                }
            }
        }));
        arr.push(json!({
            "type": "function",
            "function": {
                "name": "set_advanced_mode",
                "description": "Enable or disable continuous live conversation mode (Advanced Mode) so Gourav can talk freely without repeating the Jarvis wake word. Call enabled=true when he asks to turn on/start advanced or live conversation mode, and enabled=false when he asks to turn off/exit/stop advanced mode.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "enabled": {"type": "boolean"}
                    },
                    "required": ["enabled"]
                }
            }
        }));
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

    fn chat_completion(
        &self,
        model: &str,
        messages: &[Value],
        tools: Option<&Value>,
        max_tokens: u32,
    ) -> Result<Value, String> {
        if self.groq_key.is_empty() {
            return Err("No GROQ_API_KEY".into());
        }
        let mut body = json!({
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.25,
        });
        if let Some(t) = tools {
            body["tools"] = t.clone();
        }

        let r = ureq::post("https://api.groq.com/openai/v1/chat/completions")
            .set("Content-Type", "application/json")
            .set("Authorization", &format!("Bearer {}", self.groq_key))
            .timeout(Duration::from_secs(15))
            .send_json(body)
            .map_err(|e| format!("groq ({}) error: {}", model, e))?;

        let v: Value = r.into_json().map_err(|e| e.to_string())?;
        Ok(v["choices"][0]["message"].clone())
    }

    fn run_tool(&mut self, name: &str, args: &Value) -> Value {
        if name == "good_night" {
            self.pending_goodnight = true;
            return json!({"ok": true, "pc_timer_seconds": 10, "server_poweroff": true});
        }
        if name == "set_advanced_mode" {
            let enabled = args["enabled"].as_bool().unwrap_or(true);
            self.pending_advanced_mode = Some(enabled);
            return json!({"ok": true, "advanced_mode": enabled});
        }
        if name == "ha_call_service" {
            let d = args["domain"].as_str().unwrap_or("");
            let s = args["service"].as_str().unwrap_or("");
            let e = args["entity_id"].as_str().unwrap_or("");
            let data = if args["data"].is_object() {
                Some(&args["data"])
            } else {
                None
            };
            return self.ha.call_service(d, s, e, data);
        }
        if name == "pc_control" {
            let act = args["action"].as_str().unwrap_or("");
            let tgt = args["target"].as_str();
            let val = args["value"].as_str();
            return execute_pc_action(act, tgt, val);
        }
        json!({"ok": false, "error": format!("Unknown tool {}", name)})
    }

    pub fn ask(&mut self, user_text: &str) -> Result<String, String> {
        let hist_ttl = if self.advanced_mode_active {
            Duration::from_secs(900)
        } else {
            Duration::from_secs(240)
        };
        if self.last_turn.elapsed() > hist_ttl {
            self.history.clear();
        }

        let detected_adv = detect_advanced_mode_intent(user_text);
        if let Some((enabled, standalone)) = detected_adv {
            self.pending_advanced_mode = Some(enabled);
            self.advanced_mode_active = enabled;
            if standalone {
                let reply = if enabled {
                    "Advanced mode is on. Talk freely without the wake word.".to_string()
                } else {
                    "Advanced mode is off. Say Jarvis or Hey Jarvis whenever you need me.".to_string()
                };
                self.last_backend = "local-intent".into();
                self.history.push(json!({"role": "user", "content": user_text}));
                self.history.push(json!({"role": "assistant", "content": reply}));
                self.last_turn = Instant::now();
                return Ok(reply);
            }
        }

        let now_str = HaClient::now_ist_string();
        let ha_state = self.ha.get_summary();
        let ha_block = if ha_state.is_empty() {
            "\nLive Home Assistant context: UNAVAILABLE (never invent sensor numbers, bills, forecasts, or entity_ids).".to_string()
        } else {
            format!(
                "\nLive Home Assistant context (ONLY cite exact numbers/times/entities from here):\n{}",
                ha_state
            )
        };

        let mode_note = match detected_adv {
            Some((false, _)) => "STATE UPDATE: Advanced Mode has JUST been turned OFF per Gourav's command; confirm briefly and handle the rest of his request.",
            Some((true, _)) => "STATE UPDATE: Advanced Mode has JUST been turned ON per Gourav's command; confirm briefly and handle the rest of his request.",
            None if self.advanced_mode_active => "LIVE CONVERSATION (ADVANCED MODE) IS ACTIVE: Gourav does not need the wake word right now and is talking continuously; respond naturally like a live partner and handle commands immediately.",
            None => "Standby wake mode is active (Gourav can say 'Hey Jarvis, turn on advanced mode' anytime for hands-free live conversation).",
        };

        let sys_prompt = format!(
            "You are Jarvis, Gourav's sharp, witty, ultra-fast male AI assistant. \
            HARDWARE & RUNTIME IDENTITY (CRITICAL FACTS): You run natively on Gourav's Windows Desktop PC ('Gourav-PC', Ryzen 5 7600X, RTX 3070, LAN 192.168.1.69) as jarvis.exe — you do NOT run on his HP laptop! His HP laptop (192.168.1.50) only hosts Home Assistant, go2rtc camera relay, and Cloudflare Tunnel, which you control remotely over the LAN. \
            About Gourav: he lives in Shimla, Himachal Pradesh; his sister's name is Parut; he uses an NFC Command Deck on his PC. \
            {} \
            Current local date and time (IST) is {}.{}\n\
            STRICT RULES:\n\
            1. Use ha_call_service for Home Assistant devices with exact entity_ids from Controllable devices.\n\
            2. Use pc_control for Windows PC tasks: launching games/apps (check list_apps if unsure), switching sound devices (check audio_status if unsure), volume/media, Bluetooth/Wi-Fi, HID devices, window or system transparency, screen lock/off, or pc_stats. NEVER attempt to close games.\n\
            3. CRITICAL: NEVER claim Advanced Mode is on or off in text without calling set_advanced_mode(enabled=true/false) in that turn — text alone does not switch modes.\n\
            4. NEVER invent bills, units, temperatures, weather, or sunrise/sunset times.\n\
            5. Only confirm actions whose tool result returned ok=true; report the real reason cleanly if ok=false.\n\
            6. Reply in 1 to 3 clear natural spoken sentences. Never say entity_ids aloud. \
            Keep clock times like 6:59 AM as digits and write symbols in words (rupees, percent, degrees Celsius). \
            No markdown, bullet points, asterisks, emojis, or thinking tags.",
            mode_note, now_str, ha_block
        );

        let mut messages = vec![json!({"role": "system", "content": sys_prompt})];
        let keep = if self.advanced_mode_active { 16 } else { 8 };
        let start = self.history.len().saturating_sub(keep);
        messages.extend_from_slice(&self.history[start..]);
        messages.push(json!({"role": "user", "content": user_text}));
        let tools = self.tools();

        let models = ["qwen/qwen3.8-27b", "llama-3.3-70b-versatile", "openai/gpt-oss-20b"];
        let mut last_err = String::new();
        for model in models {
            let mut convo = messages.clone();
            let mut ok_msg: Option<Value> = None;
            for step in 0..3 {
                let pass_tools = if step < 2 { Some(&tools) } else { None };
                match self.chat_completion(model, &convo, pass_tools, 340) {
                    Ok(msg) => {
                        if let Some(tcs) = msg["tool_calls"].as_array().cloned() {
                            if tcs.is_empty() {
                                ok_msg = Some(msg);
                                break;
                            }
                            convo.push(msg.clone());
                            for tc in tcs {
                                let fname = tc["function"]["name"].as_str().unwrap_or("");
                                let raw_args = tc["function"]["arguments"].as_str().unwrap_or("{}");
                                let parsed: Value = serde_json::from_str(raw_args).unwrap_or(json!({}));
                                let res = self.run_tool(fname, &parsed);
                                println!("[{}] Tool {}({}) -> {}", model, fname, parsed, res);
                                convo.push(json!({
                                    "role": "tool",
                                    "tool_call_id": tc["id"],
                                    "content": res.to_string(),
                                }));
                            }
                            continue;
                        }
                        ok_msg = Some(msg);
                        break;
                    }
                    Err(e) => {
                        println!("[{}] Groq model failed: {}", model, e);
                        last_err = e;
                        break;
                    }
                }
            }

            if let Some(msg) = ok_msg {
                let raw_reply = msg["content"].as_str().unwrap_or("");
                let reply = clean_reply(raw_reply);
                if !reply.is_empty() {
                    if self.pending_advanced_mode.is_none() && self.advanced_mode_active {
                        let rl = reply.to_ascii_lowercase();
                        if rl.contains("advanced mode is off")
                            || rl.contains("advanced mode is now off")
                            || rl.contains("advanced mode is already off")
                            || rl.contains("advance mode is off")
                            || rl.contains("returning to wake word")
                            || rl.contains("back to standby")
                        {
                            self.pending_advanced_mode = Some(false);
                            self.advanced_mode_active = false;
                        }
                    }
                    self.last_backend = format!("groq:{}", model);
                    self.history.push(json!({"role": "user", "content": user_text}));
                    self.history.push(json!({"role": "assistant", "content": reply}));
                    self.last_turn = Instant::now();
                    return Ok(reply);
                }
            }
        }
        Err(format!("Groq models failed: {}", last_err))
    }
}

fn clean_reply(s: &str) -> String {
    let mut out = s.to_string();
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

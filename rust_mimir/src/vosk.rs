//! FFI bindings to libvosk.dll for fast offline "Hey Mimir" wake-word spotting.

use libloading::Library;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_float, c_int};
use std::path::Path;

#[repr(C)]
pub struct VoskModel {
    _private: [u8; 0],
}

#[repr(C)]
pub struct VoskRecognizer {
    _private: [u8; 0],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WakeHit {
    pub tag: String,
    pub has_trailing_speech: bool,
}

type FnSetLogLevel = unsafe extern "C" fn(c_int);
type FnModelNew = unsafe extern "C" fn(*const c_char) -> *mut VoskModel;
type FnModelFree = unsafe extern "C" fn(*mut VoskModel);
type FnRecNew = unsafe extern "C" fn(*mut VoskModel, c_float) -> *mut VoskRecognizer;
type FnRecNewGrm = unsafe extern "C" fn(*mut VoskModel, c_float, *const c_char) -> *mut VoskRecognizer;
type FnRecSetWords = unsafe extern "C" fn(*mut VoskRecognizer, c_int);
type FnRecFree = unsafe extern "C" fn(*mut VoskRecognizer);
type FnAcceptWaveformS = unsafe extern "C" fn(*mut VoskRecognizer, *const i16, c_int) -> c_int;
type FnResult = unsafe extern "C" fn(*mut VoskRecognizer) -> *const c_char;
type FnPartialResult = unsafe extern "C" fn(*mut VoskRecognizer) -> *const c_char;
type FnReset = unsafe extern "C" fn(*mut VoskRecognizer);

pub struct VoskWakeSpotter {
    _deps: Vec<Library>,
    _lib: Library,
    model: *mut VoskModel,
    rec: *mut VoskRecognizer,
    offline_rec: *mut VoskRecognizer,
    fn_model_free: FnModelFree,
    fn_rec_new: FnRecNew,
    fn_rec_free: FnRecFree,
    fn_accept_s: FnAcceptWaveformS,
    fn_result: FnResult,
    fn_final_result: FnResult,
    fn_partial: FnPartialResult,
    fn_reset: FnReset,
    partial_streak: u8,
}

unsafe impl Send for VoskWakeSpotter {}

impl VoskWakeSpotter {
    pub fn new(dll_dir: &Path, model_dir: &Path) -> Result<Self, String> {
        let mut deps = Vec::new();
        for dep in ["libwinpthread-1.dll", "libgcc_s_seh-1.dll", "libstdc++-6.dll"] {
            let p = dll_dir.join(dep);
            if p.exists() {
                if let Ok(l) = unsafe { Library::new(&p) } {
                    deps.push(l);
                }
            }
        }
        let vosk_path = dll_dir.join("libvosk.dll");
        let lib = unsafe { Library::new(&vosk_path) }
            .map_err(|e| format!("Failed loading {}: {}", vosk_path.display(), e))?;

        let fn_set_log: FnSetLogLevel = unsafe { *lib.get::<FnSetLogLevel>(b"vosk_set_log_level\0").map_err(|e| e.to_string())? };
        let fn_model_new: FnModelNew = unsafe { *lib.get::<FnModelNew>(b"vosk_model_new\0").map_err(|e| e.to_string())? };
        let fn_model_free: FnModelFree = unsafe { *lib.get::<FnModelFree>(b"vosk_model_free\0").map_err(|e| e.to_string())? };
        let fn_rec_new: FnRecNew = unsafe { *lib.get::<FnRecNew>(b"vosk_recognizer_new\0").map_err(|e| e.to_string())? };
        let fn_rec_new_grm: FnRecNewGrm = unsafe { *lib.get::<FnRecNewGrm>(b"vosk_recognizer_new_grm\0").map_err(|e| e.to_string())? };
        let fn_set_words: FnRecSetWords = unsafe { *lib.get::<FnRecSetWords>(b"vosk_recognizer_set_words\0").map_err(|e| e.to_string())? };
        let fn_rec_free: FnRecFree = unsafe { *lib.get::<FnRecFree>(b"vosk_recognizer_free\0").map_err(|e| e.to_string())? };
        let fn_accept_s: FnAcceptWaveformS = unsafe { *lib.get::<FnAcceptWaveformS>(b"vosk_recognizer_accept_waveform_s\0").map_err(|e| e.to_string())? };
        let fn_result: FnResult = unsafe { *lib.get::<FnResult>(b"vosk_recognizer_result\0").map_err(|e| e.to_string())? };
        let fn_final_result: FnResult = unsafe { *lib.get::<FnResult>(b"vosk_recognizer_final_result\0").map_err(|e| e.to_string())? };
        let fn_partial: FnPartialResult = unsafe { *lib.get::<FnPartialResult>(b"vosk_recognizer_partial_result\0").map_err(|e| e.to_string())? };
        let fn_reset: FnReset = unsafe { *lib.get::<FnReset>(b"vosk_recognizer_reset\0").map_err(|e| e.to_string())? };

        unsafe { fn_set_log(-1) };
        let model_c = CString::new(model_dir.to_string_lossy().as_bytes()).unwrap();
        let model = unsafe { fn_model_new(model_c.as_ptr()) };
        if model.is_null() {
            return Err(format!("vosk_model_new failed for {}", model_dir.display()));
        }

        // Strict grammar: supports short "Hey Mimir/Mi-mir/Mih-mir/Mim-ir/Mim-mur" and long "Hey Mee-meer/May-mere" without standalone dead-ends, plus distractors + [unk]
        let grm = CString::new(
            r#"["hey mi mere", "hey mi mirror", "hey mi meer", "hey my mere", "hey my mirror", "hey my meer", "hey me mere", "hey me mirror", "hey me meer", "hey may mere", "hey may mirror", "hey may meer", "hey miller", "hey mira", "hey member", "hey remember", "hey amir", "hey my friend", "hey wait", "hey guys", "hey look", "hey what", "hey there", "hey", "i", "am", "remember", "mirror", "amir", "premier", "hello", "alright", "mimic", "maybe", "this", "is", "yes", "yeah", "okay", "guys", "just", "have", "please", "thanks", "there", "what", "like", "know", "think", "good", "first", "welcome", "to", "the", "look", "in", "friend", "wait", "a", "minute", "of", "how", "are", "you", "[unk]"]"#,
        )
        .unwrap();
        let rec = unsafe { fn_rec_new_grm(model, 16000.0, grm.as_ptr()) };
        if rec.is_null() {
            unsafe { fn_model_free(model) };
            return Err("vosk_recognizer_new_grm returned NULL".into());
        }
        unsafe { fn_set_words(rec, 1) };

        Ok(Self {
            _deps: deps,
            _lib: lib,
            model,
            rec,
            offline_rec: std::ptr::null_mut(),
            fn_model_free,
            fn_rec_new,
            fn_rec_free,
            fn_accept_s,
            fn_result,
            fn_final_result,
            fn_partial,
            fn_reset,
            partial_streak: 0,
        })
    }

    pub fn process_f32_chunk(&mut self, samples: &[f32]) -> Option<WakeHit> {
        let pcm: Vec<i16> = samples
            .iter()
            .map(|&s| (s * 32767.0).clamp(-32768.0, 32767.0) as i16)
            .collect();
        self.process_i16_chunk(&pcm)
    }

    pub fn process_i16_chunk(&mut self, pcm: &[i16]) -> Option<WakeHit> {
        unsafe {
            let done = (self.fn_accept_s)(self.rec, pcm.as_ptr(), pcm.len() as c_int);
            let json_ptr = if done != 0 {
                (self.fn_result)(self.rec)
            } else {
                (self.fn_partial)(self.rec)
            };
            if json_ptr.is_null() {
                return None;
            }
            let s = CStr::from_ptr(json_ptr).to_string_lossy();
            let v: serde_json::Value = match serde_json::from_str(&s) {
                Ok(val) => val,
                Err(_) => return None,
            };

            let is_wake_triple = |w0: &str, w1: &str, w2: &str| -> bool {
                w0 == "hey"
                    && matches!(w1, "mi" | "my" | "me" | "may")
                    && matches!(w2, "mere" | "mirror" | "meer")
            };
            let is_wake_fused = |w0: &str, w1: &str| -> bool {
                w0 == "hey" && matches!(w1, "miller" | "mira" | "member")
            };

            if done != 0 {
                self.partial_streak = 0;
                if let Some(arr) = v["result"].as_array() {
                    for i in 0..arr.len() {
                        if i + 2 < arr.len() {
                            let w0 = arr[i]["word"].as_str().unwrap_or("");
                            let w1 = arr[i + 1]["word"].as_str().unwrap_or("");
                            let w2 = arr[i + 2]["word"].as_str().unwrap_or("");
                            let c0 = arr[i]["conf"].as_f64().unwrap_or(0.0);
                            let c1 = arr[i + 1]["conf"].as_f64().unwrap_or(0.0);
                            let c2 = arr[i + 2]["conf"].as_f64().unwrap_or(0.0);
                            if is_wake_triple(w0, w1, w2) && c0 >= 0.35 && c1 >= 0.22 && c2 >= 0.35 {
                                let has_trailing = arr.len() > i + 3;
                                (self.fn_reset)(self.rec);
                                return Some(WakeHit {
                                    tag: "HeyMimir".to_string(),
                                    has_trailing_speech: has_trailing,
                                });
                            }
                        }
                        if i + 1 < arr.len() {
                            let w0 = arr[i]["word"].as_str().unwrap_or("");
                            let w1 = arr[i + 1]["word"].as_str().unwrap_or("");
                            let c0 = arr[i]["conf"].as_f64().unwrap_or(0.0);
                            let c1 = arr[i + 1]["conf"].as_f64().unwrap_or(0.0);
                            if is_wake_fused(w0, w1) && c0 >= 0.50 && c1 >= 0.55 {
                                let has_trailing = arr.len() > i + 2;
                                (self.fn_reset)(self.rec);
                                return Some(WakeHit {
                                    tag: "HeyMimir".to_string(),
                                    has_trailing_speech: has_trailing,
                                });
                            }
                        }
                    }
                }
            } else if let Some(pt) = v["partial"].as_str() {
                let words: Vec<&str> = pt.split_whitespace().collect();
                if let Some(i) = (0..=words.len().saturating_sub(3))
                    .find(|&i| words.len() >= 3 && is_wake_triple(words[i], words[i + 1], words[i + 2]))
                {
                    let has_trailing = words.len() > i + 3;
                    self.partial_streak = 0;
                    (self.fn_reset)(self.rec);
                    return Some(WakeHit {
                        tag: "HeyMimir".to_string(),
                        has_trailing_speech: has_trailing,
                    });
                } else if let Some(i) = (0..=words.len().saturating_sub(2))
                    .find(|&i| words.len() >= 2 && is_wake_fused(words[i], words[i + 1]))
                {
                    let has_trailing = words.len() > i + 2;
                    self.partial_streak = self.partial_streak.saturating_add(1);
                    if self.partial_streak >= 2 {
                        self.partial_streak = 0;
                        (self.fn_reset)(self.rec);
                        return Some(WakeHit {
                            tag: "HeyMimir".to_string(),
                            has_trailing_speech: has_trailing,
                        });
                    }
                } else {
                    self.partial_streak = 0;
                }
            }
        }
        None
    }

    pub fn reset(&mut self) {
        self.partial_streak = 0;
        unsafe { (self.fn_reset)(self.rec) };
    }

    /// 100% offline speech-to-text using the already-loaded local Vosk model (zero cloud calls).
    pub fn transcribe_offline_f32(&mut self, samples: &[f32]) -> Result<String, String> {
        unsafe {
            if self.offline_rec.is_null() {
                self.offline_rec = (self.fn_rec_new)(self.model, 16000.0);
                if self.offline_rec.is_null() {
                    return Err("vosk_recognizer_new failed for offline STT".into());
                }
            }
            (self.fn_reset)(self.offline_rec);
            let mut pcm: Vec<i16> = samples
                .iter()
                .map(|&s| (s * 32767.0).clamp(-32768.0, 32767.0) as i16)
                .collect();
            // Pad 300ms trailing silence so Kaldi final lattice finishes decoding the last word
            pcm.resize(pcm.len() + 4800, 0);
            for chunk in pcm.chunks(4000) {
                (self.fn_accept_s)(self.offline_rec, chunk.as_ptr(), chunk.len() as c_int);
            }
            let json_ptr = (self.fn_final_result)(self.offline_rec);
            if json_ptr.is_null() {
                return Ok(String::new());
            }
            let s = CStr::from_ptr(json_ptr).to_string_lossy();
            let v: serde_json::Value = serde_json::from_str(&s).unwrap_or_default();
            Ok(v["text"].as_str().unwrap_or("").trim().to_string())
        }
    }
}

impl Drop for VoskWakeSpotter {
    fn drop(&mut self) {
        unsafe {
            if !self.offline_rec.is_null() {
                (self.fn_rec_free)(self.offline_rec);
            }
            if !self.rec.is_null() {
                (self.fn_rec_free)(self.rec);
            }
            if !self.model.is_null() {
                (self.fn_model_free)(self.model);
            }
        }
    }
}

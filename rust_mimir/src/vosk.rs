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

#[allow(dead_code)]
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

#[allow(dead_code)]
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

#[allow(dead_code)]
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

        // Strict grammar: casual/short "Hey Mimir" paths + non-"hey" twin distractors ("may mere", "me mere", "my mere", "miller", "amir", "member") so standalone M-words never force a phantom "hey"
        let grm = CString::new(
            r#"["hey mi mere", "hey mi mirror", "hey mi meer", "hey my mere", "hey my mirror", "hey my meer", "hey me mere", "hey me mirror", "hey me meer", "hey may mere", "hey may mirror", "hey may meer", "hey miller", "hey mira", "hey member", "hey mirror", "hey mere", "hey meer", "hey amir", "may mere", "me mere", "my mere", "mi mere", "miller", "mira", "member", "amir", "hey remember", "hey wait", "hey guys", "hey look", "hey what", "hey there", "i am a", "can you", "check my", "my friend", "in the mirror", "at the mirror", "on the mirror", "hey", "i", "am", "can", "check", "remember", "mirror", "premier", "hello", "alright", "mimic", "maybe", "this", "is", "yes", "yeah", "okay", "guys", "just", "have", "please", "thanks", "there", "what", "like", "know", "think", "good", "first", "welcome", "to", "the", "look", "in", "at", "on", "friend", "wait", "a", "minute", "of", "how", "are", "you", "fan", "turn", "off", "[unk]"]"#,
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

            if done != 0 {
                self.partial_streak = 0;
                if let Some(hit) = Self::match_result_json(&v, true) {
                    (self.fn_reset)(self.rec);
                    return Some(hit);
                }
            } else if let Some(pt) = v["partial"].as_str() {
                let words: Vec<&str> = pt.split_whitespace().collect();
                if let Some((wlen, has_trailing)) = Self::match_word_slice(&words, None, None, false) {
                    let allow_partial = (wlen == 3 && has_trailing)
                        || (wlen == 2
                            && !words.windows(2).any(|w| w[0] == "hey" && matches!(w[1], "mere" | "meer")));
                    if allow_partial {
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
                        // Let 3-word non-trailing / "hey mere" wakes resolve in done/finalize_speech with word confidences & durations
                        self.partial_streak = 0;
                    }
                } else {
                    self.partial_streak = 0;
                }
            }
        }
        None
    }

    /// Forces Vosk to finalize any pending casual speech after a short 320ms silence pause.
    pub fn finalize_speech(&mut self) -> Option<WakeHit> {
        unsafe {
            let json_ptr = (self.fn_final_result)(self.rec);
            let hit = if !json_ptr.is_null() {
                let s = CStr::from_ptr(json_ptr).to_string_lossy();
                serde_json::from_str::<serde_json::Value>(&s)
                    .ok()
                    .and_then(|v| Self::match_result_json(&v, true))
            } else {
                None
            };
            self.partial_streak = 0;
            (self.fn_reset)(self.rec);
            hit
        }
    }

    fn match_word_slice(
        words: &[&str],
        confs: Option<&[f64]>,
        durs: Option<&[f64]>,
        allow_member: bool,
    ) -> Option<(usize, bool)> {
        for i in 0..words.len() {
            // Reject phantom 30-60ms glottal/nasal onset bursts misclassified as "hey" before standalone "Mee-meer"/"May-mere"
            let dur_ok = durs.map_or(true, |d| d[i] >= 0.075);
            if !dur_ok {
                continue;
            }
            if i + 2 < words.len()
                && words[i] == "hey"
                && matches!(words[i + 1], "mi" | "my" | "me" | "may")
                && matches!(words[i + 2], "mere" | "mirror" | "meer")
            {
                let ok = confs.map_or(true, |c| {
                    c[i] >= 0.42 && c[i + 1] >= 0.18 && c[i + 2] >= 0.22
                });
                if ok {
                    return Some((3, words.len() > i + 3));
                }
            }
            if i + 1 < words.len()
                && words[i] == "hey"
                && matches!(words[i + 1], "miller" | "mira" | "member" | "mirror" | "mere" | "meer" | "amir")
            {
                if words[i + 1] == "member" && !allow_member {
                    continue;
                }
                let (min_c0, min_c1) = if words[i + 1] == "member" {
                    // Guard against casual "I am a member of..." false matches on unstressed "a member"
                    if words.get(i + 2).map_or(false, |&w| matches!(w, "of" | "in" | "for" | "this" | "at" | "on")) {
                        continue;
                    }
                    (0.48, 0.34)
                } else if matches!(words[i + 1], "mere" | "meer") {
                    // Single-syllable "mere"/"meer" needs strong "hey" so "May-mere" never slips in as "hey mere"
                    (0.62, 0.40)
                } else {
                    (0.42, 0.25)
                };
                let ok = confs.map_or(true, |c| c[i] >= min_c0 && c[i + 1] >= min_c1);
                if ok {
                    return Some((2, words.len() > i + 2));
                }
            }
        }
        None
    }

    fn match_result_json(v: &serde_json::Value, allow_member: bool) -> Option<WakeHit> {
        let arr = v["result"].as_array()?;
        let words: Vec<&str> = arr.iter().map(|x| x["word"].as_str().unwrap_or("")).collect();
        let confs: Vec<f64> = arr.iter().map(|x| x["conf"].as_f64().unwrap_or(0.0)).collect();
        let durs: Vec<f64> = arr
            .iter()
            .map(|x| {
                let st = x["start"].as_f64().unwrap_or(0.0);
                let en = x["end"].as_f64().unwrap_or(st);
                (en - st).max(0.0)
            })
            .collect();
        let (_, has_trailing) = Self::match_word_slice(&words, Some(&confs), Some(&durs), allow_member)?;
        Some(WakeHit {
            tag: "HeyMimir".to_string(),
            has_trailing_speech: has_trailing,
        })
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

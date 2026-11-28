//! FFI bindings to libvosk.dll for low-CPU offline "Arise Atlas" wake-word spotting.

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
type FnRecNewGrm = unsafe extern "C" fn(*mut VoskModel, c_float, *const c_char) -> *mut VoskRecognizer;
type FnRecSetWords = unsafe extern "C" fn(*mut VoskRecognizer, c_int);
type FnRecFree = unsafe extern "C" fn(*mut VoskRecognizer);
type FnAcceptWaveformS = unsafe extern "C" fn(*mut VoskRecognizer, *const i16, c_int) -> c_int;
type FnResult = unsafe extern "C" fn(*mut VoskRecognizer) -> *const c_char;
type FnReset = unsafe extern "C" fn(*mut VoskRecognizer);

pub struct VoskWakeSpotter {
    _deps: Vec<Library>,
    _lib: Library,
    model: *mut VoskModel,
    rec: *mut VoskRecognizer,
    fn_model_free: FnModelFree,
    fn_rec_free: FnRecFree,
    fn_accept_s: FnAcceptWaveformS,
    fn_result: FnResult,
    fn_reset: FnReset,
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
        let fn_rec_new_grm: FnRecNewGrm = unsafe { *lib.get::<FnRecNewGrm>(b"vosk_recognizer_new_grm\0").map_err(|e| e.to_string())? };
        let fn_set_words: FnRecSetWords = unsafe { *lib.get::<FnRecSetWords>(b"vosk_recognizer_set_words\0").map_err(|e| e.to_string())? };
        let fn_rec_free: FnRecFree = unsafe { *lib.get::<FnRecFree>(b"vosk_recognizer_free\0").map_err(|e| e.to_string())? };
        let fn_accept_s: FnAcceptWaveformS = unsafe { *lib.get::<FnAcceptWaveformS>(b"vosk_recognizer_accept_waveform_s\0").map_err(|e| e.to_string())? };
        let fn_result: FnResult = unsafe { *lib.get::<FnResult>(b"vosk_recognizer_result\0").map_err(|e| e.to_string())? };
        let fn_reset: FnReset = unsafe { *lib.get::<FnReset>(b"vosk_recognizer_reset\0").map_err(|e| e.to_string())? };

        unsafe { fn_set_log(-1) };
        let model_c = CString::new(model_dir.to_string_lossy().as_bytes()).unwrap();
        let model = unsafe { fn_model_new(model_c.as_ptr()) };
        if model.is_null() {
            return Err(format!("vosk_model_new failed for {}", model_dir.display()));
        }

        // Strict grammar: requires "arise atlas" sequentially; rich common distractor words + [unk]
        // prevent false triggers on "hey", bare "atlas", room chatter, or YouTube audio.
        let grm = CString::new(
            r#"["arise atlas", "arise", "atlas", "hey", "hey atlas", "hello", "alright", "at last", "atlanta", "alice", "guys", "eyes", "ice", "nice", "yes", "yeah", "okay", "that is", "come to", "playing", "music", "[unk]"]"#,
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
            fn_model_free,
            fn_rec_free,
            fn_accept_s,
            fn_result,
            fn_reset,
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
            if done == 0 {
                return None;
            }
            let json_ptr = (self.fn_result)(self.rec);
            if !json_ptr.is_null() {
                let s = CStr::from_ptr(json_ptr).to_string_lossy();
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&s) {
                    if let Some(arr) = v["result"].as_array() {
                        for idx in 0..arr.len().saturating_sub(1) {
                            let w0 = arr[idx]["word"].as_str().unwrap_or("");
                            let w1 = arr[idx + 1]["word"].as_str().unwrap_or("");
                            let c0 = arr[idx]["conf"].as_f64().unwrap_or(0.0);
                            let c1 = arr[idx + 1]["conf"].as_f64().unwrap_or(0.0);
                            if w0 == "arise" && w1 == "atlas" && c0 >= 0.72 && c1 >= 0.72 {
                                let has_trailing = arr.len() > idx + 2;
                                (self.fn_reset)(self.rec);
                                return Some(WakeHit {
                                    tag: "AriseAtlas".to_string(),
                                    has_trailing_speech: has_trailing,
                                });
                            }
                        }
                    }
                }
            }
        }
        None
    }

    pub fn reset(&mut self) {
        unsafe { (self.fn_reset)(self.rec) };
    }
}

impl Drop for VoskWakeSpotter {
    fn drop(&mut self) {
        unsafe {
            if !self.rec.is_null() {
                (self.fn_rec_free)(self.rec);
            }
            if !self.model.is_null() {
                (self.fn_model_free)(self.model);
            }
        }
    }
}

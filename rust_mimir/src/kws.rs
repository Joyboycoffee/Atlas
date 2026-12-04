//! Pure-Rust OpenWakeWord-style Google Speech-Embedding wake spotter for "Hey Mimir".
//!
//! Architecture (matching official `hey_jarvis_v0.1.onnx` pipeline, zero external ONNX DLLs):
//!   16 kHz PCM -> [1, 1760] (480 overlap + 1280 hop) -> `melspectrogram.onnx` -> (x / 10 + 2) [8, 32]
//!   -> 76-frame Mel ring -> `embedding_model.onnx` -> 96-dim frozen Google speech embedding
//!   -> 16-frame embedding ring -> LayerNorm MLP (`hey_mimir_oww_head.bin`) -> wake probability.

use std::collections::VecDeque;
use std::fs;
use std::io::Cursor;
use std::path::Path;
use tract_onnx::prelude::*;

#[allow(dead_code)]
pub const KWS_SR: usize = 16_000;
pub const KWS_HOP_SAMPLES: usize = 1280; // 80ms
pub const KWS_OVERLAP_SAMPLES: usize = 480; // 30ms overlap -> 1760 total = exact 8 mel frames
pub const KWS_MEL_WIN_LEN: usize = KWS_OVERLAP_SAMPLES + KWS_HOP_SAMPLES; // 1760
pub const KWS_MEL_STEP_FRAMES: usize = 8;
pub const KWS_N_MELS: usize = 32;
pub const KWS_EMB_MEL_FRAMES: usize = 76;
pub const KWS_EMB_DIM: usize = 96;
pub const KWS_WIN_EMBS: usize = 16;

type OwwPlan = std::sync::Arc<tract_onnx::tract_hir::internal::SimplePlan<TypedFact, Box<dyn TypedOp>>>;

#[derive(Debug, Clone)]
pub struct NeuralWakeHit {
    pub tag: String,
    pub prob: f32,
    pub peak_prob: f32,
    pub has_trailing_speech: bool,
}

struct OwwHead {
    hidden: usize,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    fc3_w: Vec<f32>,
    fc3_b: f32,
}

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.data.len() {
            return Err("Unexpected EOF in hey_mimir_oww_head.bin".into());
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        let b = self.read_exact(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32_vec(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let raw = self.read_exact(n * 4)?;
        let mut out = Vec::with_capacity(n);
        for ch in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        }
        Ok(out)
    }
}

pub struct NeuralWakeSpotter {
    mel_plan: OwwPlan,
    emb_plan: OwwPlan,
    head: OwwHead,
    pub threshold: f32,
    floor_mel: [f32; KWS_N_MELS],
    floor_emb: [f32; KWS_EMB_DIM],
    pcm_overlap: Vec<f32>,
    pcm_pending: Vec<f32>,
    mel_ring: VecDeque<[f32; KWS_N_MELS]>,
    emb_ring: VecDeque<[f32; KWS_EMB_DIM]>,
    real_chunks: usize,
    consec_hits: u32,
    peak_prob: f32,
    prev_prob: f32,
    cooldown_chunks: u32,
}

impl NeuralWakeSpotter {
    /// Load ONNX backbones + OWW classifier head from disk if overridden, else embedded assets.
    pub fn load_default(base: &Path) -> Result<Self, String> {
        let read_asset = |rel: &str, embedded: &[u8]| -> Vec<u8> {
            for cand in [
                base.join("models").join(rel),
                base.join("rust_mimir\\assets").join(rel),
                base.join("assets").join(rel),
            ] {
                if cand.exists() {
                    if let Ok(b) = fs::read(&cand) {
                        if !b.is_empty() {
                            return b;
                        }
                    }
                }
            }
            embedded.to_vec()
        };

        let mel_bytes = read_asset("melspectrogram.onnx", include_bytes!("../assets/melspectrogram.onnx"));
        let emb_bytes = read_asset("embedding_model.onnx", include_bytes!("../assets/embedding_model.onnx"));
        let head_bytes = read_asset(
            "hey_mimir_oww_head.bin",
            include_bytes!("../assets/hey_mimir_oww_head.bin"),
        );
        Self::from_bytes(&mel_bytes, &emb_bytes, &head_bytes)
    }

    pub fn from_bytes(mel_bytes: &[u8], emb_bytes: &[u8], head_bytes: &[u8]) -> Result<Self, String> {
        let mel_plan = tract_onnx::onnx()
            .model_for_read(&mut Cursor::new(mel_bytes))
            .map_err(|e| format!("Load melspectrogram.onnx: {}", e))?
            .with_input_fact(0, f32::fact([1, KWS_MEL_WIN_LEN]).into())
            .map_err(|e| format!("Mel input fact: {}", e))?
            .into_optimized()
            .map_err(|e| format!("Mel optimize: {}", e))?
            .into_runnable()
            .map_err(|e| format!("Mel runnable: {}", e))?;

        let emb_plan = tract_onnx::onnx()
            .model_for_read(&mut Cursor::new(emb_bytes))
            .map_err(|e| format!("Load embedding_model.onnx: {}", e))?
            .with_input_fact(0, f32::fact([1, KWS_EMB_MEL_FRAMES, KWS_N_MELS, 1]).into())
            .map_err(|e| format!("Emb input fact: {}", e))?
            .into_optimized()
            .map_err(|e| format!("Emb optimize: {}", e))?
            .into_runnable()
            .map_err(|e| format!("Emb runnable: {}", e))?;

        let mut r = ByteReader {
            data: head_bytes,
            pos: 0,
        };
        if r.read_exact(4)? != b"MOWW" {
            return Err("Invalid MOWW magic header".into());
        }
        let ver = r.read_u32()?;
        let n_frames = r.read_u32()? as usize;
        let emb_dim = r.read_u32()? as usize;
        let hidden = r.read_u32()? as usize;
        let rec_thresh = r.read_f32()?;
        if ver != 1 || n_frames != KWS_WIN_EMBS || emb_dim != KWS_EMB_DIM || hidden == 0 {
            return Err(format!(
                "Incompatible MOWW header v{} frames={} dim={} hid={}",
                ver, n_frames, emb_dim, hidden
            ));
        }

        let in_dim = KWS_WIN_EMBS * KWS_EMB_DIM;
        let head = OwwHead {
            hidden,
            fc1_w: r.read_f32_vec(hidden * in_dim)?,
            fc1_b: r.read_f32_vec(hidden)?,
            ln1_w: r.read_f32_vec(hidden)?,
            ln1_b: r.read_f32_vec(hidden)?,
            fc2_w: r.read_f32_vec(hidden * hidden)?,
            fc2_b: r.read_f32_vec(hidden)?,
            ln2_w: r.read_f32_vec(hidden)?,
            ln2_b: r.read_f32_vec(hidden)?,
            fc3_w: r.read_f32_vec(hidden)?,
            fc3_b: r.read_f32_vec(1)?[0],
        };

        // Compute canonical quiet floor mel frame & embedding once
        let zero_mel = Self::run_mel_window(&mel_plan, &[0.0f32; KWS_MEL_WIN_LEN])?;
        let floor_mel = zero_mel[0];
        let mut flat_mel = vec![0.0f32; KWS_EMB_MEL_FRAMES * KWS_N_MELS];
        for t in 0..KWS_EMB_MEL_FRAMES {
            flat_mel[t * KWS_N_MELS..(t + 1) * KWS_N_MELS].copy_from_slice(&floor_mel);
        }
        let floor_emb = Self::run_emb_window(&emb_plan, &flat_mel)?;

        let mut spotter = Self {
            mel_plan,
            emb_plan,
            head,
            threshold: rec_thresh,
            floor_mel,
            floor_emb,
            pcm_overlap: vec![0.0f32; KWS_OVERLAP_SAMPLES],
            pcm_pending: Vec::with_capacity(KWS_HOP_SAMPLES * 2),
            mel_ring: VecDeque::with_capacity(KWS_EMB_MEL_FRAMES + 4),
            emb_ring: VecDeque::with_capacity(KWS_WIN_EMBS + 2),
            real_chunks: 0,
            consec_hits: 0,
            peak_prob: 0.0,
            prev_prob: 0.0,
            cooldown_chunks: 0,
        };
        spotter.reset();
        Ok(spotter)
    }

    pub fn reset(&mut self) {
        self.pcm_overlap.fill(0.0);
        self.pcm_pending.clear();
        self.mel_ring.clear();
        // Pre-fill 68 baseline frames so each 8-frame chunk hits exactly 76 frames aligned to stride 8
        for _ in 0..(KWS_EMB_MEL_FRAMES - KWS_MEL_STEP_FRAMES) {
            self.mel_ring.push_back(self.floor_mel);
        }
        self.emb_ring.clear();
        for _ in 0..KWS_WIN_EMBS {
            self.emb_ring.push_back(self.floor_emb);
        }
        self.real_chunks = 0;
        self.consec_hits = 0;
        self.peak_prob = 0.0;
        self.prev_prob = 0.0;
        self.cooldown_chunks = 0;
    }

    fn run_mel_window(
        mel_plan: &OwwPlan,
        win_1760_i16: &[f32],
    ) -> Result<[[f32; KWS_N_MELS]; KWS_MEL_STEP_FRAMES], String> {
        let tensor = tract_ndarray::Array2::from_shape_vec((1, KWS_MEL_WIN_LEN), win_1760_i16.to_vec())
            .map_err(|e| e.to_string())?
            .into_tensor();
        let res = mel_plan.run(tvec!(tensor.into())).map_err(|e| e.to_string())?;
        let view = res[0]
            .to_plain_array_view::<f32>()
            .map_err(|e| format!("mel output view: {}", e))?;
        if view.len() < KWS_MEL_STEP_FRAMES * KWS_N_MELS {
            return Err(format!("Unexpected mel output len {}", view.len()));
        }
        let mut out = [[0.0f32; KWS_N_MELS]; KWS_MEL_STEP_FRAMES];
        for (idx, &val) in view.iter().take(KWS_MEL_STEP_FRAMES * KWS_N_MELS).enumerate() {
            out[idx / KWS_N_MELS][idx % KWS_N_MELS] = val / 10.0 + 2.0;
        }
        Ok(out)
    }

    fn run_emb_window(
        emb_plan: &OwwPlan,
        mel_76x32: &[f32],
    ) -> Result<[f32; KWS_EMB_DIM], String> {
        let tensor = tract_ndarray::Array4::from_shape_vec((1, KWS_EMB_MEL_FRAMES, KWS_N_MELS, 1), mel_76x32.to_vec())
            .map_err(|e| e.to_string())?
            .into_tensor();
        let res = emb_plan.run(tvec!(tensor.into())).map_err(|e| e.to_string())?;
        let view = res[0]
            .to_plain_array_view::<f32>()
            .map_err(|e| format!("emb output view: {}", e))?;
        if view.len() < KWS_EMB_DIM {
            return Err(format!("Unexpected emb output len {}", view.len()));
        }
        let mut out = [0.0f32; KWS_EMB_DIM];
        for (i, &v) in view.iter().take(KWS_EMB_DIM).enumerate() {
            out[i] = v;
        }
        Ok(out)
    }

    fn head_prob(&self) -> f32 {
        let mut flat = [0.0f32; KWS_WIN_EMBS * KWS_EMB_DIM];
        for (ti, emb) in self.emb_ring.iter().enumerate() {
            flat[ti * KWS_EMB_DIM..(ti + 1) * KWS_EMB_DIM].copy_from_slice(emb);
        }
        let h = linear_layernorm_relu(
            &flat,
            &self.head.fc1_w,
            &self.head.fc1_b,
            &self.head.ln1_w,
            &self.head.ln1_b,
            KWS_WIN_EMBS * KWS_EMB_DIM,
            self.head.hidden,
        );
        let h2 = linear_layernorm_relu(
            &h,
            &self.head.fc2_w,
            &self.head.fc2_b,
            &self.head.ln2_w,
            &self.head.ln2_b,
            self.head.hidden,
            self.head.hidden,
        );
        let mut logit = self.head.fc3_b;
        for i in 0..self.head.hidden {
            logit += h2[i] * self.head.fc3_w[i];
        }
        sigmoid(logit)
    }

    /// Streams boosted [-1, 1] 16kHz audio chunks (typically 1280 samples / 80ms) through the
    /// frozen Google speech-embedding front-end + Hey Mimir classifier.
    pub fn process_f32_chunk(&mut self, clean_chunk: &[f32], chunk_is_voiced: bool) -> Option<NeuralWakeHit> {
        if clean_chunk.is_empty() {
            return None;
        }
        for &s in clean_chunk {
            self.pcm_pending.push((s * 32767.0).clamp(-32768.0, 32767.0));
        }

        let eff_thresh = self.threshold.max(0.84);
        let mut fired: Option<NeuralWakeHit> = None;

        while self.pcm_pending.len() >= KWS_HOP_SAMPLES {
            let mut win = Vec::with_capacity(KWS_MEL_WIN_LEN);
            win.extend_from_slice(&self.pcm_overlap);
            win.extend_from_slice(&self.pcm_pending[..KWS_HOP_SAMPLES]);
            self.pcm_overlap.copy_from_slice(&self.pcm_pending[KWS_HOP_SAMPLES - KWS_OVERLAP_SAMPLES..KWS_HOP_SAMPLES]);
            self.pcm_pending.drain(0..KWS_HOP_SAMPLES);

            let mel_frames = match Self::run_mel_window(&self.mel_plan, &win) {
                Ok(m) => m,
                Err(_) => continue,
            };
            for f in mel_frames {
                self.mel_ring.push_back(f);
            }
            if self.mel_ring.len() < KWS_EMB_MEL_FRAMES {
                continue;
            }

            let mut flat_mel = Vec::with_capacity(KWS_EMB_MEL_FRAMES * KWS_N_MELS);
            for f in self.mel_ring.iter().take(KWS_EMB_MEL_FRAMES) {
                flat_mel.extend_from_slice(f);
            }
            self.mel_ring.drain(0..KWS_MEL_STEP_FRAMES);
            let emb = match Self::run_emb_window(&self.emb_plan, &flat_mel) {
                Ok(e) => e,
                Err(_) => continue,
            };
            if self.emb_ring.len() >= KWS_WIN_EMBS {
                self.emb_ring.pop_front();
            }
            self.emb_ring.push_back(emb);
            self.real_chunks = self.real_chunks.saturating_add(1);

            if self.real_chunks < 8 {
                continue;
            }
            if self.cooldown_chunks > 0 {
                self.cooldown_chunks -= 1;
                self.prev_prob = 0.0;
                self.peak_prob = 0.0;
                self.consec_hits = 0;
                continue;
            }

            let prob = self.head_prob();
            let prior_prob = self.prev_prob;
            self.prev_prob = prob;
            self.peak_prob = self.peak_prob.max(prob);

            if prob >= eff_thresh * 0.90 {
                self.consec_hits = self.consec_hits.saturating_add(1);
            } else {
                self.consec_hits = 0;
                if prob < eff_thresh * 0.55 {
                    self.peak_prob = 0.0;
                }
            }

            // Require 3 consecutive 80ms hits >= ~0.774 with peak >= 0.86,
            // or 2 consecutive high-confidence hits (both >= 0.915, or strong peak >= 0.950).
            let confirmed_triple = self.consec_hits >= 3 && self.peak_prob >= eff_thresh;
            let ultra_double = self.consec_hits >= 2
                && ((prob >= 0.950 && self.peak_prob >= 0.950)
                    || (prior_prob >= 0.915 && prob >= 0.915));
            if (confirmed_triple || ultra_double) && fired.is_none() {
                fired = Some(NeuralWakeHit {
                    tag: "HeyMimir".to_string(),
                    prob,
                    peak_prob: self.peak_prob,
                    has_trailing_speech: chunk_is_voiced,
                });
                self.cooldown_chunks = 12; // ~0.96s refractory guard
                self.consec_hits = 0;
                self.peak_prob = 0.0;
            }
        }
        fired
    }

    #[allow(dead_code)]
    pub fn last_prob(&self) -> f32 {
        self.prev_prob
    }

    /// Runs the full offline streaming mel->embedding->head pipeline on a `[-1, 1]` clip with
    /// 16,000 zero padding before and after, matching Python `oww_test_vectors.json` exactly.
    #[cfg(test)]
    pub fn score_oww_clip(&mut self, samples_neg1_pos1: &[f32]) -> (f32, Vec<f32>, [f32; 8]) {
        self.reset();
        let mut padded = vec![0.0f32; 16_000];
        padded.extend_from_slice(samples_neg1_pos1);
        padded.extend_from_slice(&vec![0.0f32; 16_000]);

        let mut embs: Vec<[f32; KWS_EMB_DIM]> = Vec::new();
        let mut overlap = vec![0.0f32; KWS_OVERLAP_SAMPLES];
        let mut mel_q: VecDeque<[f32; KWS_N_MELS]> = VecDeque::with_capacity(KWS_EMB_MEL_FRAMES + 4);
        // Note: Python runs melspectrogram on whole padded tensor directly -> first frame skips 480 overlap naturally!
        let mut pos = KWS_OVERLAP_SAMPLES;
        while pos + KWS_HOP_SAMPLES <= padded.len() {
            let mut win = Vec::with_capacity(KWS_MEL_WIN_LEN);
            if pos == KWS_OVERLAP_SAMPLES {
                for &s in &padded[0..KWS_OVERLAP_SAMPLES] {
                    win.push((s * 32767.0).clamp(-32768.0, 32767.0));
                }
            } else {
                win.extend_from_slice(&overlap);
            }
            for &s in &padded[pos..pos + KWS_HOP_SAMPLES] {
                win.push((s * 32767.0).clamp(-32768.0, 32767.0));
            }
            overlap.copy_from_slice(&win[KWS_HOP_SAMPLES..KWS_MEL_WIN_LEN]);
            pos += KWS_HOP_SAMPLES;

            let mels = Self::run_mel_window(&self.mel_plan, &win).expect("mel parity");
            for f in mels {
                mel_q.push_back(f);
            }
            while mel_q.len() >= KWS_EMB_MEL_FRAMES {
                let mut flat_mel = Vec::with_capacity(KWS_EMB_MEL_FRAMES * KWS_N_MELS);
                for f in mel_q.iter().take(KWS_EMB_MEL_FRAMES) {
                    flat_mel.extend_from_slice(f);
                }
                let e = Self::run_emb_window(&self.emb_plan, &flat_mel).expect("emb parity");
                embs.push(e);
                mel_q.drain(0..KWS_MEL_STEP_FRAMES);
            }
        }
        // Account for final < 1280 remainder in padded (all trailing padding is 0.0 anyway)
        if pos < padded.len() {
            let rem = padded.len() - pos;
            let extra_frames = rem / 160;
            if extra_frames > 0 {
                let mut win = Vec::with_capacity(KWS_MEL_WIN_LEN);
                win.extend_from_slice(&overlap);
                for i in 0..KWS_HOP_SAMPLES {
                    let s = padded.get(pos + i).copied().unwrap_or(0.0);
                    win.push((s * 32767.0).clamp(-32768.0, 32767.0));
                }
                let mels = Self::run_mel_window(&self.mel_plan, &win).expect("mel parity tail");
                for f in mels.into_iter().take(extra_frames) {
                    mel_q.push_back(f);
                }
                while mel_q.len() >= KWS_EMB_MEL_FRAMES {
                    let mut flat_mel = Vec::with_capacity(KWS_EMB_MEL_FRAMES * KWS_N_MELS);
                    for f in mel_q.iter().take(KWS_EMB_MEL_FRAMES) {
                        flat_mel.extend_from_slice(f);
                    }
                    let e = Self::run_emb_window(&self.emb_plan, &flat_mel).expect("emb parity tail");
                    embs.push(e);
                    mel_q.drain(0..KWS_MEL_STEP_FRAMES);
                }
            }
        }

        let mut probs = Vec::new();
        let mut best_idx = 0usize;
        let mut best_p = 0.0f32;
        if embs.len() >= KWS_WIN_EMBS {
            for i in 0..=(embs.len() - KWS_WIN_EMBS) {
                self.emb_ring.clear();
                for k in 0..KWS_WIN_EMBS {
                    self.emb_ring.push_back(embs[i + k]);
                }
                let p = self.head_prob();
                if p > best_p {
                    best_p = p;
                    best_idx = i;
                }
                probs.push(p);
            }
        }
        let mut f8 = [0.0f32; 8];
        if best_idx < embs.len() {
            f8.copy_from_slice(&embs[best_idx][..8]);
        }
        self.reset();
        (best_p, probs, f8)
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

fn linear_layernorm_relu(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    ln_w: &[f32],
    ln_b: &[f32],
    in_dim: usize,
    out_dim: usize,
) -> Vec<f32> {
    let mut pre = vec![0.0f32; out_dim];
    for o in 0..out_dim {
        let row = &w[o * in_dim..(o + 1) * in_dim];
        let mut acc = b[o];
        for i in 0..in_dim {
            acc += x[i] * row[i];
        }
        pre[o] = acc;
    }
    let mean = pre.iter().sum::<f32>() / out_dim as f32;
    let var = pre.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / out_dim as f32;
    let inv_std = 1.0 / (var + 1e-5).sqrt();
    let mut out = vec![0.0f32; out_dim];
    for o in 0..out_dim {
        let norm = (pre[o] - mean) * inv_std * ln_w[o] + ln_b[o];
        out[o] = if norm > 0.0 { norm } else { 0.0 };
    }
    out
}

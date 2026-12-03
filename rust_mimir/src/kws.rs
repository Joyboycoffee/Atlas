//! Google "Hey Google"-style acoustic Neural Keyword Spotting (Log-Mel + DS-CNN) in pure Rust.

use std::collections::VecDeque;
use std::f32::consts::PI;
use std::fs;
use std::path::Path;

pub const KWS_SR: usize = 16_000;
pub const KWS_N_FFT: usize = 512;
pub const KWS_WIN_LEN: usize = 400;
pub const KWS_HOP_LEN: usize = 160;
pub const KWS_N_MELS: usize = 48;
pub const KWS_WIN_FRAMES: usize = 144;
pub const KWS_N_BINS: usize = KWS_N_FFT / 2 + 1;
#[allow(dead_code)]
pub const KWS_WIN_SAMPLES: usize = (KWS_WIN_FRAMES - 1) * KWS_HOP_LEN + KWS_WIN_LEN; // 23280 samples
const CLAMP_NATS: f32 = 8.0;
const MIN_STD: f32 = 1.0;

#[derive(Debug, Clone)]
pub struct NeuralWakeHit {
    pub tag: String,
    pub prob: f32,
    pub peak_prob: f32,
    pub has_trailing_speech: bool,
}

struct ConvLayer {
    out_c: usize,
    in_c: usize,
    k: usize,
    stride: usize,
    pad: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

struct LinearLayer {
    w: Vec<f32>,
    b: Vec<f32>,
}

pub struct NeuralWakeSpotter {
    hann: [f32; KWS_WIN_LEN],
    mel_basis: Vec<f32>, // [KWS_N_MELS * KWS_N_BINS]
    bitrev: [usize; KWS_N_FFT],
    twiddles: Vec<(f32, f32)>, // flattened precomputed butterfly (cos, sin)

    stem: ConvLayer,
    ds1_dw: ConvLayer,
    ds1_pw: ConvLayer,
    ds2_dw: ConvLayer,
    ds2_pw: ConvLayer,
    ds3_dw: ConvLayer,
    ds3_pw: ConvLayer,
    ds4_dw: ConvLayer,
    ds4_pw: ConvLayer,
    ds5_dw: ConvLayer,
    ds5_pw: ConvLayer,
    fc1: LinearLayer,
    fc2: LinearLayer,

    pub threshold: f32,
    pcm_tail: Vec<f32>,
    mel_ring: VecDeque<[f32; KWS_N_MELS]>,
    real_frames: usize,
    active_hangover: u8,
    prev_prob: f32,
    peak_prob: f32,
    consec_hits: u8,
    cooldown_chunks: u8,
}

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.data.len() {
            return Err(format!("Unexpected EOF reading {} bytes at {}", n, self.pos));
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

    fn read_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, String> {
        let b = self.read_exact(count * 4)?;
        let mut out = Vec::with_capacity(count);
        for c in b.chunks_exact(4) {
            out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Ok(out)
    }

    fn read_conv(
        &mut self,
        out_c: usize,
        in_c: usize,
        k: usize,
        stride: usize,
        pad: usize,
    ) -> Result<ConvLayer, String> {
        let w = self.read_f32_vec(out_c * in_c * k * k)?;
        let b = self.read_f32_vec(out_c)?;
        Ok(ConvLayer {
            out_c,
            in_c,
            k,
            stride,
            pad,
            w,
            b,
        })
    }

    fn read_linear(&mut self, out_f: usize, in_f: usize) -> Result<LinearLayer, String> {
        let w = self.read_f32_vec(out_f * in_f)?;
        let b = self.read_f32_vec(out_f)?;
        Ok(LinearLayer { w, b })
    }
}

impl NeuralWakeSpotter {
    /// Load external binary model if present on disk, otherwise use built-in compiled model bytes.
    pub fn load_default(base: &Path) -> Result<Self, String> {
        for candidate in [
            base.join("models\\hey_mimir_kws.bin"),
            base.join("rust_mimir\\assets\\hey_mimir_kws.bin"),
            base.join("assets\\hey_mimir_kws.bin"),
        ] {
            if candidate.exists() {
                if let Ok(bytes) = fs::read(&candidate) {
                    if let Ok(spotter) = Self::from_bytes(&bytes) {
                        return Ok(spotter);
                    }
                }
            }
        }
        Self::from_bytes(include_bytes!("../assets/hey_mimir_kws.bin"))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = ByteReader { data: bytes, pos: 0 };
        if r.read_exact(4)? != b"MKWS" {
            return Err("Invalid MKWS magic header".into());
        }
        let ver = r.read_u32()?;
        let sr = r.read_u32()? as usize;
        let n_fft = r.read_u32()? as usize;
        let win_len = r.read_u32()? as usize;
        let hop_len = r.read_u32()? as usize;
        let n_mels = r.read_u32()? as usize;
        let win_frames = r.read_u32()? as usize;
        let n_bins = r.read_u32()? as usize;
        let rec_thresh = r.read_f32()?;

        if ver != 1
            || sr != KWS_SR
            || n_fft != KWS_N_FFT
            || win_len != KWS_WIN_LEN
            || hop_len != KWS_HOP_LEN
            || n_mels != KWS_N_MELS
            || win_frames != KWS_WIN_FRAMES
            || n_bins != KWS_N_BINS
        {
            return Err(format!(
                "Incompatible KWS model config v{} sr={} n_fft={} mels={} frames={}",
                ver, sr, n_fft, n_mels, win_frames
            ));
        }

        let hann_vec = r.read_f32_vec(KWS_WIN_LEN)?;
        let mut hann = [0.0f32; KWS_WIN_LEN];
        hann.copy_from_slice(&hann_vec);
        let mel_basis = r.read_f32_vec(KWS_N_MELS * KWS_N_BINS)?;

        let stem = r.read_conv(36, 2, 5, 2, 2)?;
        let ds1_dw = r.read_conv(36, 1, 3, 1, 1)?;
        let ds1_pw = r.read_conv(36, 36, 1, 1, 0)?;
        let ds2_dw = r.read_conv(36, 1, 3, 2, 1)?;
        let ds2_pw = r.read_conv(48, 36, 1, 1, 0)?;
        let ds3_dw = r.read_conv(48, 1, 3, 1, 1)?;
        let ds3_pw = r.read_conv(48, 48, 1, 1, 0)?;
        let ds4_dw = r.read_conv(48, 1, 3, 2, 1)?;
        let ds4_pw = r.read_conv(48, 48, 1, 1, 0)?;
        let ds5_dw = r.read_conv(48, 1, 3, 1, 1)?;
        let ds5_pw = r.read_conv(48, 48, 1, 1, 0)?;
        let fc1 = r.read_linear(56, 864)?;
        let fc2 = r.read_linear(1, 56)?;

        let mut bitrev = [0usize; KWS_N_FFT];
        let bits = KWS_N_FFT.trailing_zeros();
        for (i, slot) in bitrev.iter_mut().enumerate() {
            let mut x = i;
            let mut rev = 0usize;
            for _ in 0..bits {
                rev = (rev << 1) | (x & 1);
                x >>= 1;
            }
            *slot = rev;
        }

        let mut twiddles = Vec::with_capacity(KWS_N_FFT);
        let mut len = 2usize;
        while len <= KWS_N_FFT {
            let half = len / 2;
            let step = -2.0 * PI / (len as f32);
            for j in 0..half {
                let ang = step * (j as f32);
                twiddles.push((ang.cos(), ang.sin()));
            }
            len <<= 1;
        }

        let mut spotter = Self {
            hann,
            mel_basis,
            bitrev,
            twiddles,
            stem,
            ds1_dw,
            ds1_pw,
            ds2_dw,
            ds2_pw,
            ds3_dw,
            ds3_pw,
            ds4_dw,
            ds4_pw,
            ds5_dw,
            ds5_pw,
            fc1,
            fc2,
            threshold: rec_thresh.clamp(0.50, 0.90),
            pcm_tail: Vec::with_capacity(KWS_WIN_LEN + 2048),
            mel_ring: VecDeque::with_capacity(KWS_WIN_FRAMES + 16),
            real_frames: 0,
            active_hangover: 0,
            prev_prob: 0.0,
            peak_prob: 0.0,
            consec_hits: 0,
            cooldown_chunks: 0,
        };
        spotter.reset();
        Ok(spotter)
    }

    pub fn reset(&mut self) {
        self.pcm_tail.clear();
        // Seed initial 240ms with silence so every 1280-sample chunk yields exact 8 frames immediately.
        self.pcm_tail.resize(KWS_WIN_LEN - KWS_HOP_LEN, 0.0);
        self.mel_ring.clear();
        let silence_frame = [(1e-12f32).ln(); KWS_N_MELS];
        for _ in 0..KWS_WIN_FRAMES {
            self.mel_ring.push_back(silence_frame);
        }
        self.real_frames = 0;
        self.active_hangover = 0;
        self.prev_prob = 0.0;
        self.peak_prob = 0.0;
        self.consec_hits = 0;
        self.cooldown_chunks = 0;
    }

    fn frame_raw_log_mel(&self, frame: &[f32]) -> [f32; KWS_N_MELS] {
        let mut re = [0.0f32; KWS_N_FFT];
        let mut im = [0.0f32; KWS_N_FFT];
        for i in 0..KWS_WIN_LEN {
            re[self.bitrev[i]] = frame[i] * self.hann[i];
        }

        // Iterative Cooley-Tukey radix-2 FFT
        let mut tw_off = 0usize;
        let mut len = 2usize;
        while len <= KWS_N_FFT {
            let half = len / 2;
            let mut start = 0usize;
            while start < KWS_N_FFT {
                for j in 0..half {
                    let (wr, wi) = self.twiddles[tw_off + j];
                    let even = start + j;
                    let odd = even + half;
                    let tr = wr * re[odd] - wi * im[odd];
                    let ti = wr * im[odd] + wi * re[odd];
                    let ur = re[even];
                    let ui = im[even];
                    re[even] = ur + tr;
                    im[even] = ui + ti;
                    re[odd] = ur - tr;
                    im[odd] = ui - ti;
                }
                start += len;
            }
            tw_off += half;
            len <<= 1;
        }

        let mut power = [0.0f32; KWS_N_BINS];
        for k in 0..KWS_N_BINS {
            power[k] = re[k] * re[k] + im[k] * im[k];
        }

        let mut out = [0.0f32; KWS_N_MELS];
        for m in 0..KWS_N_MELS {
            let row = &self.mel_basis[m * KWS_N_BINS..(m + 1) * KWS_N_BINS];
            let mut sum = 0.0f32;
            for k in 0..KWS_N_BINS {
                sum += row[k] * power[k];
            }
            out[m] = (sum + 1e-12).ln();
        }
        out
    }

    /// Evaluates an exact `KWS_WIN_SAMPLES` (23280) window and returns `(raw_logit, prob, first8_norm_features)`.
    #[allow(dead_code)]
    pub fn score_exact_window(&self, samples: &[f32]) -> Result<(f32, f32, [f32; 8]), String> {
        if samples.len() != KWS_WIN_SAMPLES {
            return Err(format!("Expected {} samples, got {}", KWS_WIN_SAMPLES, samples.len()));
        }
        let mut frames = Vec::with_capacity(KWS_WIN_FRAMES);
        for t in 0..KWS_WIN_FRAMES {
            let start = t * KWS_HOP_LEN;
            frames.push(self.frame_raw_log_mel(&samples[start..start + KWS_WIN_LEN]));
        }
        let feat = normalize_mel_window(frames.iter());
        let first8 = [
            feat[0], feat[1], feat[2], feat[3], feat[4], feat[5], feat[6], feat[7],
        ];
        let logit = self.forward_features(&feat);
        let prob = 1.0 / (1.0 + (-logit).exp());
        Ok((logit, prob, first8))
    }

    pub fn current_prob(&self) -> f32 {
        if self.mel_ring.len() < KWS_WIN_FRAMES {
            return 0.0;
        }
        let feat = normalize_mel_window(self.mel_ring.iter());
        let logit = self.forward_features(&feat);
        1.0 / (1.0 + (-logit).exp())
    }

    /// Feed an 80ms (1280-sample) chunk of clean `HPF + 2x` mic audio (`boosted_in`).
    pub fn process_f32_chunk(&mut self, clean_chunk: &[f32], chunk_is_voiced: bool) -> Option<NeuralWakeHit> {
        if clean_chunk.is_empty() {
            return None;
        }
        self.pcm_tail.extend_from_slice(clean_chunk);
        let mut new_frames = false;
        while self.pcm_tail.len() >= KWS_WIN_LEN {
            let frame = self.frame_raw_log_mel(&self.pcm_tail[0..KWS_WIN_LEN]);
            if self.mel_ring.len() >= KWS_WIN_FRAMES {
                self.mel_ring.pop_front();
            }
            self.mel_ring.push_back(frame);
            self.real_frames = self.real_frames.saturating_add(1);
            self.pcm_tail.drain(0..KWS_HOP_LEN);
            new_frames = true;
        }
        if !new_frames || self.mel_ring.len() < KWS_WIN_FRAMES || self.real_frames < 48 {
            return None;
        }

        if self.cooldown_chunks > 0 {
            self.cooldown_chunks -= 1;
            self.prev_prob = 0.0;
            self.peak_prob = 0.0;
            self.consec_hits = 0;
            return None;
        }

        let eff_thresh = self.threshold.max(0.72);

        // Keep evaluating for 480ms (6 chunks) after speech stops so trailing silence alignment hits peak cleanly!
        let rms_sq: f32 = clean_chunk.iter().map(|&s| s * s).sum::<f32>() / clean_chunk.len() as f32;
        if rms_sq >= 0.00045 * 0.00045 {
            self.active_hangover = 6;
        } else if self.active_hangover > 0 {
            self.active_hangover -= 1;
        } else if self.prev_prob < eff_thresh * 0.70 {
            self.prev_prob = 0.0;
            self.peak_prob = 0.0;
            self.consec_hits = 0;
            return None;
        }

        let prob = self.current_prob();
        self.peak_prob = self.peak_prob.max(prob);

        if prob >= eff_thresh * 0.78 {
            self.consec_hits = self.consec_hits.saturating_add(1);
        } else {
            self.consec_hits = 0;
            if prob < eff_thresh * 0.55 {
                self.peak_prob = 0.0;
            }
        }

        // Trigger immediately only on extreme confidence (>=0.94) or >= eff_thresh confirmed across 2 windows
        let strong_single = prob >= 0.94;
        let confirmed_double = self.consec_hits >= 2 && self.peak_prob >= eff_thresh;
        let triggered = strong_single || confirmed_double;

        let out = if triggered {
            let hit = NeuralWakeHit {
                tag: "HeyMimir".to_string(),
                prob,
                peak_prob: self.peak_prob,
                has_trailing_speech: chunk_is_voiced,
            };
            self.cooldown_chunks = 10; // ~0.80s refractory guard
            self.consec_hits = 0;
            self.peak_prob = 0.0;
            Some(hit)
        } else {
            None
        };
        self.prev_prob = prob;
        out
    }

    #[allow(dead_code)]
    pub fn last_prob(&self) -> f32 {
        self.prev_prob
    }

    fn forward_features(&self, x: &[f32]) -> f32 {
        // [1, 48, 144] -> stem -> [36, 24, 72]
        let mut h = conv2d_relu(x, &self.stem, 48, 144, None);
        // ds1 residual [36, 24, 72]
        let dw1 = depthwise_relu(&h, &self.ds1_dw, 24, 72);
        h = pointwise_relu(&dw1, &self.ds1_pw, 24, 72, Some(&h));
        // ds2 downsample -> [48, 12, 36]
        let dw2 = depthwise_relu(&h, &self.ds2_dw, 24, 72);
        h = pointwise_relu(&dw2, &self.ds2_pw, 12, 36, None);
        // ds3 residual [48, 12, 36]
        let dw3 = depthwise_relu(&h, &self.ds3_dw, 12, 36);
        h = pointwise_relu(&dw3, &self.ds3_pw, 12, 36, Some(&h));
        // ds4 downsample -> [48, 6, 18]
        let dw4 = depthwise_relu(&h, &self.ds4_dw, 12, 36);
        h = pointwise_relu(&dw4, &self.ds4_pw, 6, 18, None);
        // ds5 residual [48, 6, 18]
        let dw5 = depthwise_relu(&h, &self.ds5_dw, 6, 18);
        h = pointwise_relu(&dw5, &self.ds5_pw, 6, 18, Some(&h));

        // 3 freq bands (2 each) x 6 time slots (3 each) -> 864
        let mut pooled = [0.0f32; 864];
        for c in 0..48 {
            let c_off = c * 6 * 18;
            for fg in 0..3 {
                for tg in 0..6 {
                    let mut sum = 0.0f32;
                    for fy in 0..2 {
                        let y = fg * 2 + fy;
                        let row = c_off + y * 18;
                        for tx in 0..3 {
                            sum += h[row + tg * 3 + tx];
                        }
                    }
                    pooled[(c * 3 + fg) * 6 + tg] = sum * (1.0 / 6.0);
                }
            }
        }

        let mut hidden = [0.0f32; 56];
        for o in 0..56 {
            let mut acc = self.fc1.b[o];
            let row = &self.fc1.w[o * 864..(o + 1) * 864];
            for i in 0..864 {
                acc += row[i] * pooled[i];
            }
            hidden[o] = acc.max(0.0);
        }

        let mut logit = self.fc2.b[0];
        for i in 0..56 {
            logit += self.fc2.w[i] * hidden[i];
        }
        logit
    }
}

fn normalize_mel_window<'a, I>(frames: I) -> Vec<f32>
where
    I: Iterator<Item = &'a [f32; KWS_N_MELS]> + Clone,
{
    let plane = KWS_N_MELS * KWS_WIN_FRAMES;
    let mut out = vec![0.0f32; plane * 2];
    let mut max_v = f32::NEG_INFINITY;
    for (t, fr) in frames.enumerate() {
        for m in 0..KWS_N_MELS {
            let v = fr[m];
            if v > max_v {
                max_v = v;
            }
            out[m * KWS_WIN_FRAMES + t] = v;
        }
    }
    let floor = max_v - CLAMP_NATS;
    let mut g_sum = 0.0f32;
    for v in out[..plane].iter_mut() {
        if *v < floor {
            *v = floor;
        }
        g_sum += *v;
    }

    // Channel 1: Per-Band CMN + global std (cancels narrowband tones/buzz & microphone EQ tilt)
    let mut c_var_sum = 0.0f32;
    for m in 0..KWS_N_MELS {
        let row_s = m * KWS_WIN_FRAMES;
        let row_e = row_s + KWS_WIN_FRAMES;
        let mut row_sum = 0.0f32;
        for idx in row_s..row_e {
            row_sum += out[idx];
        }
        let row_mean = row_sum / (KWS_WIN_FRAMES as f32);
        for idx in row_s..row_e {
            let d = out[idx] - row_mean;
            out[plane + idx] = d;
            c_var_sum += d * d;
        }
    }
    let c_std = (c_var_sum / (plane as f32)).sqrt().max(0.8);
    let c_inv = 1.0 / c_std;
    for v in out[plane..].iter_mut() {
        *v *= c_inv;
    }

    // Channel 0: Global 8-nat normalization (preserves relative vowel formant spectral balance)
    let g_mean = g_sum / (plane as f32);
    let mut g_var_sum = 0.0f32;
    for v in out[..plane].iter() {
        let d = *v - g_mean;
        g_var_sum += d * d;
    }
    let g_std = (g_var_sum / (plane as f32)).sqrt().max(MIN_STD);
    let g_inv = 1.0 / g_std;
    for v in out[..plane].iter_mut() {
        *v = (*v - g_mean) * g_inv;
    }
    out
}

fn conv2d_relu(
    input: &[f32],
    layer: &ConvLayer,
    h: usize,
    w: usize,
    residual: Option<&[f32]>,
) -> Vec<f32> {
    let oh_max = (h + 2 * layer.pad - layer.k) / layer.stride + 1;
    let ow_max = (w + 2 * layer.pad - layer.k) / layer.stride + 1;
    let mut out = vec![0.0f32; layer.out_c * oh_max * ow_max];
    for oc in 0..layer.out_c {
        let b_val = layer.b[oc];
        let oc_w_off = oc * layer.in_c * layer.k * layer.k;
        let oc_out_off = oc * oh_max * ow_max;
        for oh in 0..oh_max {
            for ow in 0..ow_max {
                let mut acc = b_val;
                for ic in 0..layer.in_c {
                    let ic_in_off = ic * h * w;
                    let ic_w_off = oc_w_off + ic * layer.k * layer.k;
                    for ky in 0..layer.k {
                        let iy = (oh * layer.stride + ky) as isize - layer.pad as isize;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        let row_in = ic_in_off + (iy as usize) * w;
                        let row_w = ic_w_off + ky * layer.k;
                        for kx in 0..layer.k {
                            let ix = (ow * layer.stride + kx) as isize - layer.pad as isize;
                            if ix >= 0 && ix < w as isize {
                                acc += input[row_in + (ix as usize)] * layer.w[row_w + kx];
                            }
                        }
                    }
                }
                let idx = oc_out_off + oh * ow_max + ow;
                if let Some(res) = residual {
                    acc += res[idx];
                }
                out[idx] = acc.max(0.0);
            }
        }
    }
    out
}

fn depthwise_relu(input: &[f32], layer: &ConvLayer, h: usize, w: usize) -> Vec<f32> {
    let oh_max = (h + 2 * layer.pad - layer.k) / layer.stride + 1;
    let ow_max = (w + 2 * layer.pad - layer.k) / layer.stride + 1;
    let mut out = vec![0.0f32; layer.out_c * oh_max * ow_max];
    for c in 0..layer.out_c {
        let b_val = layer.b[c];
        let w_off = c * layer.k * layer.k;
        let in_off = c * h * w;
        let out_off = c * oh_max * ow_max;
        for oh in 0..oh_max {
            for ow in 0..ow_max {
                let mut acc = b_val;
                for ky in 0..layer.k {
                    let iy = (oh * layer.stride + ky) as isize - layer.pad as isize;
                    if iy < 0 || iy >= h as isize {
                        continue;
                    }
                    let row_in = in_off + (iy as usize) * w;
                    let row_w = w_off + ky * layer.k;
                    for kx in 0..layer.k {
                        let ix = (ow * layer.stride + kx) as isize - layer.pad as isize;
                        if ix >= 0 && ix < w as isize {
                            acc += input[row_in + (ix as usize)] * layer.w[row_w + kx];
                        }
                    }
                }
                out[out_off + oh * ow_max + ow] = acc.max(0.0);
            }
        }
    }
    out
}

fn pointwise_relu(
    input: &[f32],
    layer: &ConvLayer,
    h: usize,
    w: usize,
    residual: Option<&[f32]>,
) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0f32; layer.out_c * hw];
    for oc in 0..layer.out_c {
        let b_val = layer.b[oc];
        let w_row = &layer.w[oc * layer.in_c..(oc + 1) * layer.in_c];
        let out_slice = &mut out[oc * hw..(oc + 1) * hw];
        for p in out_slice.iter_mut() {
            *p = b_val;
        }
        for (ic, &wt) in w_row.iter().enumerate() {
            let in_slice = &input[ic * hw..(ic + 1) * hw];
            for p in 0..hw {
                out_slice[p] += in_slice[p] * wt;
            }
        }
        if let Some(res) = residual {
            let res_slice = &res[oc * hw..(oc + 1) * hw];
            for p in 0..hw {
                out_slice[p] = (out_slice[p] + res_slice[p]).max(0.0);
            }
        } else {
            for p in out_slice.iter_mut() {
                *p = p.max(0.0);
            }
        }
    }
    out
}

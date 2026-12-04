//! Native Windows WASAPI mic capture + WASAPI speaker playback + raw RMS endpointing + Mimir local voice synthesis.

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::io::{Read, Write};
use std::os::windows::process::CommandExt;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

fn shared_tts_agent() -> &'static ureq::Agent {
    static AGENT: OnceLock<ureq::Agent> = OnceLock::new();
    AGENT.get_or_init(|| {
        ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_millis(300))
            .timeout(Duration::from_secs(8))
            .build()
    })
}

const CREATE_NO_WINDOW: u32 = 0x08000000;

fn add_crystal_note(
    buf: &mut [f32],
    sr: usize,
    start_s: f32,
    freq: f32,
    amp: f32,
    decay_s: f32,
) {
    let start_idx = (start_s * sr as f32) as usize;
    let total = buf.len();
    let attack_samples = (0.016 * sr as f32).max(1.0); // 16ms silky fade-in eliminates any click
    for i in start_idx..total {
        let dt = (i - start_idx) as f32 / sr as f32;
        let k = (i - start_idx) as f32;
        let atk = if k < attack_samples {
            let u = k / attack_samples;
            (u * std::f32::consts::FRAC_PI_2).sin().powi(2)
        } else {
            1.0
        };
        let env = atk * (-dt / decay_s).exp();
        if env < 0.0005 && k >= attack_samples {
            break;
        }
        // Warm Gemini-Live-like crystalline shimmer: fundamental + soft octave + subtle fifth & detune
        let w = 2.0 * std::f32::consts::PI * freq * dt;
        let wave = 0.72 * w.sin()
            + 0.16 * (2.0 * w).sin()
            + 0.07 * (1.5 * w).sin()
            + 0.05 * (w * 1.003).sin();
        buf[i] += wave * amp * env;
    }
}

/// Soothing ascending Gemini-Live-style listening chime (D5 -> A5 crystalline bloom).
#[allow(dead_code)]
pub fn build_gemini_listen_chime() -> Vec<f32> {
    let sr = 44100usize;
    let total = (sr as f32 * 0.34) as usize;
    let mut pcm = vec![0.0f32; total];
    add_crystal_note(&mut pcm, sr, 0.000, 587.33, 0.36, 0.13); // D5 warm bloom
    add_crystal_note(&mut pcm, sr, 0.078, 880.00, 0.44, 0.19); // A5 luminous fifth resolve
    let peak = pcm.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    if peak > 1e-4 {
        let s = 0.46 / peak;
        for x in &mut pcm {
            *x *= s;
        }
    }
    pcm
}

/// Matching calming descending chime when listening finishes (A5 -> E5 soft resolve).
#[allow(dead_code)]
pub fn build_gemini_done_chime() -> Vec<f32> {
    let sr = 44100usize;
    let total = (sr as f32 * 0.30) as usize;
    let mut pcm = vec![0.0f32; total];
    add_crystal_note(&mut pcm, sr, 0.000, 880.00, 0.34, 0.11); // A5
    add_crystal_note(&mut pcm, sr, 0.075, 659.25, 0.40, 0.17); // E5 gentle settle
    let peak = pcm.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    if peak > 1e-4 {
        let s = 0.40 / peak;
        for x in &mut pcm {
            *x *= s;
        }
    }
    pcm
}

fn load_embedded_pcm_i16(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
        .collect()
}

/// Custom wake-word detected tune (`C:\Users\Gourav\Downloads\detected.mp3`, 24 kHz mono).
pub fn build_wake_detected_chime() -> Vec<f32> {
    load_embedded_pcm_i16(include_bytes!("../assets/wake_detected_24k.pcm"))
}

/// Custom listening-stopped tune (`C:\Users\Gourav\Downloads\done detection.mp3`, 24 kHz mono).
pub fn build_done_detection_chime() -> Vec<f32> {
    load_embedded_pcm_i16(include_bytes!("../assets/done_detection_24k.pcm"))
}

pub fn build_soft_pip() -> Vec<f32> {
    // Keep standby ready-chime under 150ms (< 3 x 80ms speech chunks) so speaker bleed never falsely trips command VAD as "Oh"
    let sr = 44100usize;
    let total = (sr as f32 * 0.145) as usize;
    let mut pcm = vec![0.0f32; total];
    add_crystal_note(&mut pcm, sr, 0.000, 587.33, 0.30, 0.060);
    add_crystal_note(&mut pcm, sr, 0.048, 880.00, 0.34, 0.090);
    let peak = pcm.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    if peak > 1e-4 {
        let s = 0.30 / peak;
        for x in &mut pcm {
            *x *= s;
        }
    }
    pcm
}

#[allow(dead_code)]
pub fn build_chime_samples(f1: f32, f2: f32) -> Vec<f32> {
    if f1 < f2 {
        build_gemini_listen_chime()
    } else {
        build_gemini_done_chime()
    }
}

#[repr(C)]
struct WaveFormatEx {
    w_format_tag: u16,
    n_channels: u16,
    n_samples_per_sec: u32,
    n_avg_bytes_per_sec: u32,
    n_block_align: u16,
    w_bits_per_sample: u16,
    cb_size: u16,
}

#[repr(C)]
struct WaveHdr {
    lp_data: *mut u8,
    dw_buffer_length: u32,
    dw_bytes_recorded: u32,
    dw_user: usize,
    dw_flags: u32,
    dw_loops: u32,
    lp_next: *mut WaveHdr,
    reserved: usize,
}

#[link(name = "winmm")]
extern "system" {
    fn waveOutOpen(
        phwo: *mut isize,
        u_device_id: u32,
        pwfx: *const WaveFormatEx,
        dw_callback: usize,
        dw_instance: usize,
        fdw_open: u32,
    ) -> u32;
    fn waveOutPrepareHeader(hwo: isize, pwh: *mut WaveHdr, cbwh: u32) -> u32;
    fn waveOutWrite(hwo: isize, pwh: *mut WaveHdr, cbwh: u32) -> u32;
    fn waveOutUnprepareHeader(hwo: isize, pwh: *mut WaveHdr, cbwh: u32) -> u32;
    fn waveOutReset(hwo: isize) -> u32;
    fn waveOutClose(hwo: isize) -> u32;
}

/// Play mono float PCM directly over the default Windows sound device via bounded winmm waveOut.
pub fn play_f32_wasapi(mono_pcm: &[f32], src_sr: u32) -> Result<(), String> {
    if mono_pcm.is_empty() {
        return Ok(());
    }
    let mut pcm16: Vec<i16> = Vec::with_capacity(mono_pcm.len());
    for &s in mono_pcm {
        pcm16.push((s * 32767.0).clamp(-32768.0, 32767.0) as i16);
    }
    let byte_len = (pcm16.len() * 2) as u32;
    let wfx = WaveFormatEx {
        w_format_tag: 1, // WAVE_FORMAT_PCM
        n_channels: 1,
        n_samples_per_sec: src_sr.max(8000),
        n_avg_bytes_per_sec: src_sr.max(8000) * 2,
        n_block_align: 2,
        w_bits_per_sample: 16,
        cb_size: 0,
    };

    unsafe {
        let mut hwo: isize = 0;
        let rc = waveOutOpen(&mut hwo, u32::MAX, &wfx, 0, 0, 0);
        if rc != 0 || hwo == 0 {
            return Err(format!("waveOutOpen failed with code {}", rc));
        }

        let mut hdr = WaveHdr {
            lp_data: pcm16.as_mut_ptr() as *mut u8,
            dw_buffer_length: byte_len,
            dw_bytes_recorded: 0,
            dw_user: 0,
            dw_flags: 0,
            dw_loops: 0,
            lp_next: std::ptr::null_mut(),
            reserved: 0,
        };
        let hdr_sz = std::mem::size_of::<WaveHdr>() as u32;
        let p_rc = waveOutPrepareHeader(hwo, &mut hdr, hdr_sz);
        if p_rc != 0 {
            waveOutClose(hwo);
            return Err(format!("waveOutPrepareHeader failed ({})", p_rc));
        }

        let w_rc = waveOutWrite(hwo, &mut hdr, hdr_sz);
        if w_rc != 0 {
            waveOutUnprepareHeader(hwo, &mut hdr, hdr_sz);
            waveOutClose(hwo);
            return Err(format!("waveOutWrite failed ({})", w_rc));
        }

        let expected_ms = ((mono_pcm.len() as u64 * 1000) / src_sr.max(1) as u64) + 1500;
        let deadline = Instant::now() + Duration::from_millis(expected_ms);
        while (std::ptr::read_volatile(&hdr.dw_flags) & 1) == 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(4));
        }
        // Brief tail settle before returning to capture
        std::thread::sleep(Duration::from_millis(15));
        waveOutReset(hwo);
        waveOutUnprepareHeader(hwo, &mut hdr, hdr_sz);
        waveOutClose(hwo);
    }
    Ok(())
}

/// Fire-and-forget playback on a background thread so chimes never stall speech capture or STT.
pub fn play_f32_wasapi_async(mono_pcm: Vec<f32>, src_sr: u32) {
    std::thread::spawn(move || {
        let _ = play_f32_wasapi(&mono_pcm, src_sr);
    });
}

/// Starts chime playback asynchronously and returns the JoinHandle so processing runs concurrently.
pub fn play_f32_wasapi_handle(mono_pcm: Vec<f32>, src_sr: u32) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let _ = play_f32_wasapi(&mono_pcm, src_sr);
    })
}

pub fn floats_to_wav16k(samples: &[f32]) -> Vec<u8> {
    let mut pcm = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let clamped = (s * 32767.0).clamp(-32768.0, 32767.0) as i16;
        pcm.extend_from_slice(&clamped.to_le_bytes());
    }
    let data_len = pcm.len() as u32;
    let mut wav = Vec::with_capacity(44 + pcm.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&16000u32.to_le_bytes());
    wav.extend_from_slice(&32000u32.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    wav.extend_from_slice(&pcm);
    wav
}

/// Rewrites words whose standard spelling eSpeak/Piper mispronounces (preserving text logs).
pub fn format_for_speech(text: &str) -> String {
    let cleaned = text
        .replace('\u{2019}', "'")
        .replace('\u{2018}', "'")
        .replace(['\u{201C}', '\u{201D}'], "\"")
        .replace(['\u{2014}', '\u{2013}'], ", ")
        .replace(['\u{2010}', '\u{2011}', '\u{2012}', '\u{2015}'], "-")
        .replace('\u{00A0}', " ");
    let text = cleaned.as_str();
    let mut out = String::with_capacity(text.len() + 8);
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let rem = &text[i..];
        let at_start = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        if at_start && rem.get(..6).is_some_and(|w| w.eq_ignore_ascii_case("gourav")) {
            let after = bytes.get(i + 6).copied();
            if after.map_or(true, |b| !b.is_ascii_alphanumeric()) {
                out.push_str("Gawruv");
                i += 6;
                continue;
            }
        }
        if at_start && rem.get(..5).is_some_and(|w| w.eq_ignore_ascii_case("mimir")) {
            let after = bytes.get(i + 5).copied();
            if after.map_or(true, |b| !b.is_ascii_alphanumeric()) {
                out.push_str("Mee-meer");
                i += 5;
                continue;
            }
        }
        let ch = rem.chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn split_tts_chunks(spoken: &str) -> Vec<String> {
    let trimmed = spoken.trim();
    if trimmed.len() <= 75 {
        return vec![trimmed.to_string()];
    }
    let mut parts = Vec::new();
    let mut start = 0usize;
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        let next_is_space = i + 1 == bytes.len() || bytes[i + 1].is_ascii_whitespace();
        let piece_len = i + 1 - start;
        let rem_len = bytes.len().saturating_sub(i + 1);
        let is_sentence_end = matches!(b, b'.' | b'!' | b'?') && next_is_space && piece_len >= 28;
        // Split an overly long opening clause (>95 chars without sentence punctuation) at a comma/semicolon
        // so the first audio chunk starts playing fast while later chunks synthesize in parallel.
        let ahead = &trimmed[start..];
        let near_sentence_end = ahead
            .find(". ")
            .or_else(|| ahead.find("! "))
            .or_else(|| ahead.find("? "))
            .map_or(false, |idx| idx < 95);
        let is_long_first_clause = parts.is_empty()
            && matches!(b, b',' | b';')
            && next_is_space
            && piece_len >= 36
            && rem_len >= 28
            && ahead.len() > 95
            && !near_sentence_end;
        if is_sentence_end || is_long_first_clause {
            let seg = trimmed[start..=i].trim();
            if !seg.is_empty() {
                parts.push(seg.to_string());
            }
            start = i + 1;
            while start < bytes.len() && bytes[start].is_ascii_whitespace() {
                start += 1;
            }
            i = start;
            continue;
        }
        let ch = trimmed[i..].chars().next().unwrap();
        i += ch.len_utf8();
    }
    if start < trimmed.len() {
        let rem = trimmed[start..].trim();
        if !rem.is_empty() {
            if rem.len() < 22 && !parts.is_empty() {
                if let Some(last) = parts.last_mut() {
                    last.push(' ');
                    last.push_str(rem);
                }
            } else {
                parts.push(rem.to_string());
            }
        }
    }
    if parts.is_empty() {
        vec![trimmed.to_string()]
    } else {
        parts
    }
}

fn fetch_tts_pcm(voice_port: u16, spoken_chunk: &str) -> Option<(Vec<f32>, u32)> {
    let url = format!("http://127.0.0.1:{}/tts", voice_port);
    let resp = shared_tts_agent()
        .post(&url)
        .set("Content-Type", "application/json")
        .timeout(Duration::from_secs(10))
        .send_json(serde_json::json!({"text": spoken_chunk}))
        .ok()?;
    let sr: u32 = resp
        .header("X-Sample-Rate")
        .and_then(|s| s.parse().ok())
        .unwrap_or(32000);
    let mut raw = Vec::new();
    if resp.into_reader().read_to_end(&mut raw).is_ok() && raw.len() >= 100 {
        let mono: Vec<f32> = raw
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
            .collect();
        return Some((mono, sr));
    }
    None
}

pub fn speak_mimir(voice_port: u16, piper_exe: &str, model_onnx: &str, text: &str) -> Result<(), String> {
    if text.trim().is_empty() {
        return Ok(());
    }
    let spoken = format_for_speech(text);
    let chunks = split_tts_chunks(&spoken);
    if chunks.len() <= 1 {
        if let Some((mono, sr)) = fetch_tts_pcm(voice_port, &spoken) {
            return play_f32_wasapi(&mono, sr);
        }
        return speak_piper_ryan(piper_exe, model_onnx, text);
    }

    // Pipeline multi-sentence TTS: play Sentence 1 immediately while background thread synthesizes Sentence 2+
    let Some((first_pcm, first_sr)) = fetch_tts_pcm(voice_port, &chunks[0]) else {
        return speak_piper_ryan(piper_exe, model_onnx, text);
    };
    let rest_chunks = chunks[1..].to_vec();
    let (tx, rx) = mpsc::sync_channel::<Option<(Vec<f32>, u32)>>(4);
    std::thread::spawn(move || {
        for ch in rest_chunks {
            if tx.send(fetch_tts_pcm(voice_port, &ch)).is_err() {
                break;
            }
        }
    });

    play_f32_wasapi(&first_pcm, first_sr)?;
    while let Ok(item) = rx.recv() {
        if let Some((pcm, sr)) = item {
            play_f32_wasapi(&pcm, sr)?;
        }
    }
    Ok(())
}

pub fn speak_piper_ryan(piper_exe: &str, model_onnx: &str, text: &str) -> Result<(), String> {
    if text.trim().is_empty() {
        return Ok(());
    }
    let spoken = format_for_speech(text);
    let text = spoken.as_str();
    let mut child = Command::new(piper_exe)
        .args(["--model", model_onnx, "--length_scale", "0.94", "--output-raw"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .map_err(|e| format!("Failed spawning piper.exe: {}", e))?;

    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(text.as_bytes());
        let _ = stdin.write_all(b"\n");
    }

    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if !out.status.success() || out.stdout.len() < 100 {
        return Err(format!("Piper failed status={} bytes={}", out.status, out.stdout.len()));
    }

    let mono: Vec<f32> = out
        .stdout
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
        .collect();
    play_f32_wasapi(&mono, 22050)
}

const MIMIR_MIC_BOOST: f32 = 2.0;
const HPF_ALPHA_16K: f32 = 0.961; // ~100 Hz high-pass at 16 kHz to strip fan/desk rumble

/// Strip sub-100Hz rumble, apply 2x clean software boost (only inside Mimir), and produce crisp AGC audio for KWS.
pub struct SoftMicAgc {
    hpf_init: bool,
    hpf_prev_in: f32,
    hpf_prev_out: f32,
    peak_env: f32,
    smooth_gain: f32,
    pub baseline_raw_rms: f32,
}

impl SoftMicAgc {
    pub fn new() -> Self {
        Self {
            hpf_init: false,
            hpf_prev_in: 0.0,
            hpf_prev_out: 0.0,
            peak_env: 0.012,
            smooth_gain: 18.0,
            baseline_raw_rms: 0.0006,
        }
    }

    /// Filters <100Hz noise and applies 2x Mimir-only boost in-place on `raw_clean`, returning `(boosted_rms, agc_for_kws)`.
    pub fn process_for_kws(&mut self, raw_clean: &mut [f32]) -> (f32, Vec<f32>) {
        if raw_clean.is_empty() {
            return (0.0, Vec::new());
        }
        if !self.hpf_init {
            self.hpf_prev_in = raw_clean[0];
            self.hpf_prev_out = 0.0;
            self.hpf_init = true;
        }

        let mut chunk_peak = 0.0f32;
        let mut sum_sq = 0.0f32;
        for x in raw_clean.iter_mut() {
            let hp = HPF_ALPHA_16K * (self.hpf_prev_out + *x - self.hpf_prev_in);
            self.hpf_prev_in = *x;
            self.hpf_prev_out = hp;

            let clean_2x = (hp * MIMIR_MIC_BOOST).clamp(-0.98, 0.98);
            *x = clean_2x;

            let a = clean_2x.abs();
            if a > chunk_peak {
                chunk_peak = a;
            }
            sum_sq += clean_2x * clean_2x;
        }
        let raw_rms = (sum_sq / raw_clean.len() as f32).sqrt();

        // Track ambient baseline ONLY on quiet background chunks
        if raw_rms < (self.baseline_raw_rms * 1.75).max(0.0028) {
            self.baseline_raw_rms =
                (0.985 * self.baseline_raw_rms + 0.015 * raw_rms).clamp(0.00025, 0.0085);
        }

        let eff_env = chunk_peak.min((raw_rms * 2.8).max(self.baseline_raw_rms * 2.5));
        if eff_env > self.peak_env {
            self.peak_env = 0.45 * self.peak_env + 0.55 * eff_env;
        } else {
            self.peak_env = (0.78 * self.peak_env)
                .max(self.baseline_raw_rms * 2.5)
                .max(0.0025);
        }

        let target_gain = (0.58 / self.peak_env).clamp(1.0, 68.0);
        let alpha_g = if target_gain > self.smooth_gain { 0.55 } else { 0.45 };
        self.smooth_gain = (1.0 - alpha_g) * self.smooth_gain + alpha_g * target_gain;

        let g = self.smooth_gain;
        let boosted = raw_clean.iter().map(|&x| (x * g).clamp(-0.95, 0.95)).collect();
        (raw_rms, boosted)
    }
}

pub struct MicStream {
    _stream: cpal::Stream,
    pub device_name: String,
    pub rx: mpsc::Receiver<Vec<f32>>,
}

pub fn open_wasapi_16k() -> Result<MicStream, String> {
    let host = cpal::default_host();
    let mut chosen = None;
    if let Ok(devs) = host.input_devices() {
        for d in devs {
            if let Ok(name) = d.name() {
                if name.to_ascii_lowercase().contains("usb") {
                    chosen = Some(d);
                    break;
                }
            }
        }
    }
    let device = chosen
        .or_else(|| host.default_input_device())
        .ok_or("No audio input device found")?;
    let device_name = device.name().unwrap_or_else(|_| "Default Mic".into());

    let cfg = device.default_input_config().map_err(|e| e.to_string())?;
    let in_sr = cfg.sample_rate().0;
    let channels = cfg.channels() as usize;
    let stream_cfg: cpal::StreamConfig = cfg.clone().into();

    let (tx, rx): (SyncSender<Vec<f32>>, _) = mpsc::sync_channel(96);

    let mut acc_src: Vec<f32> = Vec::with_capacity(4096);
    let mut out_16k: Vec<f32> = Vec::with_capacity(1280);
    let mut phase = 0.0f64;
    let step = in_sr as f64 / 16000.0;

    let mut push_mono = move |mono: &[f32]| {
        if in_sr == 16000 {
            out_16k.extend_from_slice(mono);
        } else if in_sr == 48000 {
            acc_src.extend_from_slice(mono);
            let n = acc_src.len() / 3;
            for i in 0..n {
                let b = i * 3;
                out_16k.push((acc_src[b] + acc_src[b + 1] + acc_src[b + 2]) * (1.0 / 3.0));
            }
            acc_src.drain(0..n * 3);
        } else {
            acc_src.extend_from_slice(mono);
            while (phase as usize) + 1 < acc_src.len() {
                let idx = phase as usize;
                let frac = (phase - idx as f64) as f32;
                out_16k.push(acc_src[idx] * (1.0 - frac) + acc_src[idx + 1] * frac);
                phase += step;
            }
            let drop_n = phase as usize;
            if drop_n > 0 && drop_n < acc_src.len() {
                acc_src.drain(0..drop_n);
                phase -= drop_n as f64;
            }
        }
        while out_16k.len() >= 1280 {
            let chunk: Vec<f32> = out_16k.drain(0..1280).collect();
            let _ = tx.try_send(chunk);
        }
    };

    let err_fn = |err| eprintln!("WASAPI input error: {}", err);
    let stream = match cfg.sample_format() {
        cpal::SampleFormat::F32 => device.build_input_stream(
            &stream_cfg,
            move |data: &[f32], _| {
                let mut mono = Vec::with_capacity(data.len() / channels.max(1));
                for frame in data.chunks(channels.max(1)) {
                    mono.push(frame[0]);
                }
                push_mono(&mono);
            },
            err_fn,
            None,
        ),
        cpal::SampleFormat::I16 => device.build_input_stream(
            &stream_cfg,
            move |data: &[i16], _| {
                let mut mono = Vec::with_capacity(data.len() / channels.max(1));
                for frame in data.chunks(channels.max(1)) {
                    mono.push(frame[0] as f32 / 32768.0);
                }
                push_mono(&mono);
            },
            err_fn,
            None,
        ),
        other => return Err(format!("Unsupported input format: {:?}", other)),
    }
    .map_err(|e| e.to_string())?;

    stream.play().map_err(|e| e.to_string())?;
    Ok(MicStream {
        _stream: stream,
        device_name,
        rx,
    })
}

pub fn drain_mic(rx: &mpsc::Receiver<Vec<f32>>, dur: Duration) {
    let deadline = Instant::now() + dur;
    while Instant::now() < deadline {
        if rx.recv_timeout(Duration::from_millis(20)).is_err() {
            break;
        }
    }
    while rx.try_recv().is_ok() {}
}

/// Filters out accidental residual self-echo from speakers right after Mimir speaks.
pub fn is_self_echo(stt_text: &str, last_reply: &str) -> bool {
    let norm = |s: &str| -> Vec<String> {
        s.split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(|w| w.to_ascii_lowercase())
            .collect()
    };
    let stt_words = norm(stt_text);
    let reply_words = norm(last_reply);
    if stt_words.len() < 3 || reply_words.is_empty() {
        return false;
    }
    let stt_lower = stt_text.to_ascii_lowercase();
    for ctrl in ["mimir", "turn off", "exit advanced", "stop listening", "good night"] {
        if stt_lower.contains(ctrl) {
            return false;
        }
    }
    let matched = stt_words.iter().filter(|w| reply_words.contains(w)).count();
    matched >= 3 && matched * 4 >= stt_words.len() * 3
}

/// Capture command using RAW RMS against real room baseline, then peak-normalize once at the end.
/// Waits up to 2.0s for speech to begin and requires 2.0s (25 x 80ms chunks) of trailing silence before processing.
pub fn record_command_raw(rx: &mpsc::Receiver<Vec<f32>>, agc: &mut SoftMicAgc) -> Option<Vec<f32>> {
    record_command_raw_opts(rx, agc, 2, 3, None)
}

pub fn record_command_raw_opts(
    rx: &mpsc::Receiver<Vec<f32>>,
    agc: &mut SoftMicAgc,
    wait_secs: u64,
    min_speech_chunks: usize,
    keep_active: Option<&AtomicBool>,
) -> Option<Vec<f32>> {
    record_command_raw_guarded(rx, agc, wait_secs, min_speech_chunks, keep_active, 0)
}

/// Captures user speech while guarding the initial `echo_guard_chunks` against speaker-chime acoustic bleed
/// (preroll keeps early voice intact, while onset waits until past chime echo or strong near-field voice).
pub fn record_command_raw_guarded(
    rx: &mpsc::Receiver<Vec<f32>>,
    agc: &mut SoftMicAgc,
    wait_secs: u64,
    min_speech_chunks: usize,
    keep_active: Option<&AtomicBool>,
    echo_guard_chunks: usize,
) -> Option<Vec<f32>> {
    let mut recorded: Vec<f32> = Vec::with_capacity(16000 * 6);
    let mut speech_started = false;
    let mut speech_chunks = 0usize;
    let mut silence_chunks = 0usize;
    let mut resume_streak = 0usize;
    let mut chunk_idx = 0usize;
    let mut noise_est = agc.baseline_raw_rms.clamp(0.00025, 0.0085);
    let mut speech_peak_rms = 0.0f32;
    let wait_deadline = Instant::now() + Duration::from_secs(wait_secs);
    let hard_deadline = Instant::now() + Duration::from_secs(wait_secs + 12);
    let max_preroll_samples = ((echo_guard_chunks + 3) * 1280).max(3840);
    let trim_preroll_samples = ((echo_guard_chunks + 2) * 1280).max(2560);

    while Instant::now() < hard_deadline {
        if !speech_started && keep_active.map_or(false, |b| !b.load(Ordering::Relaxed)) {
            return None;
        }
        let mut raw_chunk = match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(c) => c,
            Err(_) => {
                if !speech_started && Instant::now() >= wait_deadline {
                    return None;
                }
                continue;
            }
        };

        let (raw_rms, _) = agc.process_for_kws(&mut raw_chunk);
        let onset_thresh = (noise_est * 2.15).max(0.00125);
        let voice_floor = if speech_chunks >= 3 {
            (speech_peak_rms * 0.14).clamp(0.00125, 0.0045)
        } else {
            0.00125
        };
        let continue_thresh = (noise_est * 2.05).max(voice_floor).max(0.00125);
        let thresh = if speech_started { continue_thresh } else { onset_thresh };

        if !speech_started && raw_rms < onset_thresh * 1.35 && chunk_idx >= echo_guard_chunks {
            noise_est = (0.88 * noise_est + 0.12 * raw_rms).clamp(0.00025, 0.0085);
        }

        let is_speech = raw_rms > thresh;
        let allow_onset = chunk_idx >= echo_guard_chunks || raw_rms >= (noise_est * 9.0).max(0.015);
        chunk_idx = chunk_idx.saturating_add(1);

        if !speech_started && (!is_speech || !allow_onset) {
            if recorded.len() >= max_preroll_samples {
                let keep_from = recorded.len().saturating_sub(trim_preroll_samples);
                recorded.drain(0..keep_from);
            }
            recorded.extend_from_slice(&raw_chunk);
            if Instant::now() >= wait_deadline {
                return None;
            }
            continue;
        }

        recorded.extend_from_slice(&raw_chunk);
        if is_speech {
            speech_peak_rms = speech_peak_rms.max(raw_rms);
            if !speech_started {
                speech_started = true;
                speech_chunks += 1;
                silence_chunks = 0;
                resume_streak = 0;
            } else if silence_chunks == 0 {
                speech_chunks += 1;
            } else {
                // Ignore isolated 80ms clicks/breaths during the 2.00s silence tail;
                // only sustained resumed speech (>=160ms) or a clear strong syllable resets silence.
                resume_streak += 1;
                if resume_streak >= 2 || raw_rms >= continue_thresh * 1.90 {
                    speech_chunks += resume_streak;
                    silence_chunks = 0;
                    resume_streak = 0;
                }
            }
        } else if speech_started {
            resume_streak = 0;
            if raw_rms < continue_thresh * 0.90 {
                noise_est = (0.94 * noise_est + 0.06 * raw_rms).clamp(0.00025, 0.0085);
            }
            silence_chunks += 1;
            // User-required 2.00s (25 x 80ms chunks) of trailing silence before processing
            if silence_chunks >= 25 {
                break;
            }
        }
    }

    if speech_chunks < min_speech_chunks {
        return None;
    }

    // Whole-clip peak normalization so quiet USB mic speech sounds loud & crystal clear to Whisper
    let max_peak = recorded
        .iter()
        .fold(0.0f32, |m, &s| m.max(s.abs()));
    if max_peak > 0.0003 {
        let scale = (0.70 / max_peak).clamp(1.0, 80.0);
        for s in recorded.iter_mut() {
            *s = (*s * scale).clamp(-0.98, 0.98);
        }
    }
    Some(recorded)
}

/// After waiting the full 2.00s end-of-speech window, trim trailing silent chunks down to ~240ms
/// so STT uploads less audio, transcribes faster, and avoids trailing-silence hallucinations.
pub fn trim_trailing_silence_for_stt(samples: &[f32]) -> &[f32] {
    if samples.len() <= 16000 {
        return samples;
    }
    let peak = samples.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    let speech_gate = (peak * 0.075).max(0.018);
    let chunk_sz = 1280usize; // 80ms @ 16kHz
    for idx in (0..samples.len()).step_by(chunk_sz).rev() {
        let end = (idx + chunk_sz).min(samples.len());
        let slice = &samples[idx..end];
        let rms = (slice.iter().map(|&x| x * x).sum::<f32>() / slice.len() as f32).sqrt();
        if rms > speech_gate {
            let trimmed_end = (end + 3 * chunk_sz).min(samples.len());
            if trimmed_end >= 4800 {
                return &samples[..trimmed_end];
            }
            break;
        }
    }
    samples
}

#[cfg(test)]
mod tests {
    use super::{record_command_raw, split_tts_chunks, trim_trailing_silence_for_stt, SoftMicAgc};
    use std::sync::mpsc;

    #[test]
    fn test_soft_mic_2x_boost_and_hpf() {
        let mut agc = SoftMicAgc::new();
        // Low-frequency DC + 30Hz rumble should be heavily attenuated
        let mut rumble: Vec<f32> = (0..1280)
            .map(|i| 0.02 + 0.01 * (2.0 * std::f32::consts::PI * 30.0 * i as f32 / 16000.0).sin())
            .collect();
        let (r_rumble, _) = agc.process_for_kws(&mut rumble);

        // Clean 1000Hz voice-band tone should be ~2x boosted
        let mut agc2 = SoftMicAgc::new();
        let mut tone: Vec<f32> = (0..1280)
            .map(|i| 0.01 * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 16000.0).sin())
            .collect();
        let in_rms = (tone.iter().map(|x| x * x).sum::<f32>() / tone.len() as f32).sqrt();
        let (r_tone, boosted) = agc2.process_for_kws(&mut tone);
        assert!(r_tone > in_rms * 1.80, "Expected ~2x clean boost: in={}, out={}", in_rms, r_tone);
        assert!(r_tone > r_rumble * 1.2, "Expected HPF attenuation on rumble vs 1kHz tone");
        let b_peak = boosted.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
        assert!(b_peak > 0.25 && b_peak <= 0.95);
    }

    #[test]
    fn test_split_tts_chunks_pipelines_long_replies() {
        assert_eq!(split_tts_chunks("Your phone is connected."), vec!["Your phone is connected."]);
        let two = split_tts_chunks(
            "Coming up on Wednesday, December 23, you have Hazarat Ali's Birthday. Next is Christmas Eve on December 24."
        );
        assert_eq!(two.len(), 2);
        assert!(two[0].starts_with("Coming up"));
        assert!(two[1].starts_with("Next is"));

        // Long single sentence without periods splits opening clause early for low-latency first audio
        let long_clause = split_tts_chunks(
            "Right now on your desktop PC in Shimla, everything is running smoothly and ready whenever you want to launch something"
        );
        assert_eq!(long_clause.len(), 2);
        assert!(long_clause[0].ends_with(','));
        assert!(long_clause[0].len() < 75);
    }

    #[test]
    fn test_noise_resilient_2s_endpointing_and_stt_trim() {
        let (tx, rx) = mpsc::sync_channel(128);
        let mut agc = SoftMicAgc::new();
        agc.baseline_raw_rms = 0.0006;

        // 8 voiced 1kHz speech chunks (~0.025 raw = ~0.05 boosted RMS)
        let speech_chunk: Vec<f32> = (0..1280)
            .map(|i| 0.035 * (2.0 * std::f32::consts::PI * 900.0 * i as f32 / 16000.0).sin())
            .collect();
        // Realistic room/fan/bump noise chunks (~0.0016 boosted RMS — previously reset silence_chunks!)
        let room_noise_chunk: Vec<f32> = (0..1280)
            .map(|i| 0.0010 * (2.0 * std::f32::consts::PI * 450.0 * i as f32 / 16000.0).sin())
            .collect();
        // Isolated 80ms bump
        let single_blip: Vec<f32> = (0..1280)
            .map(|i| 0.0024 * (2.0 * std::f32::consts::PI * 600.0 * i as f32 / 16000.0).sin())
            .collect();

        for _ in 0..8 {
            tx.send(speech_chunk.clone()).unwrap();
        }
        // 25 trailing room-noise chunks with isolated 80ms bumps at idx 5 and 18 must STILL finish right at ~2s
        for i in 0..28 {
            if i == 5 || i == 18 {
                tx.send(single_blip.clone()).unwrap();
            } else {
                tx.send(room_noise_chunk.clone()).unwrap();
            }
        }
        // Extra chunks that must NEVER be consumed (no 14s stall!)
        for _ in 0..40 {
            tx.send(room_noise_chunk.clone()).unwrap();
        }

        let rec = record_command_raw(&rx, &mut agc).expect("should finish cleanly after ~2s silence");
        assert!(
            rec.len() <= 38 * 1280,
            "Room noise delayed end-of-speech beyond 2s window: len={}",
            rec.len()
        );

        let trimmed = trim_trailing_silence_for_stt(&rec);
        assert!(
            trimmed.len() <= 14 * 1280,
            "STT trim should cut >1.5s of dead tail: trimmed={} full={}",
            trimmed.len(),
            rec.len()
        );
        assert!(trimmed.len() >= 8 * 1280);
    }
}

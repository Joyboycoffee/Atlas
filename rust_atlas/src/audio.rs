//! Native Windows WASAPI mic capture + WASAPI speaker playback + raw RMS endpointing + Piper male voice.

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::io::Write;
use std::os::windows::process::CommandExt;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::Arc;
use std::time::{Duration, Instant};

const CREATE_NO_WINDOW: u32 = 0x08000000;

pub fn build_soft_pip() -> Vec<f32> {
    let sr = 44100usize;
    let n = (sr as f32 * 0.045) as usize;
    let mut pcm = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f32 / sr as f32;
        let env = if i < 160 {
            i as f32 / 160.0
        } else if i > n.saturating_sub(350) {
            ((n - i) as f32 / 350.0).max(0.0)
        } else {
            1.0
        };
        pcm.push((2.0 * std::f32::consts::PI * 740.0 * t).sin() * 0.16 * env);
    }
    pcm
}

pub fn build_chime_samples(f1: f32, f2: f32) -> Vec<f32> {
    let sr = 44100usize;
    let n1 = (sr as f32 * 0.060) as usize;
    let n2 = (sr as f32 * 0.085) as usize;
    let total = n1 + n2;
    let mut pcm = Vec::with_capacity(total);
    for i in 0..total {
        let (t, f, seg_len, seg_idx) = if i < n1 {
            (i as f32 / sr as f32, f1, n1, i)
        } else {
            ((i - n1) as f32 / sr as f32, f2, n2, i - n1)
        };
        let env = if seg_idx < 180 {
            seg_idx as f32 / 180.0
        } else if seg_idx > seg_len.saturating_sub(500) {
            ((seg_len - seg_idx) as f32 / 500.0).max(0.0)
        } else {
            1.0
        };
        pcm.push((2.0 * std::f32::consts::PI * f * t).sin() * 0.60 * env);
    }
    pcm
}

fn resample_linear(src: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if src_sr == dst_sr || src.is_empty() {
        return src.to_vec();
    }
    let ratio = dst_sr as f64 / src_sr as f64;
    let out_len = ((src.len() as f64) * ratio).ceil() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 / ratio;
        let idx = (pos as usize).min(src.len() - 1);
        let next = (idx + 1).min(src.len() - 1);
        let frac = (pos - idx as f64) as f32;
        out.push(src[idx] * (1.0 - frac) + src[next] * frac);
    }
    out
}

/// Play mono float PCM directly over the default Windows WASAPI playback device.
pub fn play_f32_wasapi(mono_pcm: &[f32], src_sr: u32) -> Result<(), String> {
    if mono_pcm.is_empty() {
        return Ok(());
    }
    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .ok_or_else(|| "No default output device found".to_string())?;
    let cfg = device.default_output_config().map_err(|e| e.to_string())?;
    let dst_sr = cfg.sample_rate().0;
    let channels = cfg.channels().max(1) as usize;
    let resampled = Arc::new(resample_linear(mono_pcm, src_sr, dst_sr));
    let pos = Arc::new(AtomicUsize::new(0));
    let finished = Arc::new(AtomicBool::new(false));
    let total_samples = resampled.len();

    let pos_c = pos.clone();
    let buf_c = resampled.clone();
    let fin_c = finished.clone();
    let stream_cfg: cpal::StreamConfig = cfg.clone().into();
    let err_fn = |err| eprintln!("WASAPI output error: {}", err);

    let stream = match cfg.sample_format() {
        cpal::SampleFormat::F32 => device.build_output_stream(
            &stream_cfg,
            move |data: &mut [f32], _| {
                let mut idx = pos_c.load(Ordering::Relaxed);
                for frame in data.chunks_mut(channels) {
                    let s = if idx < total_samples {
                        let v = buf_c[idx];
                        idx += 1;
                        v
                    } else {
                        0.0
                    };
                    for ch in frame.iter_mut() {
                        *ch = s;
                    }
                }
                pos_c.store(idx, Ordering::Relaxed);
                if idx >= total_samples {
                    fin_c.store(true, Ordering::Release);
                }
            },
            err_fn,
            None,
        ),
        cpal::SampleFormat::I16 => device.build_output_stream(
            &stream_cfg,
            move |data: &mut [i16], _| {
                let mut idx = pos_c.load(Ordering::Relaxed);
                for frame in data.chunks_mut(channels) {
                    let s = if idx < total_samples {
                        let v = (buf_c[idx] * 32767.0).clamp(-32768.0, 32767.0) as i16;
                        idx += 1;
                        v
                    } else {
                        0
                    };
                    for ch in frame.iter_mut() {
                        *ch = s;
                    }
                }
                pos_c.store(idx, Ordering::Relaxed);
                if idx >= total_samples {
                    fin_c.store(true, Ordering::Release);
                }
            },
            err_fn,
            None,
        ),
        other => return Err(format!("Unsupported output sample format: {:?}", other)),
    }
    .map_err(|e| e.to_string())?;

    stream.play().map_err(|e| e.to_string())?;
    let expected_ms = ((total_samples as u64 * 1000) / dst_sr.max(1) as u64) + 1200;
    let deadline = Instant::now() + Duration::from_millis(expected_ms);
    while !finished.load(Ordering::Acquire) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    // Wait for Windows audio endpoint buffer to finish playing physical speaker tail
    std::thread::sleep(Duration::from_millis(240));
    drop(stream);
    Ok(())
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
    let mut out = String::with_capacity(text.len() + 8);
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let rem = &text[i..];
        let at_start = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        if at_start && rem.len() >= 6 && rem[..6].eq_ignore_ascii_case("gourav") {
            let after = bytes.get(i + 6).copied();
            if after.map_or(true, |b| !b.is_ascii_alphanumeric()) {
                // Use possessive 's check if followed by 's cleanly; base IPA gɔːɹʌv ("Gawruv")
                out.push_str("Gawruv");
                i += 6;
                continue;
            }
        }
        let ch = rem.chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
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

/// Remove DC offset, measure raw RMS, and produce AGC-boosted samples for wake-word spotting.
pub struct SoftMicAgc {
    dc: f32,
    peak_env: f32,
    smooth_gain: f32,
    pub baseline_raw_rms: f32,
}

impl SoftMicAgc {
    pub fn new() -> Self {
        Self {
            dc: 0.0,
            peak_env: 0.015,
            smooth_gain: 8.0,
            baseline_raw_rms: 0.0006,
        }
    }

    /// Strips DC in-place on `raw_clean`, updates ambient noise floor, returns `(raw_rms, boosted_for_kws)`.
    pub fn process_for_kws(&mut self, raw_clean: &mut [f32]) -> (f32, Vec<f32>) {
        if raw_clean.is_empty() {
            return (0.0, Vec::new());
        }
        let mean: f32 = raw_clean.iter().sum::<f32>() / raw_clean.len() as f32;
        self.dc = 0.92 * self.dc + 0.08 * mean;

        let mut chunk_peak = 0.0f32;
        let mut sum_sq = 0.0f32;
        for x in raw_clean.iter_mut() {
            *x -= self.dc;
            let a = x.abs();
            if a > chunk_peak {
                chunk_peak = a;
            }
            sum_sq += (*x) * (*x);
        }
        let raw_rms = (sum_sq / raw_clean.len() as f32).sqrt();

        // Track ambient baseline ONLY on quiet background chunks
        if raw_rms < (self.baseline_raw_rms * 2.1).max(0.0018) {
            self.baseline_raw_rms = (0.97 * self.baseline_raw_rms + 0.03 * raw_rms).clamp(0.0002, 0.015);
        }

        if chunk_peak > self.peak_env {
            self.peak_env = 0.55 * self.peak_env + 0.45 * chunk_peak;
        } else {
            self.peak_env = (0.985 * self.peak_env).max(self.baseline_raw_rms * 3.5).max(0.004);
        }

        let target_gain = (0.38 / self.peak_env).clamp(1.0, 36.0);
        self.smooth_gain = 0.55 * self.smooth_gain + 0.45 * target_gain;

        let g = self.smooth_gain;
        let boosted = raw_clean.iter().map(|&x| (x * g).clamp(-0.98, 0.98)).collect();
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

/// Filters out accidental residual self-echo from speakers right after Jarvis speaks.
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
    for ctrl in ["jarvis", "turn off", "exit advanced", "stop listening", "good night"] {
        if stt_lower.contains(ctrl) {
            return false;
        }
    }
    let matched = stt_words.iter().filter(|w| reply_words.contains(w)).count();
    matched >= 3 && matched * 4 >= stt_words.len() * 3
}

/// Capture command using RAW RMS against real room baseline, then peak-normalize once at the end.
pub fn record_command_raw(rx: &mpsc::Receiver<Vec<f32>>, agc: &mut SoftMicAgc) -> Option<Vec<f32>> {
    record_command_raw_opts(rx, agc, 6, 2)
}

pub fn record_command_raw_opts(
    rx: &mpsc::Receiver<Vec<f32>>,
    agc: &mut SoftMicAgc,
    wait_secs: u64,
    min_speech_chunks: usize,
) -> Option<Vec<f32>> {
    let mut recorded: Vec<f32> = Vec::with_capacity(16000 * 6);
    let mut speech_started = false;
    let mut speech_chunks = 0usize;
    let mut silence_chunks = 0usize;
    let wait_deadline = Instant::now() + Duration::from_secs(wait_secs);
    let hard_deadline = Instant::now() + Duration::from_secs(wait_secs + 12);
    let silence_limit = 14usize; // 14 * 80ms = 1.12s trailing silence allows brief mid-sentence pauses
    let speech_thresh = (agc.baseline_raw_rms * 2.3).max(0.0012);

    while Instant::now() < hard_deadline {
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
        let is_speech = raw_rms > speech_thresh;

        if !speech_started && !is_speech {
            // Rolling 240ms preroll before speech onset
            if recorded.len() >= 3840 {
                recorded.drain(0..recorded.len() - 2560);
            }
            recorded.extend_from_slice(&raw_chunk);
            if Instant::now() >= wait_deadline {
                return None;
            }
            continue;
        }

        recorded.extend_from_slice(&raw_chunk);
        if is_speech {
            speech_started = true;
            speech_chunks += 1;
            silence_chunks = 0;
        } else if speech_started {
            silence_chunks += 1;
            if silence_chunks >= silence_limit {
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

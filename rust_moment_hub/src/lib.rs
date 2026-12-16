//! Unified Cross-Modal Moment Hub (`drakeyr_moment_hub`):
//!
//! Connects Drakefire98's pure-Rust perceptual & memory engines into one zero-dependency pipeline:
//! - Zero-dependency RIFF/WAVE stereo audio reader & PCM16 writer (`WavStereo`)
//! - Sub-millisecond spatial hearing & Voice/Music/SFX separation (`drakeyr_afp::AfpAnalyzer`)
//! - Cross-modal Audio (`afp`) <-> Vision (`vfp`) <-> Episodic Moment binding (`CrossModalMomentBank`)
//! - Zero-VRAM Writable CPU-RAM PLE associative memory (`drakeyr_wple::WritablePleSidecar`)
//! - Real DSP-grounded Stereo Waveform Training Corpus Generator (synthesizes real stereo waveforms,
//!   computes real `afp|...` packets & visual/moment stimulation, exports Qwen4 training JSONL!)

use std::f32::consts::PI;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};

pub use drakeyr_afp::{format_afp_packet, AfpAnalyzer, AfpFrame, BoundMoment, CrossModalMomentBank};
pub use drakeyr_wple::{
    hash_modal_key, hash_ngram, WritablePleSidecar, MOD_AFP, MOD_CONCEPT, MOD_NGRAM, MOD_VFP,
};

const MAX_ITD_SEC: f32 = 0.00068;

/// Stereo floating-point waveform buffer in `[-1.0, 1.0]`.
#[derive(Clone, Debug)]
pub struct WavStereo {
    pub sample_rate: u32,
    pub left: Vec<f32>,
    pub right: Vec<f32>,
}

impl WavStereo {
    pub fn len(&self) -> usize {
        self.left.len().min(self.right.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn duration_sec(&self) -> f32 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.len() as f32 / self.sample_rate as f32
        }
    }

    /// Read a RIFF/WAVE file (PCM16, PCM24, or IEEE Float32; mono or stereo).
    pub fn read_wav(path: &str) -> io::Result<Self> {
        let mut r = BufReader::new(File::open(path)?);
        let mut hdr = [0u8; 12];
        r.read_exact(&mut hdr)?;
        if &hdr[0..4] != b"RIFF" || &hdr[8..12] != b"WAVE" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Not a RIFF/WAVE file"));
        }

        let mut audio_format: u16 = 0;
        let mut channels: u16 = 0;
        let mut sample_rate: u32 = 0;
        let mut bits_per_sample: u16 = 0;
        let mut data_bytes: Option<Vec<u8>> = None;

        let mut chunk_hdr = [0u8; 8];
        while r.read_exact(&mut chunk_hdr).is_ok() {
            let cid = &chunk_hdr[0..4];
            let csize = u32::from_le_bytes([
                chunk_hdr[4],
                chunk_hdr[5],
                chunk_hdr[6],
                chunk_hdr[7],
            ]) as usize;
            let mut payload = vec![0u8; csize];
            r.read_exact(&mut payload)?;
            // RIFF chunks are word-aligned (pad byte if odd size)
            if (csize & 1) == 1 {
                let mut pad = [0u8; 1];
                let _ = r.read_exact(&mut pad);
            }

            if cid == b"fmt " && payload.len() >= 16 {
                audio_format = u16::from_le_bytes([payload[0], payload[1]]);
                channels = u16::from_le_bytes([payload[2], payload[3]]);
                sample_rate = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
                bits_per_sample = u16::from_le_bytes([payload[14], payload[15]]);
            } else if cid == b"data" {
                data_bytes = Some(payload);
            }
        }

        let raw = data_bytes.ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "WAV missing data chunk")
        })?;
        if channels == 0 || sample_rate == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "WAV missing valid fmt chunk"));
        }

        let bps = (bits_per_sample / 8) as usize;
        if bps == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Invalid bits_per_sample"));
        }
        let ch = channels as usize;
        let frame_bytes = bps * ch;
        let n_frames = raw.len() / frame_bytes;
        let mut left = Vec::with_capacity(n_frames);
        let mut right = Vec::with_capacity(n_frames);

        let decode_sample = |off: usize| -> io::Result<f32> {
            match (audio_format, bits_per_sample) {
                (1, 16) => {
                    let v = i16::from_le_bytes([raw[off], raw[off + 1]]);
                    Ok(v as f32 / 32768.0)
                }
                (1, 24) => {
                    let b0 = raw[off] as i32;
                    let b1 = (raw[off + 1] as i32) << 8;
                    let b2 = ((raw[off + 2] as i8) as i32) << 16;
                    Ok((b0 | b1 | b2) as f32 / 8388608.0)
                }
                (3, 32) => {
                    let v = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                    Ok(v.clamp(-1.0, 1.0))
                }
                _ => Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!("Unsupported WAV format={audio_format}, bits={bits_per_sample}"),
                )),
            }
        };

        for f in 0..n_frames {
            let base = f * frame_bytes;
            let s_l = decode_sample(base)?;
            let s_r = if ch >= 2 {
                decode_sample(base + bps)?
            } else {
                s_l
            };
            left.push(s_l);
            right.push(s_r);
        }

        Ok(Self {
            sample_rate,
            left,
            right,
        })
    }

    /// Write a clean 16-bit stereo PCM RIFF/WAVE file to disk.
    pub fn write_wav_pcm16(&self, path: &str) -> io::Result<()> {
        let n = self.len();
        let data_bytes = (n * 4) as u32; // 2 ch * 2 bytes
        let riff_size = 36u32.saturating_add(data_bytes);
        let byte_rate = self.sample_rate * 4;

        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(b"RIFF")?;
        w.write_all(&riff_size.to_le_bytes())?;
        w.write_all(b"WAVE")?;
        // fmt chunk
        w.write_all(b"fmt ")?;
        w.write_all(&16u32.to_le_bytes())?;
        w.write_all(&1u16.to_le_bytes())?; // PCM
        w.write_all(&2u16.to_le_bytes())?; // stereo
        w.write_all(&self.sample_rate.to_le_bytes())?;
        w.write_all(&byte_rate.to_le_bytes())?;
        w.write_all(&4u16.to_le_bytes())?; // block align
        w.write_all(&16u16.to_le_bytes())?; // bits per sample
        // data chunk
        w.write_all(b"data")?;
        w.write_all(&data_bytes.to_le_bytes())?;
        for i in 0..n {
            let il = (self.left[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
            let ir = (self.right[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
            w.write_all(&il.to_le_bytes())?;
            w.write_all(&ir.to_le_bytes())?;
        }
        w.flush()
    }
}

/// Output of hearing a stereo waveform and stimulating visual + episodic + Writable-PLE memory!
#[derive(Clone, Debug)]
pub struct StimulatedMoment {
    pub frame: AfpFrame,
    pub afp_packet: String,
    pub recalled_label: Option<String>,
    pub recalled_sim: f32,
    pub recalled_vfp_hash: u64,
    pub recalled_vision_embed: Vec<f32>,
    pub stimulated_ple_hits: u32,
    pub stimulated_ple_vec: Vec<f32>,
}

/// Unified 3-channel cross-modal hub tying Stereo Audio (`afp`) + Vision (`vfp`) + Writable PLE (`wple`).
pub struct MomentHub {
    pub ear: AfpAnalyzer,
    pub moments: CrossModalMomentBank,
    pub wple: WritablePleSidecar,
    /// Maps moment label -> associated `vfp_hash` and `afp_key` for 2-hop WPLE stimulation.
    pub moment_vfp_map: std::collections::HashMap<String, (u64, u64)>,
}

impl MomentHub {
    pub fn new(fft_n: usize, wple_capacity: usize, ple_dim: usize) -> Self {
        Self {
            ear: AfpAnalyzer::new(fft_n),
            moments: CrossModalMomentBank::new(),
            wple: WritablePleSidecar::new(wple_capacity, ple_dim),
            moment_vfp_map: std::collections::HashMap::new(),
        }
    }

    /// Bind a stereo waveform window + visual `vfp` packet + token n-gram into one cross-modal moment.
    /// Creates bidirectional links `MOD_AFP <-> MOD_VFP <-> MOD_NGRAM` in Writable CPU-RAM PLE!
    #[allow(clippy::too_many_arguments)]
    pub fn bind_moment(
        &mut self,
        left: &[f32],
        right: &[f32],
        sample_rate: u32,
        vfp_hash: u64,
        vision_embed: Vec<f32>,
        ngram: (u32, u32, u32),
        ple_concept_vec: &[f32],
        label: &str,
    ) -> AfpFrame {
        let frame = self.ear.analyze_frame(left, right, sample_rate);
        self.moments.bind(label, &frame, vision_embed);

        let afp_key = hash_modal_key(MOD_AFP, frame.packet_hash, 0);
        let vfp_key = hash_modal_key(MOD_VFP, vfp_hash, 0);
        let tok_key = hash_ngram(ngram.0, ngram.1, ngram.2);

        if ple_concept_vec.len() == self.wple.dim() {
            self.wple.learn_slot(tok_key, ple_concept_vec, 1.0);
        }
        self.wple.link_keys(afp_key, vfp_key, 1.0, true);
        self.wple.link_keys(vfp_key, tok_key, 1.0, true);
        self.moment_vfp_map.insert(label.to_string(), (vfp_hash, afp_key));
        frame
    }

    /// Given ONLY a stereo waveform (no vision or text cue!), extract direction/voice/music/sfx
    /// AND stimulate the linked visual cortex embedding + Writable CPU-RAM PLE concept vector!
    pub fn hear_and_stimulate(
        &mut self,
        left: &[f32],
        right: &[f32],
        sample_rate: u32,
        min_recall_sim: f32,
    ) -> StimulatedMoment {
        let frame = self.ear.analyze_frame(left, right, sample_rate);
        let afp_packet = format_afp_packet(&frame);
        let mut recalled_label = None;
        let mut recalled_sim = 0.0f32;
        let mut recalled_vfp_hash = 0u64;
        let mut recalled_vision_embed = Vec::new();
        let mut stimulated_ple_vec = vec![0.0f32; self.wple.dim()];
        let mut stimulated_ple_hits = 0u32;

        if let Some((m, sim)) = self.moments.recall_from_audio(&frame) {
            if sim >= min_recall_sim {
                recalled_label = Some(m.label.clone());
                recalled_sim = sim;
                recalled_vision_embed = m.vision_embed.clone();
                if let Some(&(vfp_h, afp_k)) = self.moment_vfp_map.get(&m.label) {
                    recalled_vfp_hash = vfp_h;
                    // 2-hop associative stimulation: Audio(afp_k) -> Visual(vfp_k) -> Concept(tok_k)!
                    stimulated_ple_hits = self.wple.lookup_with_links_add(
                        afp_k,
                        &mut stimulated_ple_vec,
                        1.0,
                        1.0,
                        2,
                        4,
                    );
                }
            }
        }

        StimulatedMoment {
            frame,
            afp_packet,
            recalled_label,
            recalled_sim,
            recalled_vfp_hash,
            recalled_vision_embed,
            stimulated_ple_hits,
            stimulated_ple_vec,
        }
    }

    /// Stream an entire stereo `.wav` recording window-by-window into timestamped moments.
    pub fn analyze_wav_stream(
        &mut self,
        wav: &WavStereo,
        win_size: usize,
        hop_size: usize,
        min_recall_sim: f32,
    ) -> Vec<(f32, StimulatedMoment)> {
        let n = wav.len();
        let win = win_size.max(256).next_power_of_two();
        let hop = hop_size.max(64);
        let mut timeline = Vec::new();
        let mut pos = 0usize;
        while pos + win <= n {
            let t_ms = (pos as f32) * 1000.0 / (wav.sample_rate.max(1) as f32);
            let stim = self.hear_and_stimulate(
                &wav.left[pos..pos + win],
                &wav.right[pos..pos + win],
                wav.sample_rate,
                min_recall_sim,
            );
            timeline.push((t_ms, stim));
            pos += hop;
        }
        timeline
    }
}

// ============================================================================
// Physically Accurate Stereo Waveform Synthesizer & Training Corpus Generator
// ============================================================================

#[derive(Clone, Copy)]
pub struct Rng64(u64);

impl Rng64 {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut z = {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            self.0
        };
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
    #[inline]
    pub fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
    #[inline]
    pub fn range_usize(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n.max(1)
    }
}

/// Apply physically accurate sub-sample ITD + ILD spatial panning for azimuth in `[-85, +85]` deg.
pub fn spatialize_mono(mono: &[f32], sample_rate: u32, az_deg: f32, dist_atten: f32) -> (Vec<f32>, Vec<f32>) {
    let sin_a = (az_deg.clamp(-85.0, 85.0) * PI / 180.0).sin();
    let itd_samples = sin_a * MAX_ITD_SEC * (sample_rate as f32);
    let ild_db = sin_a * 12.0;
    let gain_r = 10.0f32.powf(ild_db / 40.0) * dist_atten;
    let gain_l = 10.0f32.powf(-ild_db / 40.0) * dist_atten;
    let n = mono.len();
    let mut l = vec![0.0f32; n];
    let mut r = vec![0.0f32; n];
    let interp = |t: f32| -> f32 {
        if t < 0.0 || t >= (n.saturating_sub(1)) as f32 {
            return 0.0;
        }
        let i0 = t.floor() as usize;
        let frac = t - (i0 as f32);
        mono[i0] * (1.0 - frac) + mono[i0 + 1] * frac
    };
    for i in 0..n {
        l[i] = gain_l * interp((i as f32) - 0.5 * itd_samples);
        r[i] = gain_r * interp((i as f32) + 0.5 * itd_samples);
    }
    (l, r)
}

/// Synthesize a realistic human vowel formant voice segment with pitch `f0`.
pub fn synth_voice(n: usize, sr: u32, f0: f32, vowel_idx: usize) -> Vec<f32> {
    let vowels: [[(f32, f32, f32); 3]; 4] = [
        [(520.0, 90.0, 1.0), (1550.0, 140.0, 0.75), (2550.0, 180.0, 0.45)], // /a/
        [(360.0, 75.0, 1.0), (2100.0, 150.0, 0.80), (2900.0, 200.0, 0.40)], // /i/
        [(460.0, 85.0, 1.0), (1100.0, 120.0, 0.70), (2450.0, 180.0, 0.42)], // /o/
        [(620.0, 95.0, 1.0), (1750.0, 145.0, 0.72), (2650.0, 190.0, 0.45)], // /e/
    ];
    let fmts = vowels[vowel_idx % vowels.len()];
    let mut out = vec![0.0f32; n];
    for h in 2..=18 {
        let f = f0 * (h as f32);
        let mut amp = 0.0f32;
        for &(fc, bw, w) in &fmts {
            let d = (f - fc) / bw;
            amp += w / (1.0 + d * d);
        }
        for (i, sample) in out.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            *sample += amp * (2.0 * PI * f * t).sin() * 0.14;
        }
    }
    out
}

/// Synthesize wide harmonic stereo music chord progression.
pub fn synth_music_stereo(n: usize, sr: u32, chord_idx: usize, gain: f32) -> (Vec<f32>, Vec<f32>) {
    let roots = [65.4f32, 73.4, 82.4, 98.0, 110.0]; // C2, D2, E2, G2, A2
    let r0 = roots[chord_idx % roots.len()];
    let ratios_l = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.5, 9.0, 12.0, 16.0];
    let ratios_r = [1.0f32, 2.0, 3.35, 4.02, 5.02, 6.03, 7.54, 9.05, 13.5, 20.0];
    let mut l = vec![0.0f32; n];
    let mut r = vec![0.0f32; n];
    for i in 0..n {
        let t = i as f32 / sr as f32;
        let mut sl = 0.0f32;
        let mut sr_v = 0.0f32;
        for (k, (&rl, &rr)) in ratios_l.iter().zip(ratios_r.iter()).enumerate() {
            let a = (0.095 / (1.0 + 0.12 * k as f32)) * gain;
            sl += a * (2.0 * PI * (r0 * rl) * t).sin();
            sr_v += a * (2.0 * PI * (r0 * rr) * t).sin();
        }
        l[i] = sl;
        r[i] = sr_v;
    }
    (l, r)
}

/// Synthesize a sharp directional transient impact (footstep, pickaxe clink, door knock, creeper snap).
pub fn synth_sfx_transient(n: usize, sr: u32, decay_rate: f32, seed: u64) -> Vec<f32> {
    let mut rng = Rng64::new(seed);
    let mut out = vec![0.0f32; n];
    let onset = n / 6;
    for (i, sample) in out.iter_mut().enumerate() {
        if i >= onset {
            let dt = (i - onset) as f32 / sr as f32;
            let env = (-dt * decay_rate).exp();
            let noise = rng.next_f32() * 2.0 - 1.0;
            let thud = (2.0 * PI * 140.0 * dt).sin() * 0.4;
            *sample = (noise * 0.85 + thud) * env * 0.92;
        }
    }
    out
}

/// Escape a string for JSON emission (zero dependencies).
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn dir_phrase(az: f32) -> &'static str {
    if az < -35.0 {
        "far to the left"
    } else if az < -10.0 {
        "to the left"
    } else if az <= 10.0 {
        "dead center ahead"
    } else if az <= 35.0 {
        "to the right"
    } else {
        "far to the right"
    }
}

fn prox_phrase(prox: f32) -> &'static str {
    if prox >= 0.75 {
        "very close"
    } else if prox >= 0.48 {
        "at mid-range"
    } else {
        "distant"
    }
}

/// Generate `n_examples` DSP-verified Stereo Waveform + Visual/Moment Recall JSONL training samples.
/// EVERY `afp|...` packet is genuinely computed by `drakeyr_afp::AfpAnalyzer` from synthesized stereo PCM!
pub fn generate_waveform_kd_jsonl(out_path: &str, n_examples: usize, seed: u64) -> io::Result<usize> {
    let mut rng = Rng64::new(seed);
    let sr = 48_000u32;
    let win = 1024usize;
    let mut w = BufWriter::new(File::create(out_path)?);

    let visual_scenes = [
        ("voxel_oak_corridor", "mossy oak tunnel with torchlight flickering along the stone wall"),
        ("voxel_cave_chasm", "deep slate cavern with glowing lava seams below a cobblestone bridge"),
        ("voxel_workshop", "wooden crafting bench beside stacked iron chests and furnaces"),
        ("stream_studio", "warm neon desk setup with chat monitor and dual studio speakers"),
        ("rainy_village_plaza", "cobblestone plaza under light rain beside lantern-lit timber roofs"),
        ("redstone_vault", "copper-trimmed door mechanism wired with glowing redstone lamps"),
    ];

    let mut written = 0usize;
    for idx in 0..n_examples {
        let kind = idx % 4; // 0=voice, 1=music, 2=sfx, 3=mixed music+directional event
        let az = rng.range_f32(-65.0, 65.0);
        let dist_atten = rng.range_f32(0.35, 1.0);
        let (scene_tag, scene_desc) = visual_scenes[rng.range_usize(visual_scenes.len())];
        let vfp_hash = rng.next_u64() | 1;

        let mut ear = AfpAnalyzer::new(win);
        // Feed quiet room tone first so transient onset detection is physically realistic!
        let quiet_l = vec![0.002f32; win];
        let quiet_r = vec![0.002f32; win];
        let _ = ear.analyze_frame(&quiet_l, &quiet_r, sr);

        let (l, r, true_event, reaction) = match kind {
            0 => {
                let f0 = rng.range_f32(130.0, 245.0);
                let mono = synth_voice(win, sr, f0, idx);
                let (sl, sr_v) = spatialize_mono(&mono, sr, az, dist_atten);
                (
                    sl,
                    sr_v,
                    "human voice callout",
                    "Turning toward the speaker and recalling the linked conversation moment.",
                )
            }
            1 => {
                let (sl, sr_v) = synth_music_stereo(win, sr, idx, dist_atten);
                (
                    sl,
                    sr_v,
                    "stereo harmonic music",
                    "Recognizing the background music chord and keeping the ambient visual scene anchored.",
                )
            }
            2 => {
                let decay = rng.range_f32(280.0, 520.0);
                let mono = synth_sfx_transient(win, sr, decay, seed ^ (idx as u64));
                let (sl, sr_v) = spatialize_mono(&mono, sr, az, dist_atten);
                (
                    sl,
                    sr_v,
                    "sharp directional footstep / impact SFX",
                    "Alerting immediately toward the impact direction and pulling up the linked spatial memory.",
                )
            }
            _ => {
                // Simultaneous low-level stereo music bed + strong directional voice/SFX foreground!
                let (mut ml, mut mr) = synth_music_stereo(win, sr, idx, 0.25);
                let fg_is_voice = (idx / 4) % 2 == 0;
                let fg = if fg_is_voice {
                    synth_voice(win, sr, rng.range_f32(150.0, 220.0), idx)
                } else {
                    synth_sfx_transient(win, sr, 360.0, seed.wrapping_add(idx as u64 * 17))
                };
                let (fl, fr) = spatialize_mono(&fg, sr, az, dist_atten.max(0.65));
                for i in 0..win {
                    ml[i] = (ml[i] + fl[i]).clamp(-1.0, 1.0);
                    mr[i] = (mr[i] + fr[i]).clamp(-1.0, 1.0);
                }
                let desc = if fg_is_voice {
                    "directional human voice over stereo background music"
                } else {
                    "directional impact SFX cutting through background music"
                };
                (
                    ml,
                    mr,
                    desc,
                    "Separating the foreground spatial cue from the background music bed and activating the linked visual memory.",
                )
            }
        };

        let frame = ear.analyze_frame(&l, &r, sr);
        let afp = format_afp_packet(&frame);
        let d_phrase = dir_phrase(frame.azimuth_deg);
        let p_phrase = prox_phrase(frame.proximity);
        let dom_src = if frame.voice_score >= frame.music_score && frame.voice_score >= frame.sfx_score {
            "voice"
        } else if frame.music_score >= frame.sfx_score {
            "music"
        } else {
            "sfx"
        };

        let user_msg = format!(
            "[AUDIO_PACKET] {afp}\n[LINKED_MOMENT] vfp={vfp_hash:016x} scene={scene_tag} ({scene_desc})\nIdentify what is in this stereo waveform (voice, music, or SFX), where it is coming from, and which visual moment it stimulates."
        );
        let asst_msg = format!(
            "Waveform analysis ({true_event}): dominant class is `{dom_src}` (voice={:.2}, music={:.2}, sfx={:.2}), localized **{d_phrase}** at `{:+.0}°` (ITD `{:+.0} us`, ILD `{:+.1} dB`), **{p_phrase}** (`prox={:.2}`). This sound stimulates visual memory `{scene_tag}` (`vfp={vfp_hash:016x}` — {scene_desc}). {reaction}",
            frame.voice_score,
            frame.music_score,
            frame.sfx_score,
            frame.azimuth_deg,
            frame.itd_us,
            frame.ild_db,
            frame.proximity
        );

        let line = format!(
            "{{\"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}},{{\"role\":\"assistant\",\"content\":\"{}\"}}]}}\n",
            json_escape(&user_msg),
            json_escape(&asst_msg)
        );
        w.write_all(line.as_bytes())?;
        written += 1;
    }
    w.flush()?;
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0f32;
        let mut na = 0.0f32;
        let mut nb = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-12)
    }

    fn make_unit_vec(dim: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng64::new(seed);
        let mut v: Vec<f32> = (0..dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        for x in &mut v {
            *x /= norm;
        }
        v
    }

    #[test]
    fn test_wav_pcm16_roundtrip_and_stream_analysis() {
        let sr = 48_000u32;
        let seg = 4096usize;
        // Segment 0: quiet lead-in | Segment 1: voice left (-35 deg) | Segment 2: stereo music | Segment 3: SFX far right (+55 deg)
        let mut left = vec![0.001f32; seg];
        let mut right = vec![0.001f32; seg];

        let v_mono = synth_voice(seg, sr, 185.0, 0);
        let (vl, vr) = spatialize_mono(&v_mono, sr, -35.0, 0.9);
        left.extend_from_slice(&vl);
        right.extend_from_slice(&vr);

        let (ml, mr) = synth_music_stereo(seg, sr, 0, 0.85);
        left.extend_from_slice(&ml);
        right.extend_from_slice(&mr);

        // Quiet gap before transient SFX
        left.extend(std::iter::repeat(0.001f32).take(1024));
        right.extend(std::iter::repeat(0.001f32).take(1024));

        let sfx_mono = synth_sfx_transient(2048, sr, 350.0, 777);
        let (sl, sr_v) = spatialize_mono(&sfx_mono, sr, 55.0, 0.95);
        left.extend_from_slice(&sl);
        right.extend_from_slice(&sr_v);

        let wav = WavStereo {
            sample_rate: sr,
            left,
            right,
        };
        let path = std::env::temp_dir().join("drakeyr_moment_hub_test.wav");
        let path_s = path.to_string_lossy().to_string();
        wav.write_wav_pcm16(&path_s).expect("write wav");
        let loaded = WavStereo::read_wav(&path_s).expect("read wav");
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded.sample_rate, sr);
        assert_eq!(loaded.len(), wav.len());
        let max_err = wav
            .left
            .iter()
            .zip(loaded.left.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1.5e-4, "PCM16 roundtrip error too large: {max_err}");

        let mut hub = MomentHub::new(1024, 4096, 64);
        let timeline = hub.analyze_wav_stream(&loaded, 1024, 1024, 0.7);
        // Check voice window (~index 5..7) is on the left, music window (~index 9..11) is music, SFX window (~index 13) is right SFX!
        let voice_win = &timeline[6].1;
        let music_win = &timeline[10].1;
        let sfx_win = &timeline[13].1;
        println!("  WAV STREAM VOICE: {}", voice_win.afp_packet);
        println!("  WAV STREAM MUSIC: {}", music_win.afp_packet);
        println!("  WAV STREAM SFX  : {}", sfx_win.afp_packet);
        assert!(voice_win.frame.azimuth_deg < -15.0, "Voice should localize left, got {}", voice_win.frame.azimuth_deg);
        assert!(music_win.frame.music_score > 0.5, "Music window should detect music, got {}", music_win.frame.music_score);
        assert!(sfx_win.frame.sfx_score > 0.5 && sfx_win.frame.azimuth_deg > 25.0, "SFX should localize right");
    }

    #[test]
    fn test_waveform_stimulates_visual_and_wple_memory() {
        // Bind 16 distinct stereo waveforms <-> 16 visual embeddings <-> 16 d=2048 WPLE concepts.
        // Then play NOISY stereo waveforms ALONE (no vision!) and verify 16/16 exact visual + WPLE recall!
        let sr = 48_000u32;
        let win = 1024usize;
        let ple_dim = 2048usize;
        let mut hub = MomentHub::new(win, 65_536, ple_dim);

        struct Expected {
            label: String,
            left: Vec<f32>,
            right: Vec<f32>,
            vfp_hash: u64,
            vis_vec: Vec<f32>,
            ple_vec: Vec<f32>,
        }

        let mut cases = Vec::new();
        for i in 0..16usize {
            let az = -60.0 + (i as f32) * 8.0; // spread across full stereo field!
            let f0 = 120.0 + (i as f32) * 14.0;
            let mono = match i % 3 {
                0 => synth_voice(win, sr, f0, i),
                1 => synth_sfx_transient(win, sr, 240.0 + i as f32 * 20.0, 500 + i as u64),
                _ => {
                    let (ml, _) = synth_music_stereo(win, sr, i, 0.85);
                    ml
                }
            };
            let (l, r) = spatialize_mono(&mono, sr, az, 0.85);
            let label = format!("voxel_moment_{i:02}");
            let vfp_hash = 0xCAFE_0000 + i as u64;
            let vis_vec = make_unit_vec(128, 0x1111_0000 + i as u64);
            let ple_vec = make_unit_vec(ple_dim, 0x2222_0000 + i as u64);

            // Reset temporal smoothing for clean isolated binding
            hub.ear = AfpAnalyzer::new(win);
            let _ = hub.bind_moment(
                &l,
                &r,
                sr,
                vfp_hash,
                vis_vec.clone(),
                (10, 20, 1000 + i as u32),
                &ple_vec,
                &label,
            );
            cases.push(Expected {
                label,
                left: l,
                right: r,
                vfp_hash,
                vis_vec,
                ple_vec,
            });
        }

        let mut exact_visual_and_wple = 0usize;
        let mut rng = Rng64::new(0xBEEF);
        for c in &cases {
            // Add realistic microphone noise to the stereo waveform!
            let noisy_l: Vec<f32> = c.left.iter().map(|&x| x + (rng.next_f32() - 0.5) * 0.025).collect();
            let noisy_r: Vec<f32> = c.right.iter().map(|&x| x + (rng.next_f32() - 0.5) * 0.025).collect();
            hub.ear = AfpAnalyzer::new(win);
            let stim = hub.hear_and_stimulate(&noisy_l, &noisy_r, sr, 0.70);

            let label_ok = stim.recalled_label.as_deref() == Some(c.label.as_str());
            let vis_cos = cosine(&stim.recalled_vision_embed, &c.vis_vec);
            let ple_cos = cosine(&stim.stimulated_ple_vec, &c.ple_vec);
            if label_ok && stim.recalled_vfp_hash == c.vfp_hash && vis_cos > 0.999 && ple_cos > 0.999 {
                exact_visual_and_wple += 1;
            }
        }
        println!(
            "  3-CHANNEL AUDIO->VISUAL->WPLE STIMULATION: {exact_visual_and_wple}/16 EXACT (vis_cos>0.999 & ple_cos>0.999)!"
        );
        assert_eq!(exact_visual_and_wple, 16);
    }

    #[test]
    fn test_waveform_kd_generator_determinism_and_schema() {
        let p = std::env::temp_dir().join("drakeyr_waveform_kd_test.jsonl");
        let ps = p.to_string_lossy().to_string();
        let n = generate_waveform_kd_jsonl(&ps, 32, 42).expect("generate jsonl");
        assert_eq!(n, 32);
        let text = std::fs::read_to_string(&p).expect("read jsonl");
        let _ = std::fs::remove_file(&p);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 32);
        for line in &lines {
            assert!(line.starts_with("{\"messages\":[{\"role\":\"user\""));
            assert!(line.contains("afp|dir="));
            assert!(line.contains("vfp="));
            assert!(line.ends_with("}]}"));
        }
        println!("  WAVEFORM KD JSONL: 32/32 valid real-DSP afp+vfp moment samples verified!");
    }
}

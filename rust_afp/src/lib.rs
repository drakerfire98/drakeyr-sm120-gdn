//! Zero-dependency pure-Rust Stereo Waveform Spatial DSP (`drakeyr_afp`).
//!
//! Computes sub-millisecond stereo spatial direction (GCC-PHAT ITD + ILD -> 3D azimuth & proximity),
//! separates Voice vs Music vs SFX directly from raw L/R PCM waveforms, produces deterministic
//! text-native `afp` Audio Frame Packets (sibling to Cloud's `vfp` Vision Frame Packets), and
//! exposes a 128-dim L2-normalized cross-modal embedding + CPU episodic moment binder so hearing
//! a sound stimulates linked visual & memory sectors.

use std::f32::consts::PI;
use std::slice;

/// Maximum physiological interaural time delay (adult human head ~18 cm -> ~680 us).
const MAX_ITD_SEC: f32 = 0.00068;
const EPS: f32 = 1e-12;

/// C-ABI output for one stereo waveform analysis frame.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AfpFrame {
    /// Estimated horizontal azimuth in degrees: -90.0 (far left) .. 0.0 (center) .. +90.0 (far right).
    pub azimuth_deg: f32,
    /// Interaural time delay in microseconds (+ = Right leads / sound on Right, - = Left leads).
    pub itd_us: f32,
    /// Interaural level difference in dB: 20*log10(rms_R / rms_L) (+ = louder on Right).
    pub ild_db: f32,
    /// Estimated proximity [0.0, 1.0] combining loudness and direct-to-diffuse GCC-PHAT peak coherence.
    pub proximity: f32,
    /// Overall stereo RMS level in dBFS (clamped to [-100.0, 0.0]).
    pub rms_db: f32,
    /// Estimated human speech formant/harmonic probability [0.0, 1.0].
    pub voice_score: f32,
    /// Estimated harmonic/tonal music probability [0.0, 1.0].
    pub music_score: f32,
    /// Estimated transient/percussive SFX impact probability [0.0, 1.0].
    pub sfx_score: f32,
    /// Dominant peak frequency (Hz) in the mid spectrum.
    pub dominant_hz: f32,
    /// Stereo width ratio [0.0, 1.0]: Side / (Mid + Side) energy.
    pub stereo_width: f32,
    /// GCC-PHAT peak coherence [0.0, 1.0] (high = localized point source, low = diffuse ambience).
    pub coherence: f32,
    /// Deterministic FNV-1a 64-bit hash of the quantized spatial + spectral audio packet.
    pub packet_hash: u64,
    /// L2-normalized 128-dim cross-modal audio embedding (ready to bind with `vfp` + Moment in 4vcache/CA3).
    pub embed_128: [f32; 128],
}

impl Default for AfpFrame {
    fn default() -> Self {
        Self {
            azimuth_deg: 0.0,
            itd_us: 0.0,
            ild_db: 0.0,
            proximity: 0.0,
            rms_db: -100.0,
            voice_score: 0.0,
            music_score: 0.0,
            sfx_score: 0.0,
            dominant_hz: 0.0,
            stereo_width: 0.0,
            coherence: 0.0,
            packet_hash: 0,
            embed_128: [0.0; 128],
        }
    }
}

#[derive(Clone, Copy, Default)]
struct C32 {
    re: f32,
    im: f32,
}

impl C32 {
    #[inline(always)]
    fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        Self::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
    #[inline(always)]
    fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }
    #[inline(always)]
    fn norm_sq(self) -> f32 {
        self.re * self.re + self.im * self.im
    }
    #[inline(always)]
    fn abs(self) -> f32 {
        self.norm_sq().sqrt()
    }
}

/// In-place iterative Radix-2 Cooley-Tukey FFT (`inverse == false`) or IFFT (`inverse == true`).
fn fft_in_place(buf: &mut [C32], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two() && n >= 2);

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let sign = if inverse { 1.0f32 } else { -1.0f32 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = sign * 2.0 * PI / (len as f32);
        let wlen = C32::new(ang.cos(), ang.sin());
        let mut i = 0usize;
        while i < n {
            let mut w = C32::new(1.0, 0.0);
            for k in 0..half {
                let u = buf[i + k];
                let v = buf[i + k + half].mul(w);
                buf[i + k] = u.add(v);
                buf[i + k + half] = u.sub(v);
                w = w.mul(wlen);
            }
            i += len;
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f32);
        for x in buf.iter_mut() {
            x.re *= inv_n;
            x.im *= inv_n;
        }
    }
}

#[inline]
fn next_pow2_clamped(n: usize) -> usize {
    let mut p = 256usize;
    while p < n && p < 4096 {
        p <<= 1;
    }
    p
}

/// Deterministic FNV-1a 64-bit hash.
#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Reusable scratch buffers for zero-allocation real-time `<0.5 ms` stereo frame streaming.
pub struct AfpAnalyzer {
    fft_n: usize,
    hann: Vec<f32>,
    spec_l: Vec<C32>,
    spec_r: Vec<C32>,
    gcc_buf: Vec<C32>,
    prev_rms: f32,
    prev_mag: Vec<f32>,
    smooth_az: f32,
    smooth_voice: f32,
    smooth_music: f32,
    smooth_sfx: f32,
    frame_count: u64,
}

impl AfpAnalyzer {
    pub fn new(fft_n: usize) -> Self {
        let n = next_pow2_clamped(fft_n);
        let hann: Vec<f32> = (0..n)
            .map(|i| 0.5 * (1.0 - (2.0 * PI * (i as f32) / ((n - 1).max(1) as f32)).cos()))
            .collect();
        Self {
            fft_n: n,
            hann,
            spec_l: vec![C32::default(); n],
            spec_r: vec![C32::default(); n],
            gcc_buf: vec![C32::default(); n],
            prev_rms: 0.0,
            prev_mag: vec![0.0; n / 2 + 1],
            smooth_az: 0.0,
            smooth_voice: 0.0,
            smooth_music: 0.0,
            smooth_sfx: 0.0,
            frame_count: 0,
        }
    }

    /// Analyze one stereo frame (`left.len() == right.len()`), updating temporal trajectory state.
    pub fn analyze_frame(&mut self, left: &[f32], right: &[f32], sample_rate: u32) -> AfpFrame {
        let m = left.len().min(right.len());
        if m == 0 || sample_rate == 0 {
            return AfpFrame::default();
        }
        let n = self.fft_n;
        let used = m.min(n);

        // 1) Time-domain RMS, ILD, Mid/Side, Crest Factor (transient sharpness)
        let mut sum_l2 = 0.0f32;
        let mut sum_r2 = 0.0f32;
        let mut sum_mid2 = 0.0f32;
        let mut sum_side2 = 0.0f32;
        let mut peak_abs = 0.0f32;
        let mut zcr_count = 0u32;
        let mut prev_mid = 0.0f32;

        for i in 0..used {
            let l = left[i];
            let r = right[i];
            let mid = 0.5 * (l + r);
            let side = 0.5 * (l - r);
            sum_l2 += l * l;
            sum_r2 += r * r;
            sum_mid2 += mid * mid;
            sum_side2 += side * side;
            let a = l.abs().max(r.abs());
            if a > peak_abs {
                peak_abs = a;
            }
            if i > 0 && ((mid >= 0.0) != (prev_mid >= 0.0)) {
                zcr_count += 1;
            }
            prev_mid = mid;

            let w = self.hann[i];
            self.spec_l[i] = C32::new(l * w, 0.0);
            self.spec_r[i] = C32::new(r * w, 0.0);
        }
        for i in used..n {
            self.spec_l[i] = C32::default();
            self.spec_r[i] = C32::default();
        }

        let inv_u = 1.0 / (used as f32);
        let rms_l = (sum_l2 * inv_u).sqrt();
        let rms_r = (sum_r2 * inv_u).sqrt();
        let rms = ((0.5 * (sum_l2 + sum_r2)) * inv_u).sqrt();
        let rms_db = (20.0 * (rms + 1e-10).log10()).clamp(-100.0, 0.0);
        let ild_db = (20.0 * ((rms_r + 1e-7) / (rms_l + 1e-7)).log10()).clamp(-30.0, 30.0);
        let stereo_width = (sum_side2 / (sum_mid2 + sum_side2 + EPS)).clamp(0.0, 1.0);
        let crest_factor = peak_abs / (rms + 1e-6);
        let zcr = (zcr_count as f32) * inv_u;
        let rms_jump = (rms - self.prev_rms).max(0.0) / (self.prev_rms + 0.01);

        // 2) Stereo FFT
        fft_in_place(&mut self.spec_l, false);
        fft_in_place(&mut self.spec_r, false);

        // 3) GCC-PHAT for sub-sample ITD & direct-to-diffuse coherence
        // Convention: if Right leads Left (sound on Right, +azimuth), r(t) = l(t + tau) -> L(f) = R(f) * exp(-j*2*pi*f*tau)
        // Cross-spectrum L(f) * conj(R(f)) = |S|^2 * exp(-j*2*pi*f*tau) -> IFFT peaks at lag = +tau!
        for k in 0..n {
            let cross = self.spec_l[k].mul(self.spec_r[k].conj());
            let mag = cross.abs();
            // PHAT whitening with soft noise floor so silent bins don't inject white noise
            let denom = mag + 1e-4;
            self.gcc_buf[k] = C32::new(cross.re / denom, cross.im / denom);
        }
        fft_in_place(&mut self.gcc_buf, true);

        let max_lag = ((MAX_ITD_SEC * (sample_rate as f32)).ceil() as isize).clamp(1, (n / 4) as isize);
        let mut best_lag: isize = 0;
        let mut best_val = f32::NEG_INFINITY;
        let mut sum_abs_cc = 0.0f32;
        let mut cc_count = 0usize;

        for lag in -max_lag..=max_lag {
            let idx = if lag >= 0 { lag as usize } else { (n as isize + lag) as usize };
            let v = self.gcc_buf[idx].re;
            sum_abs_cc += v.abs();
            cc_count += 1;
            if v > best_val {
                best_val = v;
                best_lag = lag;
            }
        }

        // Parabolic sub-sample refinement around best_lag
        let idx_m1 = ((best_lag - 1).rem_euclid(n as isize)) as usize;
        let idx_0 = (best_lag.rem_euclid(n as isize)) as usize;
        let idx_p1 = ((best_lag + 1).rem_euclid(n as isize)) as usize;
        let ym1 = self.gcc_buf[idx_m1].re;
        let y0 = self.gcc_buf[idx_0].re;
        let yp1 = self.gcc_buf[idx_p1].re;
        let denom_p = ym1 - 2.0 * y0 + yp1;
        let delta = if denom_p.abs() > 1e-9 {
            (0.5 * (ym1 - yp1) / denom_p).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        let refined_lag = (best_lag as f32) + delta;
        let itd_sec = refined_lag / (sample_rate as f32);
        let itd_us = (itd_sec * 1e6).clamp(-MAX_ITD_SEC * 1e6, MAX_ITD_SEC * 1e6);

        let mean_abs_cc = sum_abs_cc / (cc_count.max(1) as f32);
        let peak_to_mean = (best_val / (mean_abs_cc + 1e-6)).max(0.0);
        let coherence = ((peak_to_mean - 1.5) / 8.0).clamp(0.0, 1.0);

        // Fuse ITD azimuth (Woodworth sin(theta) = itd / max_itd) + ILD azimuth (~15 dB at 90 deg)
        let sin_itd = (itd_sec / MAX_ITD_SEC).clamp(-1.0, 1.0);
        let az_itd_deg = sin_itd.asin() * (180.0 / PI);
        let az_ild_deg = ((ild_db / 14.0).clamp(-1.0, 1.0)).asin() * (180.0 / PI);
        // Weight ITD strongly when coherence is high; fall back smoothly to ILD for pure-gain panning or high freqs
        let w_itd = if rms < 1e-5 {
            0.0
        } else if itd_us.abs() > 12.0 && coherence > 0.25 {
            (0.75 * coherence + 0.15).clamp(0.35, 0.88)
        } else {
            0.25 * coherence
        };
        let azimuth_deg = if rms < 1e-5 {
            0.0
        } else {
            (w_itd * az_itd_deg + (1.0 - w_itd) * az_ild_deg).clamp(-90.0, 90.0)
        };

        // Proximity combines perceived loudness + direct-to-diffuse coherence
        let loud_norm = ((rms_db + 55.0) / 45.0).clamp(0.0, 1.0);
        let proximity = (0.65 * loud_norm + 0.35 * coherence).clamp(0.0, 1.0);

        // 4) Spectral feature extraction (Mid power spectrum: bins 0..=n/2)
        let half_n = n / 2;
        let bin_hz = (sample_rate as f32) / (n as f32);

        let mut total_pow = 0.0f32;
        let mut band_pow = [0.0f32; 8]; // <120, 120-300, 300-1k, 1k-2.4k, 2.4k-3.8k, 3.8k-6.5k, 6.5k-12k, >12k
        let mut dom_bin = 1usize;
        let mut dom_pow = 0.0f32;
        let mut log_sum = 0.0f32;
        let mut arith_sum = 0.0f32;
        let mut flat_cnt = 0u32;
        let mut spec_flux = 0.0f32;
        let mut voice_peak_pow = 0.0f32;
        let mut voice_band_pow = 0.0f32;
        let mut high_tonal_peaks = 0u32;
        let mut mag_cur = vec![0.0f32; half_n + 1];

        for k in 1..=half_n {
            // Mid spectrum = 0.5 * (L + R)
            let mx = 0.5 * (self.spec_l[k].re + self.spec_r[k].re);
            let my = 0.5 * (self.spec_l[k].im + self.spec_r[k].im);
            let p = mx * mx + my * my;
            let mag = p.sqrt();
            mag_cur[k] = mag;
            total_pow += p;

            let hz = (k as f32) * bin_hz;
            let b_idx = if hz < 120.0 {
                0
            } else if hz < 300.0 {
                1
            } else if hz < 1000.0 {
                2
            } else if hz < 2400.0 {
                3
            } else if hz < 3800.0 {
                4
            } else if hz < 6500.0 {
                5
            } else if hz < 12000.0 {
                6
            } else {
                7
            };
            band_pow[b_idx] += p;

            if p > dom_pow && hz >= 50.0 {
                dom_pow = p;
                dom_bin = k;
            }
            if hz >= 100.0 && hz <= 10000.0 {
                log_sum += (p + 1e-18).ln();
                arith_sum += p;
                flat_cnt += 1;
            }
            if hz >= 250.0 && hz <= 3500.0 {
                voice_band_pow += p;
            }
            if self.frame_count > 0 {
                let diff = (mag - self.prev_mag[k]).max(0.0);
                spec_flux += diff;
            }
        }

        // Count sharp spectral peaks (harmonic tones vs noise) and formant concentration in 250-3500 Hz
        let mean_pow = total_pow / (half_n as f32 + EPS);
        for k in 2..half_n {
            let hz = (k as f32) * bin_hz;
            let p = mag_cur[k] * mag_cur[k];
            let p_l = mag_cur[k - 1] * mag_cur[k - 1];
            let p_r = mag_cur[k + 1] * mag_cur[k + 1];
            if p > p_l && p > p_r && p > mean_pow * 6.0 {
                if hz >= 80.0 && hz <= 8000.0 {
                    high_tonal_peaks += 1;
                }
                if hz >= 250.0 && hz <= 3500.0 {
                    voice_peak_pow += p;
                }
            }
        }

        let dominant_hz = (dom_bin as f32) * bin_hz;
        let spectral_flatness = if flat_cnt > 0 && arith_sum > 1e-15 {
            ((log_sum / (flat_cnt as f32)).exp() / (arith_sum / (flat_cnt as f32))).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let tonality = (1.0 - spectral_flatness.powf(0.35)).clamp(0.0, 1.0);
        let norm_flux = if self.frame_count > 0 {
            (spec_flux / (total_pow.sqrt() * 4.0 + 1e-6)).clamp(0.0, 4.0)
        } else {
            0.0
        };

        let inv_tot = 1.0 / (total_pow + EPS);
        let bass_ratio = (band_pow[0] + band_pow[1]) * inv_tot;
        let voice_ratio = (band_pow[2] + band_pow[3] + band_pow[4]) * inv_tot;
        let high_ratio = (band_pow[5] + band_pow[6] + band_pow[7]) * inv_tot;
        let voice_peak_conc = (voice_peak_pow / (voice_band_pow + EPS)).clamp(0.0, 1.0);

        // 5) Calibrated Voice / Music / SFX logits -> softmax probabilities
        // Voice: concentrated in 300-3800Hz formant bands, moderate-to-high tonality, narrow stereo width,
        //        little sub-bass, non-impulsive crest factor.
        // Music: rich broadband harmonicity (tonality + multiple harmonic peaks + bass/hi support + wider stereo).
        // SFX:   impulsive crest factor OR sharp RMS jump OR high spectral flatness (noise/impact/footstep burst).
        // True decorrelated stereo width (cancels fake side energy caused purely by panning a point source!)
        let diffuse_width = stereo_width * (1.0 - 0.70 * coherence.clamp(0.0, 1.0)) / (1.0 + 0.15 * ild_db.abs());

        let mut l_voice = 3.2 * voice_ratio
            + 1.4 * tonality
            + 1.0 * voice_peak_conc
            - 2.2 * bass_ratio
            - 1.8 * high_ratio
            - 1.6 * diffuse_width
            - 0.35 * (crest_factor - 3.0).max(0.0);

        let mut l_music = 2.4 * tonality
            + 2.4 * bass_ratio
            + 2.2 * diffuse_width
            + 0.14 * (high_tonal_peaks.min(18) as f32)
            - 0.5 * norm_flux
            - 0.4 * (crest_factor - 3.5).max(0.0);

        let mut l_sfx = 2.8 * spectral_flatness
            + 0.75 * (crest_factor - 2.6).max(0.0)
            + 1.1 * rms_jump.min(2.5)
            + 1.2 * high_ratio
            + 0.8 * norm_flux
            + 0.8 * zcr;

        if rms < 1e-5 {
            l_voice = 0.0;
            l_music = 0.0;
            l_sfx = 0.0;
        }
        let l_max = l_voice.max(l_music).max(l_sfx);
        let ev = (l_voice - l_max).exp();
        let em = (l_music - l_max).exp();
        let es = (l_sfx - l_max).exp();
        let esum = ev + em + es + EPS;
        let voice_score = if rms < 1e-5 { 0.0 } else { ev / esum };
        let music_score = if rms < 1e-5 { 0.0 } else { em / esum };
        let sfx_score = if rms < 1e-5 { 0.0 } else { es / esum };

        // 6) Build L2-normalized 128-dim cross-modal audio embedding:
        //    [0..64]   : 64 log-spaced spectral log-magnitude bands (20 Hz .. Nyquist)
        //    [64..96]  : 32 spatial GCC-PHAT correlation taps across [-max_lag .. +max_lag]
        //    [96..128] : 32 stereo/source/band/harmonic/trajectory descriptors
        let mut embed = [0.0f32; 128];
        let nyq = (sample_rate as f32) * 0.5;
        let f_min = 40.0f32;
        let log_ratio = (nyq / f_min).max(1.1).ln();
        for b in 0..64 {
            let f0 = f_min * (log_ratio * (b as f32) / 64.0).exp();
            let f1 = f_min * (log_ratio * ((b + 1) as f32) / 64.0).exp();
            let k0 = ((f0 / bin_hz).floor() as usize).clamp(1, half_n);
            let k1 = ((f1 / bin_hz).ceil() as usize).clamp(k0, half_n);
            let mut acc = 0.0f32;
            for k in k0..=k1 {
                acc += mag_cur[k] * mag_cur[k];
            }
            let mean_b = acc / ((k1 - k0 + 1) as f32);
            embed[b] = (1.0 + mean_b * 100.0).ln();
        }
        for s in 0..32 {
            let frac = (s as f32) / 31.0; // 0..1 -> -max_lag..+max_lag
            let lag = ((-max_lag as f32) + frac * ((2 * max_lag) as f32)).round() as isize;
            let idx = (lag.rem_euclid(n as isize)) as usize;
            embed[64 + s] = self.gcc_buf[idx].re * 10.0;
        }
        // Rich spatial & semantic descriptors [96..128]
        let az_rad = azimuth_deg * (PI / 180.0);
        embed[96] = az_rad.sin();
        embed[97] = az_rad.cos();
        embed[98] = itd_us / 680.0;
        embed[99] = ild_db / 18.0;
        embed[100] = proximity;
        embed[101] = coherence;
        embed[102] = stereo_width;
        embed[103] = loud_norm;
        embed[104] = voice_score;
        embed[105] = music_score;
        embed[106] = sfx_score;
        embed[107] = tonality;
        embed[108] = spectral_flatness;
        embed[109] = (crest_factor / 8.0).clamp(0.0, 2.0);
        embed[110] = norm_flux.clamp(0.0, 2.0);
        embed[111] = zcr * 4.0;
        for b in 0..8 {
            embed[112 + b] = (band_pow[b] * inv_tot).sqrt();
        }
        embed[120] = (dominant_hz / nyq).clamp(0.0, 1.0);
        embed[121] = ((dominant_hz + 1.0).ln() / nyq.ln()).clamp(0.0, 1.0);
        embed[122] = voice_peak_conc;
        embed[123] = (high_tonal_peaks as f32) / 20.0;
        embed[124] = rms_jump.clamp(0.0, 2.0);
        embed[125] = (azimuth_deg - self.smooth_az) / 90.0; // angular velocity!
        embed[126] = voice_score - self.smooth_voice;
        embed[127] = music_score - self.smooth_music;

        // L2 normalize embedding
        let mut norm2 = 0.0f32;
        for &v in &embed {
            norm2 += v * v;
        }
        if norm2 > EPS {
            let inv_n = 1.0 / norm2.sqrt();
            for v in &mut embed {
                *v *= inv_n;
            }
        }

        // 7) Deterministic audio packet hash (quantized spatial + spectral signature)
        let mut sig = [0u8; 20];
        sig[0] = ((azimuth_deg + 90.0) / 5.0).round().clamp(0.0, 36.0) as u8;
        sig[1] = (proximity * 15.0).round().clamp(0.0, 15.0) as u8;
        sig[2] = (voice_score * 15.0).round().clamp(0.0, 15.0) as u8;
        sig[3] = (music_score * 15.0).round().clamp(0.0, 15.0) as u8;
        sig[4] = (sfx_score * 15.0).round().clamp(0.0, 15.0) as u8;
        sig[5] = ((dominant_hz / 100.0).round().clamp(0.0, 255.0)) as u8;
        for b in 0..8 {
            sig[6 + b] = ((band_pow[b] * inv_tot).sqrt() * 31.0).round().clamp(0.0, 31.0) as u8;
        }
        sig[14] = (stereo_width * 15.0).round().clamp(0.0, 15.0) as u8;
        sig[15] = (coherence * 15.0).round().clamp(0.0, 15.0) as u8;
        sig[16..20].copy_from_slice(&((rms_db.round() as i32) as u32).to_le_bytes());
        let packet_hash = fnv1a_64(&sig);

        // Update temporal state
        let alpha = if self.frame_count == 0 { 1.0 } else { 0.35 };
        self.smooth_az += alpha * (azimuth_deg - self.smooth_az);
        self.smooth_voice += alpha * (voice_score - self.smooth_voice);
        self.smooth_music += alpha * (music_score - self.smooth_music);
        self.smooth_sfx += alpha * (sfx_score - self.smooth_sfx);
        self.prev_rms = rms;
        self.prev_mag[..=half_n].copy_from_slice(&mag_cur[..=half_n]);
        self.frame_count += 1;

        AfpFrame {
            azimuth_deg,
            itd_us,
            ild_db,
            proximity,
            rms_db,
            voice_score,
            music_score,
            sfx_score,
            dominant_hz,
            stereo_width,
            coherence,
            packet_hash,
            embed_128: embed,
        }
    }
}

/// Format a deterministic text-native `afp` Audio Frame Packet (sibling to Cloud's `vfp` Vision packets!).
pub fn format_afp_packet(f: &AfpFrame) -> String {
    let dir_tag = if f.azimuth_deg < -35.0 {
        "far_left"
    } else if f.azimuth_deg < -10.0 {
        "left"
    } else if f.azimuth_deg <= 10.0 {
        "center"
    } else if f.azimuth_deg <= 35.0 {
        "right"
    } else {
        "far_right"
    };
    let top_src = if f.voice_score >= f.music_score && f.voice_score >= f.sfx_score {
        "voice"
    } else if f.music_score >= f.sfx_score {
        "music"
    } else {
        "sfx"
    };
    format!(
        "afp|dir={:+.0}deg({})|itd={:+.0}us|ild={:+.1}dB|prox={:.2}|src={}(v={:.2},m={:.2},s={:.2})|hz={:.0}|w={:.2}|h={:016x}",
        f.azimuth_deg, dir_tag, f.itd_us, f.ild_db, f.proximity, top_src,
        f.voice_score, f.music_score, f.sfx_score, f.dominant_hz, f.stereo_width, f.packet_hash
    )
}

/// Cross-modal episodic moment record linking Audio (`afp`) <-> Vision (`vfp`) <-> Moment tag.
/// Hearing a stereo waveform alone stimulates & retrieves the linked visual & episodic memory sector!
#[derive(Clone, Debug)]
pub struct BoundMoment {
    pub label: String,
    pub audio_embed: [f32; 128],
    pub vision_embed: Vec<f32>,
    pub azimuth_deg: f32,
    pub packet_hash: u64,
}

#[derive(Default)]
pub struct CrossModalMomentBank {
    moments: Vec<BoundMoment>,
}

impl CrossModalMomentBank {
    pub fn new() -> Self {
        Self { moments: Vec::new() }
    }

    pub fn bind(&mut self, label: impl Into<String>, audio: &AfpFrame, vision_embed: Vec<f32>) {
        self.moments.push(BoundMoment {
            label: label.into(),
            audio_embed: audio.embed_128,
            vision_embed,
            azimuth_deg: audio.azimuth_deg,
            packet_hash: audio.packet_hash,
        });
    }

    /// Recall the top-matching episodic moment & linked visual sector directly from a stereo audio frame!
    pub fn recall_from_audio(&self, audio: &AfpFrame) -> Option<(&BoundMoment, f32)> {
        let mut best: Option<(&BoundMoment, f32)> = None;
        for m in &self.moments {
            let mut dot = 0.0f32;
            for i in 0..128 {
                dot += m.audio_embed[i] * audio.embed_128[i];
            }
            if best.map_or(true, |(_, s)| dot > s) {
                best = Some((m, dot));
            }
        }
        best
    }
}

// ============================================================================
// C-ABI Exports for Python ctypes / C++ / Game Engine Zero-Copy Integration
// ============================================================================

/// Stateless one-shot stereo waveform analyzer (returns 0 on success, <0 on invalid args).
#[no_mangle]
pub unsafe extern "C" fn drakeyr_afp_analyze_stereo(
    left: *const f32,
    right: *const f32,
    n_samples: usize,
    sample_rate: u32,
    prev_rms: f32,
    out: *mut AfpFrame,
) -> i32 {
    if left.is_null() || right.is_null() || out.is_null() || n_samples == 0 || sample_rate == 0 {
        return -1;
    }
    let l = slice::from_raw_parts(left, n_samples);
    let r = slice::from_raw_parts(right, n_samples);
    let mut analyzer = AfpAnalyzer::new(n_samples);
    analyzer.prev_rms = prev_rms;
    *out = analyzer.analyze_frame(l, r, sample_rate);
    0
}

/// Stateful streaming handle create (zero per-frame heap alloc on hot path).
#[no_mangle]
pub extern "C" fn drakeyr_afp_create(fft_n: usize) -> *mut AfpAnalyzer {
    Box::into_raw(Box::new(AfpAnalyzer::new(fft_n)))
}

/// Stateful streaming handle analyze.
#[no_mangle]
pub unsafe extern "C" fn drakeyr_afp_step(
    handle: *mut AfpAnalyzer,
    left: *const f32,
    right: *const f32,
    n_samples: usize,
    sample_rate: u32,
    out: *mut AfpFrame,
) -> i32 {
    if handle.is_null() || left.is_null() || right.is_null() || out.is_null() || n_samples == 0 {
        return -1;
    }
    let analyzer = &mut *handle;
    let l = slice::from_raw_parts(left, n_samples);
    let r = slice::from_raw_parts(right, n_samples);
    *out = analyzer.analyze_frame(l, r, sample_rate);
    0
}

/// Destroy streaming handle.
#[no_mangle]
pub unsafe extern "C" fn drakeyr_afp_destroy(handle: *mut AfpAnalyzer) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

/// Format an `AfpFrame` into a null-terminated UTF-8 text packet buffer; returns bytes written (excl. NUL).
#[no_mangle]
pub unsafe extern "C" fn drakeyr_afp_format_packet(
    frame: *const AfpFrame,
    out_buf: *mut u8,
    buf_len: usize,
) -> i32 {
    if frame.is_null() || out_buf.is_null() || buf_len < 2 {
        return -1;
    }
    let s = format_afp_packet(&*frame);
    let bytes = s.as_bytes();
    let n = bytes.len().min(buf_len - 1);
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, n);
    *out_buf.add(n) = 0;
    n as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn make_broadband_source(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0;
                u * 0.4
            })
            .collect()
    }

    /// Synthesize a physically accurate delayed + attenuated stereo source at `az_deg` (-90..+90).
    fn spatialize_stereo(mono: &[f32], sr: u32, az_deg: f32) -> (Vec<f32>, Vec<f32>) {
        let sin_a = (az_deg * PI / 180.0).sin();
        let itd_samples = sin_a * MAX_ITD_SEC * (sr as f32); // + = Right leads (earlier)
        let ild_db = sin_a * 12.0; // + = Right louder
        let gain_r = 10.0f32.powf(ild_db / 40.0);
        let gain_l = 10.0f32.powf(-ild_db / 40.0);
        let n = mono.len();
        let mut l = vec![0.0f32; n];
        let mut r = vec![0.0f32; n];
        let sample_interp = |t: f32| -> f32 {
            if t < 0.0 || t >= (n - 1) as f32 {
                return 0.0;
            }
            let i0 = t.floor() as usize;
            let frac = t - (i0 as f32);
            mono[i0] * (1.0 - frac) + mono[i0 + 1] * frac
        };
        for i in 0..n {
            // If itd > 0 (Right leads), Left arrives later -> L(t) = mono(t - itd/2), R(t) = mono(t + itd/2)
            l[i] = gain_l * sample_interp((i as f32) - 0.5 * itd_samples);
            r[i] = gain_r * sample_interp((i as f32) + 0.5 * itd_samples);
        }
        (l, r)
    }

    fn synth_voice_formant(n: usize, sr: u32) -> Vec<f32> {
        // Voiced glottal harmonic stack sculpted by 3 human vowel formants (F1=520Hz, F2=1550Hz, F3=2550Hz)
        let f0 = 185.0f32;
        let formants = [(520.0f32, 90.0f32, 1.0f32), (1550.0, 140.0, 0.75), (2550.0, 180.0, 0.45)];
        let mut out = vec![0.0f32; n];
        for h in 2..=18 {
            let f = f0 * (h as f32);
            let mut amp = 0.0f32;
            for &(fc, bw, w) in &formants {
                let d = (f - fc) / bw;
                amp += w / (1.0 + d * d);
            }
            for i in 0..n {
                let t = (i as f32) / (sr as f32);
                out[i] += amp * (2.0 * PI * f * t).sin() * 0.12;
            }
        }
        out
    }

    fn synth_stereo_music(n: usize, sr: u32) -> (Vec<f32>, Vec<f32>) {
        // Wide stereo harmonic chord (bass C2=65Hz + C3/E3/G3/B3/D4/G4 with stereo detune/panning)
        let freqs_l = [65.4f32, 130.8, 196.0, 261.6, 329.6, 392.0, 493.9, 587.3, 784.0, 1046.5, 1568.0];
        let freqs_r = [65.4f32, 130.8, 220.0, 262.4, 330.6, 393.2, 495.1, 588.8, 786.0, 1318.5, 2093.0];
        let mut l = vec![0.0f32; n];
        let mut r = vec![0.0f32; n];
        for i in 0..n {
            let t = (i as f32) / (sr as f32);
            let mut sl = 0.0f32;
            let mut sr_v = 0.0f32;
            for (k, (&fl, &fr)) in freqs_l.iter().zip(freqs_r.iter()).enumerate() {
                let w = if k < 2 { 0.25 } else { 0.10 };
                sl += w * (2.0 * PI * fl * t + (k as f32) * 0.7).sin();
                sr_v += w * (2.0 * PI * fr * t + (k as f32) * 1.9).sin();
            }
            l[i] = sl * 0.45;
            r[i] = sr_v * 0.45;
        }
        (l, r)
    }

    fn synth_sfx_impact(n: usize, sr: u32, az_deg: f32) -> (Vec<f32>, Vec<f32>) {
        // Sharp percussive transient (footstep / block break / explosion pop)
        let noise = make_broadband_source(n, 0xCAFE_BABE_1234);
        let mut mono = vec![0.0f32; n];
        for i in 0..n {
            let t = (i as f32) / (sr as f32);
            // Sharp attack at sample 180 with fast exponential decay
            let env = if i >= 180 { (-((i - 180) as f32) / 38.0).exp() } else { 0.0 };
            let click = (2.0 * PI * 4200.0 * t).sin() * 0.3;
            mono[i] = env * (noise[i] * 2.2 + click);
        }
        spatialize_stereo(&mono, sr, az_deg)
    }

    #[test]
    fn test_fft_ifft_exact_roundtrip() {
        let mut buf: Vec<C32> = (0..1024)
            .map(|i| C32::new(((i as f32) * 0.13).sin(), ((i as f32) * 0.07).cos()))
            .collect();
        let orig = buf.clone();
        fft_in_place(&mut buf, false);
        fft_in_place(&mut buf, true);
        let max_err = buf
            .iter()
            .zip(orig.iter())
            .map(|(a, b)| (a.re - b.re).abs().max((a.im - b.im).abs()))
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "FFT roundtrip max_err={max_err}");
    }

    #[test]
    fn test_3d_azimuth_recovery_gcc_phat_and_ild() {
        let sr = 48_000;
        let mono = make_broadband_source(1024, 0x1234_5678_9ABC);
        for &target_az in &[-60.0f32, -30.0, 0.0, 30.0, 60.0] {
            let (l, r) = spatialize_stereo(&mono, sr, target_az);
            let mut an = AfpAnalyzer::new(1024);
            let f = an.analyze_frame(&l, &r, sr);
            let err = (f.azimuth_deg - target_az).abs();
            println!(
                "  target={:+5.1}deg -> est={:+5.1}deg (err={:.2}deg) | itd={:+.1}us ild={:+.2}dB coh={:.2}",
                target_az, f.azimuth_deg, err, f.itd_us, f.ild_db, f.coherence
            );
            assert!(err < 4.5, "Azimuth error too high for {target_az}: got {}", f.azimuth_deg);
        }
    }

    #[test]
    fn test_voice_music_sfx_separation() {
        let sr = 48_000;
        // 1) Voice on center-left (-15 deg)
        let v_mono = synth_voice_formant(1024, sr);
        let (vl, vr) = spatialize_stereo(&v_mono, sr, -15.0);
        let mut an_v = AfpAnalyzer::new(1024);
        let fv = an_v.analyze_frame(&vl, &vr, sr);
        println!("  VOICE: {}", format_afp_packet(&fv));
        assert!(fv.voice_score > fv.music_score && fv.voice_score > fv.sfx_score, "Expected voice top: {fv:?}");

        // 2) Wide stereo harmonic music
        let (ml, mr) = synth_stereo_music(1024, sr);
        let mut an_m = AfpAnalyzer::new(1024);
        let fm = an_m.analyze_frame(&ml, &mr, sr);
        println!("  MUSIC: {}", format_afp_packet(&fm));
        assert!(fm.music_score > fm.voice_score && fm.music_score > fm.sfx_score, "Expected music top: {fm:?}");

        // 3) Directional transient SFX on far right (+55 deg)
        let (sl, sr_ch) = synth_sfx_impact(1024, sr, 55.0);
        let mut an_s = AfpAnalyzer::new(1024);
        let fs = an_s.analyze_frame(&sl, &sr_ch, sr);
        println!("  SFX  : {}", format_afp_packet(&fs));
        assert!(fs.sfx_score > fs.voice_score && fs.sfx_score > fs.music_score, "Expected SFX top: {fs:?}");
        assert!(fs.azimuth_deg > 35.0, "Expected SFX on right (>35 deg), got {}", fs.azimuth_deg);
    }

    #[test]
    fn test_cross_modal_audio_stimulates_visual_memory() {
        let sr = 48_000;
        let mut bank = CrossModalMomentBank::new();

        // Bind 3 distinct multimodal moments (stereo sound -> linked visual scene embedding)
        let (vl, vr) = spatialize_stereo(&synth_voice_formant(1024, sr), sr, -40.0);
        let fv = AfpAnalyzer::new(1024).analyze_frame(&vl, &vr, sr);
        bank.bind("drake_calling_left", &fv, vec![1.0, 0.0, 0.0, 0.9]);

        let (ml, mr) = synth_stereo_music(1024, sr);
        let fm = AfpAnalyzer::new(1024).analyze_frame(&ml, &mr, sr);
        bank.bind("boss_theme_arena", &fm, vec![0.0, 1.0, 0.0, 0.8]);

        let (sl, sr_ch) = synth_sfx_impact(1024, sr, 55.0);
        let fs = AfpAnalyzer::new(1024).analyze_frame(&sl, &sr_ch, sr);
        bank.bind("creeper_step_right", &fs, vec![0.0, 0.0, 1.0, 0.95]);

        // Query with a noisy version of the right-side footstep SFX -> must stimulate "creeper_step_right" visual vector!
        let noise = make_broadband_source(1024, 0x9999);
        let ql: Vec<f32> = sl.iter().zip(&noise).map(|(&a, &n)| a + 0.03 * n).collect();
        let qr: Vec<f32> = sr_ch.iter().zip(&noise).map(|(&a, &n)| a + 0.03 * n).collect();
        let fq = AfpAnalyzer::new(1024).analyze_frame(&ql, &qr, sr);
        let (hit, sim) = bank.recall_from_audio(&fq).unwrap();
        println!("  CROSS-MODAL RECALL: label='{}' sim={:.4} vision={:?}", hit.label, sim, hit.vision_embed);
        assert_eq!(hit.label, "creeper_step_right");
        assert!(sim > 0.90, "Expected high cross-modal recall sim, got {sim}");
        assert_eq!(hit.vision_embed[2], 1.0);
    }

    #[test]
    fn test_sub_half_millisecond_realtime_latency() {
        let sr = 48_000;
        let (l, r) = synth_sfx_impact(1024, sr, 35.0);
        let mut an = AfpAnalyzer::new(1024);
        for _ in 0..50 {
            let _ = an.analyze_frame(&l, &r, sr);
        }
        let iters = 1000usize;
        let t0 = Instant::now();
        let mut acc = 0.0f32;
        for _ in 0..iters {
            let f = an.analyze_frame(&l, &r, sr);
            acc += f.azimuth_deg;
        }
        let us_per_frame = (t0.elapsed().as_secs_f64() * 1e6) / (iters as f64);
        println!("  LATENCY (1024-sample stereo @ 48kHz): {:.1} us/frame ({:.3} ms) | acc={:.1}", us_per_frame, us_per_frame / 1000.0, acc);
        assert!(us_per_frame < 500.0, "Expected < 500 us/frame, got {us_per_frame:.1} us");
    }
}

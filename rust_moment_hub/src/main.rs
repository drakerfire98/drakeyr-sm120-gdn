//! CLI for `drakeyr_moment_hub.exe`:
//! - `--analyze-wav <path.wav> [--win 1024] [--hop 512]`
//! - `--gen-waveform-kd <out.jsonl> [--n 4000] [--seed 42]`
//! - `--demo-wav <out.wav>` (synthesizes a 3-event stereo demo WAV & analyzes it end-to-end)

use std::env;
use std::time::Instant;

use drakeyr_moment_hub::{
    generate_waveform_kd_jsonl, spatialize_mono, synth_music_stereo, synth_sfx_transient,
    synth_voice, MomentHub, WavStereo,
};

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage:");
        eprintln!("  drakeyr_moment_hub.exe --analyze-wav <in.wav> [--win 1024] [--hop 512]");
        eprintln!("  drakeyr_moment_hub.exe --gen-waveform-kd <out.jsonl> [--n 4000] [--seed 42]");
        eprintln!("  drakeyr_moment_hub.exe --demo-wav <out.wav>");
        std::process::exit(1);
    }

    match args[1].as_str() {
        "--analyze-wav" => {
            let path = args.get(2).expect("missing wav path");
            let mut win = 1024usize;
            let mut hop = 512usize;
            let mut i = 3;
            while i < args.len() {
                if args[i] == "--win" && i + 1 < args.len() {
                    win = args[i + 1].parse().unwrap_or(1024);
                    i += 2;
                } else if args[i] == "--hop" && i + 1 < args.len() {
                    hop = args[i + 1].parse().unwrap_or(512);
                    i += 2;
                } else {
                    i += 1;
                }
            }
            let t0 = Instant::now();
            let wav = WavStereo::read_wav(path).expect("failed to read wav");
            let mut hub = MomentHub::new(win, 4096, 64);
            let timeline = hub.analyze_wav_stream(&wav, win, hop, 0.75);
            println!(
                "Analyzed {} ({:.2}s @ {}Hz, {} frames) in {:.2}ms:",
                path,
                wav.duration_sec(),
                wav.sample_rate,
                timeline.len(),
                t0.elapsed().as_secs_f64() * 1000.0
            );
            for (t_ms, stim) in timeline.iter().take(24) {
                println!("  t={:7.1}ms | {}", t_ms, stim.afp_packet);
            }
        }
        "--gen-waveform-kd" => {
            let out_path = args.get(2).expect("missing output jsonl path");
            let mut n = 4000usize;
            let mut seed = 42u64;
            let mut i = 3;
            while i < args.len() {
                if args[i] == "--n" && i + 1 < args.len() {
                    n = args[i + 1].parse().unwrap_or(4000);
                    i += 2;
                } else if args[i] == "--seed" && i + 1 < args.len() {
                    seed = args[i + 1].parse().unwrap_or(42);
                    i += 2;
                } else {
                    i += 1;
                }
            }
            let t0 = Instant::now();
            let written = generate_waveform_kd_jsonl(out_path, n, seed)
                .expect("failed to write waveform KD jsonl");
            let dt = t0.elapsed().as_secs_f64();
            println!(
                "Generated {} real-DSP stereo waveform + visual-moment training samples -> {} in {:.2}s ({:.0} scenes/s)",
                written,
                out_path,
                dt,
                written as f64 / dt.max(1e-6)
            );
        }
        "--demo-wav" => {
            let out_path = args.get(2).expect("missing output wav path");
            let sr = 48_000u32;
            let seg = 12_000usize; // 250ms each
            let mut left = vec![0.001f32; 2048];
            let mut right = vec![0.001f32; 2048];

            let (vl, vr) = spatialize_mono(&synth_voice(seg, sr, 185.0, 0), sr, -40.0, 0.9);
            left.extend_from_slice(&vl);
            right.extend_from_slice(&vr);

            let (ml, mr) = synth_music_stereo(seg, sr, 0, 0.85);
            left.extend_from_slice(&ml);
            right.extend_from_slice(&mr);

            left.extend(std::iter::repeat(0.001f32).take(2048));
            right.extend(std::iter::repeat(0.001f32).take(2048));

            let (sl, sr_v) = spatialize_mono(&synth_sfx_transient(4096, sr, 320.0, 99), sr, 55.0, 0.95);
            left.extend_from_slice(&sl);
            right.extend_from_slice(&sr_v);

            let wav = WavStereo { sample_rate: sr, left, right };
            wav.write_wav_pcm16(out_path).expect("write demo wav");
            let mut hub = MomentHub::new(1024, 4096, 64);
            let timeline = hub.analyze_wav_stream(&wav, 1024, 2048, 0.75);
            println!("Wrote demo stereo WAV -> {} ({:.2}s, {} windows):", out_path, wav.duration_sec(), timeline.len());
            for (t_ms, stim) in &timeline {
                println!("  t={:7.1}ms | {}", t_ms, stim.afp_packet);
            }
        }
        other => {
            eprintln!("Unknown flag: {other}");
            std::process::exit(2);
        }
    }
}

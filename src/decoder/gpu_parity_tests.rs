//! GPU pipeline parity fixtures: each one is decoded with `device` and on the
//! CPU, and the two must show the same frames at the same times, with
//! matching pixels. Streams the GPU can't decode must raise
//! [`GpuUnsupported`], so callers can retry on the CPU.
//!
//! The fixtures are encoded with the ffmpeg CLI at test time, from a
//! synthetic clip. They need an NVIDIA GPU with NVDEC and a CUDA torch
//! build, so they are ignored by default. On a GPU box:
//!
//! ```text
//! cargo test --release --lib gpu_parity -- --ignored --test-threads=1 --nocapture
//! ```

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use anyhow::Context;
use tch::Tensor;
use test_case::test_case;

use super::{
    decode_media, GpuUnsupported, MediaDecodeRequest, MediaSource, ResizeFilter, VideoStreamRequest,
};
use crate::util::test_utils::{init_logger, run_ffmpeg};

/// The fixture directory, shared by the tests of one run.
fn fixture_dir() -> &'static Path {
    static DIR: OnceLock<tempfile::TempDir> = OnceLock::new();
    DIR.get_or_init(|| tempfile::tempdir().expect("creating the fixture directory"))
        .path()
}

/// Encodes fixture `name` (after the fixture it is made from) once per run
/// and returns its path.
fn fixture(name: &str) -> anyhow::Result<PathBuf> {
    static LOCK: Mutex<()> = Mutex::new(());
    match name {
        "base.mp4" => {}
        "corrupt_vp9.webm" => _ = fixture("vp9.webm")?,
        _ => _ = fixture("base.mp4")?,
    }
    let _lock = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = fixture_dir().join(name);
    if !path.exists() {
        // Under a temporary name, so a failed encode leaves no fixture.
        let partial = fixture_dir().join(format!("partial-{name}"));
        encode(name, &partial).with_context(|| format!("encoding fixture {name}"))?;
        std::fs::rename(&partial, &path)?;
    }
    Ok(path)
}

fn s(path: &Path) -> anyhow::Result<&str> {
    path.to_str().context("non-UTF-8 fixture path")
}

/// 4 s of a moving test pattern, softened so chroma interpolation
/// differences between the two paths don't dominate; 2 B-frames.
const BASE: &str = "testsrc2=s=1280x720:r=24:d=4,gblur=sigma=1.5,format=yuv420p";
const VP9_FAST: &[&str] = &[
    "-c:v",
    "libvpx-vp9",
    "-b:v",
    "4M",
    "-deadline",
    "realtime",
    "-cpu-used",
    "8",
];
/// Linear light scaled so that SDR white lands at 400 nits in PQ.
/// The base clip tags only its matrix, so its frames are tagged first.
const TO_LINEAR: &str = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:\
                         range=tv,zscale=t=linear:npl=100,format=gbrpf32le";
const X265: &[&str] = &[
    "-c:v",
    "libx265",
    "-preset",
    "fast",
    "-crf",
    "18",
    "-pix_fmt",
    "yuv420p10le",
];

fn encode(name: &str, out: &Path) -> anyhow::Result<()> {
    let o = s(out)?;
    let base = || -> anyhow::Result<PathBuf> { Ok(fixture_dir().join("base.mp4")) };
    match name {
        "base.mp4" => run_ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            BASE,
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-g",
            "48",
            "-bf",
            "2",
            "-colorspace",
            "bt709",
            "-color_range",
            "tv",
            o,
        ]),
        // H.264/HEVC 4:2:0 crop in 2-pixel units, so odd sizes need VP9
        // (direct NVDEC) or MPEG-4 (FFmpeg's cuvid decoder).
        "odd_vp9.webm" => {
            let b = base()?;
            let mut args = vec!["-i", s(&b)?, "-vf", "scale=853:479"];
            args.extend_from_slice(VP9_FAST);
            args.push(o);
            run_ffmpeg(&args)
        }
        "odd_mpeg4.mp4" => run_ffmpeg(&[
            "-i",
            s(&base()?)?,
            "-vf",
            "scale=853:479",
            "-c:v",
            "mpeg4",
            "-q:v",
            "2",
            o,
        ]),
        "vp9.webm" => {
            let b = base()?;
            let mut args = vec!["-i", s(&b)?];
            args.extend_from_slice(VP9_FAST);
            args.push(o);
            run_ffmpeg(&args)
        }
        // Two-pass VP9 with alt-refs: hidden frames inside superframes.
        "altref2pass.webm" => {
            let b = base()?;
            let log = fixture_dir().join("vp9pass");
            let vp9 = [
                "-i",
                s(&b)?,
                "-c:v",
                "libvpx-vp9",
                "-b:v",
                "2M",
                "-auto-alt-ref",
                "1",
                "-lag-in-frames",
                "25",
                "-passlogfile",
                s(&log)?,
            ];
            run_ffmpeg(&[&vp9[..], &["-pass", "1", "-f", "null", "/dev/null"]].concat())?;
            run_ffmpeg(&[&vp9[..], &["-pass", "2", o]].concat())
        }
        "av1.mp4" => run_ffmpeg(&[
            "-i",
            s(&base()?)?,
            "-c:v",
            "libsvtav1",
            "-preset",
            "10",
            "-crf",
            "35",
            o,
        ]),
        // An edit list that starts mid-GOP: the packets before the cut are
        // decoded but discarded.
        "cut.mp4" => run_ffmpeg(&["-ss", "1.3", "-i", s(&base()?)?, "-c", "copy", o]),
        // Garbage over part of a frame's payload mid-file.
        "corrupt_vp9.webm" => {
            let mut data = std::fs::read(fixture_dir().join("vp9.webm"))?;
            let mid = data.len() / 2;
            for (i, byte) in data[mid..mid + 64].iter_mut().enumerate() {
                *byte = (i * 37 + 11) as u8;
            }
            Ok(std::fs::write(out, data)?)
        }
        // P3 primaries in a PQ stream (no HDR metadata).
        "p3pq.mp4" => {
            let vf = format!(
                "{TO_LINEAR},zscale=p=smpte432:t=smpte2084:m=bt2020nc:r=tv:npl=400,\
                 format=yuv420p10le"
            );
            let b = base()?;
            let mut args = vec!["-i", s(&b)?, "-vf", &vf];
            args.extend_from_slice(X265);
            args.extend_from_slice(&[
                "-x265-params",
                "colorprim=smpte432:transfer=smpte2084:colormatrix=bt2020nc:log-level=error",
                "-color_primaries",
                "smpte432",
                "-color_trc",
                "smpte2084",
                "-colorspace",
                "bt2020nc",
                o,
            ]);
            run_ffmpeg(&args)
        }
        // BT.2020 PQ with HDR10 metadata in the bitstream.
        "pq_meta.mp4" => {
            let vf = format!(
                "{TO_LINEAR},zscale=p=bt2020:t=smpte2084:m=bt2020nc:r=tv:npl=400,\
                 format=yuv420p10le"
            );
            let b = base()?;
            let mut args = vec!["-i", s(&b)?, "-vf", &vf];
            args.extend_from_slice(X265);
            args.extend_from_slice(&[
                "-x265-params",
                "hdr10=1:repeat-headers=1:colorprim=bt2020:transfer=smpte2084:\
                 colormatrix=bt2020nc:master-display=G(13250,34500)B(7500,3000)\
                 R(34000,16000)WP(15635,16450)L(10000000,1):max-cll=1000,400:\
                 log-level=error",
                "-color_primaries",
                "bt2020",
                "-color_trc",
                "smpte2084",
                "-colorspace",
                "bt2020nc",
                o,
            ]);
            run_ffmpeg(&args)
        }
        "hlg.mp4" => {
            let vf = format!(
                "{TO_LINEAR},zscale=p=bt2020:t=arib-std-b67:m=bt2020nc:r=tv:npl=100,\
                 format=yuv420p10le"
            );
            let b = base()?;
            let mut args = vec!["-i", s(&b)?, "-vf", &vf];
            args.extend_from_slice(X265);
            args.extend_from_slice(&[
                "-x265-params",
                "colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc:log-level=error",
                "-color_primaries",
                "bt2020",
                "-color_trc",
                "arib-std-b67",
                "-colorspace",
                "bt2020nc",
                o,
            ]);
            run_ffmpeg(&args)
        }
        "full709.mp4" => run_ffmpeg(&[
            "-i",
            s(&base()?)?,
            "-vf",
            "scale=out_range=pc",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuvj420p",
            "-color_range",
            "pc",
            "-colorspace",
            "bt709",
            o,
        ]),
        "lim601.mp4" => run_ffmpeg(&[
            "-i",
            s(&base()?)?,
            "-vf",
            "scale=out_color_matrix=bt601",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-colorspace",
            "smpte170m",
            "-color_primaries",
            "smpte170m",
            "-color_trc",
            "smpte170m",
            o,
        ]),
        "yuv422.mp4" => run_ffmpeg(&[
            "-i",
            s(&base()?)?,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv422p",
            "-crf",
            "18",
            o,
        ]),
        "ycgco.mp4" => run_ffmpeg(&[
            "-i",
            s(&base()?)?,
            "-c",
            "copy",
            "-bsf:v",
            "h264_metadata=matrix_coefficients=8",
            o,
        ]),
        other => anyhow::bail!("unknown fixture {other}"),
    }
}

/// The test binary must load libtorch_cuda (which registers the CUDA
/// kernels) explicitly; in Python, `import torch` does it.
fn load_torch_cuda() -> anyhow::Result<()> {
    static LOADED: OnceLock<()> = OnceLock::new();
    if LOADED.get().is_none() {
        // SAFETY: loading a shared library runs its initialisers; libtorch_cuda's
        // only register kernels with the already-loaded libtorch.
        let lib = unsafe {
            libloading::os::unix::Library::open(
                Some("libtorch_cuda.so"),
                libloading::os::unix::RTLD_NOW | libloading::os::unix::RTLD_GLOBAL,
            )
        }
        .context("loading libtorch_cuda.so (is this a CUDA torch build?)")?;
        std::mem::forget(lib);
        let _ = LOADED.set(());
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
enum Req {
    /// Every frame at the source size.
    Plain,
    /// 8 fps at the source size.
    Fps8,
    /// 8 fps, antialiased bilinear to 426x240 (the GPU pipeline's resize).
    Small,
    /// 640x360 with the default kernel: FFmpeg's cuvid path with NVDEC's
    /// own scaler.
    NvdecScaler,
    /// 24 fps (the fixtures' own rate): every frame fills a slot, the last
    /// one through its duration, which the CPU's `fps` filter reads from
    /// the packet.
    Fps24,
    /// `Fps24` on the cuvid path (NVDEC's scaler), whose frames carry no
    /// duration.
    NvdecScalerFps24,
}

fn request(req: Req, device: Option<i32>) -> VideoStreamRequest {
    let base = VideoStreamRequest {
        device,
        ..Default::default()
    };
    match req {
        Req::Plain => base,
        Req::Fps8 => VideoStreamRequest {
            frame_rate: Some(8.0),
            ..base
        },
        Req::Small => VideoStreamRequest {
            frame_rate: Some(8.0),
            width: Some(426),
            height: Some(240),
            resize_filter: Some(ResizeFilter::Bilinear),
            ..base
        },
        Req::NvdecScaler => VideoStreamRequest {
            width: Some(640),
            height: Some(360),
            ..base
        },
        Req::Fps24 => VideoStreamRequest {
            frame_rate: Some(24.0),
            ..base
        },
        Req::NvdecScalerFps24 => VideoStreamRequest {
            frame_rate: Some(24.0),
            width: Some(640),
            height: Some(360),
            ..base
        },
    }
}

fn decode(
    path: &Path,
    video: VideoStreamRequest,
    window: Option<(f64, f64)>,
) -> anyhow::Result<(Tensor, Vec<f64>)> {
    let mut streams = decode_media(
        MediaDecodeRequest {
            source: MediaSource::Uri(s(path)?.into()),
            start_time: window.map(|w| w.0),
            end_time: window.map(|w| w.1),
            video_stream: Some(video),
            audio_streams: None,
            max_output_bytes: None,
        },
        None,
    )?;
    let stream = streams.pop().context("no video stream")?;
    let data = stream.data.context("no frames")?;
    Ok((data, stream.frame_pts))
}

fn is_gpu_unsupported(err: &anyhow::Error) -> bool {
    err.chain().any(|e| e.is::<GpuUnsupported>())
}

/// Decodes `name` on the GPU and the CPU, checks the frame times match, and
/// returns the PSNR of the GPU frames against the CPU's (`None` when the GPU
/// raised `GpuUnsupported` and `unsupported_ok`).
fn compare(
    name: &str,
    req: Req,
    window: Option<(f64, f64)>,
    unsupported_ok: bool,
) -> anyhow::Result<Option<f64>> {
    init_logger();
    load_torch_cuda()?;
    let path = fixture(name)?;
    let (gpu, gpu_pts) = match decode(&path, request(req, Some(0)), window) {
        Ok(out) => out,
        Err(e) if unsupported_ok && is_gpu_unsupported(&e) => {
            log::warn!("{name}: GPU unsupported here, skipped: {e:#}");
            return Ok(None);
        }
        Err(e) => return Err(e),
    };
    let (cpu, cpu_pts) = decode(&path, request(req, None), window)?;
    assert_eq!(gpu.device(), tch::Device::Cuda(0), "{name}");
    assert_eq!(gpu_pts.len(), cpu_pts.len(), "{name}: frame count");
    for (i, (g, c)) in gpu_pts.iter().zip(&cpu_pts).enumerate() {
        assert!((g - c).abs() < 1e-6, "{name}: frame {i} at {g}, CPU {c}");
    }
    assert_eq!(gpu.size(), cpu.size(), "{name}: shape");
    let diff = gpu
        .to_device(tch::Device::Cpu)
        .to_kind(tch::Kind::Float)
        .f_sub(&cpu.to_kind(tch::Kind::Float))?;
    let mse: f64 = diff.square().mean(tch::Kind::Double).try_into()?;
    let psnr = if mse == 0.0 {
        99.0
    } else {
        10.0 * (255.0f64.powi(2) / mse).log10()
    };
    log::info!(
        "{name} {req:?}: {} frames, PSNR {psnr:.1} dB",
        cpu_pts.len()
    );
    Ok(Some(psnr))
}

/// Same frames and times as the CPU, and a PSNR of at least `min_psnr`
/// against it. The floors are about 3 dB under what H100 measured. The
/// pattern's sharp coloured edges make chroma interpolation differ more
/// than on natural video (about 45 dB there). MPEG-4's IDCT is not
/// bit-exact, so its error also builds up across each GOP.
#[test_case("odd_vp9.webm", Req::Fps8, 30.0; "odd vp9 native")]
#[test_case("odd_vp9.webm", Req::Small, 27.0; "odd vp9 resized")]
#[test_case("odd_vp9.webm", Req::Plain, 30.0; "odd vp9 plain")]
#[test_case("odd_mpeg4.mp4", Req::Fps8, 25.0; "odd mpeg4 native")]
#[test_case("odd_mpeg4.mp4", Req::Small, 24.0; "odd mpeg4 resized")]
#[test_case("odd_mpeg4.mp4", Req::Plain, 22.0; "odd mpeg4 plain")]
#[test_case("vp9.webm", Req::Plain, 34.0; "vp9 plain")]
#[test_case("vp9.webm", Req::Fps8, 34.0; "vp9 fps8")]
#[test_case("altref2pass.webm", Req::Plain, 34.0; "vp9 alt-ref plain")]
#[test_case("altref2pass.webm", Req::Fps8, 34.0; "vp9 alt-ref fps8")]
#[test_case("cut.mp4", Req::Fps8, 34.0; "edit list cut fps8")]
#[test_case("cut.mp4", Req::Plain, 34.0; "edit list cut plain")]
#[test_case("p3pq.mp4", Req::Fps8, 30.0; "p3 pq tone map")]
#[test_case("pq_meta.mp4", Req::Fps8, 30.0; "bt2020 pq tone map")]
#[test_case("hlg.mp4", Req::Fps8, 30.0; "bt2020 hlg tone map")]
#[test_case("full709.mp4", Req::Fps8, 34.0; "full range 709")]
#[test_case("lim601.mp4", Req::Fps8, 34.0; "limited range 601")]
#[test_case("base.mp4", Req::NvdecScaler, 29.0; "nvdec scaler")]
#[test_case("base.mp4", Req::Fps24, 34.0; "h264 fps24 last frame")]
#[test_case("base.mp4", Req::NvdecScalerFps24, 29.0; "nvdec scaler fps24 last frame")]
#[ignore = "requires an NVIDIA GPU with NVDEC"]
fn gpu_parity(name: &str, req: Req, min_psnr: f64) -> anyhow::Result<()> {
    let psnr = compare(name, req, None, false)?.context("unsupported")?;
    assert!(psnr >= min_psnr, "{name}: PSNR {psnr:.1} < {min_psnr}");
    Ok(())
}

/// Reusing a compact NVDEC buffer must never overwrite the picture held
/// for resampling, including B-frames returned together at end of stream.
#[test_case("base.mp4"; "nv12")]
#[test_case("pq_meta.mp4"; "p016")]
#[ignore = "requires an NVIDIA GPU with NVDEC"]
fn gpu_parity_held_pictures(name: &str) -> anyhow::Result<()> {
    init_logger();
    load_torch_cuda()?;
    let path = fixture(name)?;
    let mut req = request(Req::Plain, Some(0));
    let (native, _) = decode(&path, req.clone(), None)?;
    req.frame_rate = Some(48.0);
    let (doubled, pts) = decode(&path, req, None)?;
    assert_eq!(native.size()[0], 96);
    assert_eq!(doubled.size()[0], 192);
    assert_eq!(pts.len(), 192);
    for (i, t) in pts.iter().enumerate() {
        assert!((t - i as f64 / 48.0).abs() < 1e-6);
        assert!(
            doubled.get(i as i64).equal(&native.get((i / 2) as i64)),
            "{name}: wrong picture for slot {i}"
        );
    }
    Ok(())
}

/// AV1 decodes directly on GPUs whose NVDEC has it (not H100).
#[test_case(Req::Plain; "plain")]
#[test_case(Req::Fps8; "fps8")]
#[ignore = "requires an NVIDIA GPU with NVDEC"]
fn gpu_parity_av1(req: Req) -> anyhow::Result<()> {
    if let Some(psnr) = compare("av1.mp4", req, None, true)? {
        assert!(psnr >= 34.0, "av1: PSNR {psnr:.1}");
    }
    Ok(())
}

/// Concealed damage: same frames and times as the CPU; the damaged GOP's
/// pixels differ, as the two decoders conceal differently.
#[test]
#[ignore = "requires an NVIDIA GPU with NVDEC"]
fn gpu_parity_damaged_vp9() -> anyhow::Result<()> {
    compare("corrupt_vp9.webm", Req::Plain, None, false)?;
    Ok(())
}

/// Windows whose output fills before the end of the stream: the direct
/// session still ends the stream and checks pictures against packets.
#[test_case("altref2pass.webm", Req::Plain, (1.0, 2.0), 34.0; "vp9 alt-ref window")]
#[test_case("altref2pass.webm", Req::Fps8, (0.5, 1.5), 34.0; "vp9 alt-ref window fps8")]
#[test_case("vp9.webm", Req::Plain, (0.0, 1.0), 34.0; "vp9 window from start")]
#[test_case("base.mp4", Req::Plain, (1.0, 2.0), 34.0; "h264 window")]
#[test_case("base.mp4", Req::NvdecScalerFps24, (1.0, 2.0), 29.0; "cuvid fps24 window")]
#[test_case("base.mp4", Req::NvdecScalerFps24, (3.0, 4.5), 29.0; "cuvid fps24 window past the end")]
#[test_case("base.mp4", Req::Plain, (0.03, 0.99), 34.0; "h264 off-grid window")]
#[test_case("base.mp4", Req::Fps8, (0.03, 0.99), 34.0; "h264 off-grid window fps8")]
#[test_case("base.mp4", Req::NvdecScalerFps24, (0.03, 0.99), 29.0; "cuvid fps24 off-grid window")]
#[ignore = "requires an NVIDIA GPU with NVDEC"]
fn gpu_parity_window(
    name: &str,
    req: Req,
    window: (f64, f64),
    min_psnr: f64,
) -> anyhow::Result<()> {
    let psnr = compare(name, req, Some(window), false)?.context("unsupported")?;
    assert!(psnr >= min_psnr, "{name}: PSNR {psnr:.1} < {min_psnr}");
    Ok(())
}

/// Streams the GPU path can't decode raise `GpuUnsupported`, not a plain
/// error, so callers can retry on the CPU.
#[test_case("yuv422.mp4"; "4:2:2 h264")]
#[test_case("ycgco.mp4"; "ycgco matrix")]
#[ignore = "requires an NVIDIA GPU with NVDEC"]
fn gpu_unsupported_streams(name: &str) -> anyhow::Result<()> {
    init_logger();
    load_torch_cuda()?;
    let path = fixture(name)?;
    let err = decode(&path, request(Req::Fps8, Some(0)), None)
        .err()
        .context("expected GpuUnsupported")?;
    assert!(is_gpu_unsupported(&err), "{name}: {err:#}");
    Ok(())
}

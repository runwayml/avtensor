use anyhow::Context;
use std::{path::Path, process::Command, time::Duration};
use tempfile::NamedTempFile;

pub struct TestVideoParameters {
    pub width: usize,
    pub height: usize,
    pub frame_rate: f64,
    pub duration: Duration,
    pub video_codec: String,
    pub audio_codec: String,
    pub sample_rate: usize,
    pub channel_layout: ChannelLayout,
    /// Output pixel format (e.g. "yuv420p"). None keeps the encoder default,
    /// which for testsrc input is 4:4:4 — note that hardware decoders
    /// typically only support 4:2:0.
    pub pixel_format: Option<String>,
    /// FFmpeg colorspace tag (e.g. "bt2020nc", "bt709").
    pub colorspace: Option<String>,
    /// FFmpeg color primaries tag (e.g. "bt2020", "bt709").
    pub color_primaries: Option<String>,
    /// FFmpeg color transfer tag (e.g. "arib-std-b67", "smpte2084", "bt709").
    pub color_trc: Option<String>,
    /// FFmpeg color range tag (e.g. "tv", "pc").
    pub color_range: Option<String>,
    /// Number of consecutive B-frames between reference frames. None keeps the
    /// encoder default; set it when a test depends on B-frames being present.
    pub b_frames: Option<u32>,
}

impl Default for TestVideoParameters {
    fn default() -> Self {
        Self {
            width: 640,
            height: 480,
            frame_rate: 30.0,
            duration: Duration::from_secs(5),
            video_codec: "libx264".to_string(),
            audio_codec: "aac".to_string(),
            sample_rate: 44100,
            channel_layout: ChannelLayout::Mono,
            pixel_format: None,
            colorspace: None,
            color_primaries: None,
            color_trc: None,
            color_range: None,
            b_frames: None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum ChannelLayout {
    Mono,
    Stereo,
    Surround5_1,
}

#[cfg(test)]
impl ChannelLayout {
    pub fn num_channels(&self) -> usize {
        match self {
            ChannelLayout::Mono => 1,
            ChannelLayout::Stereo => 2,
            ChannelLayout::Surround5_1 => 6,
        }
    }

    fn ffmpeg_pan_filter(&self) -> String {
        match self {
            ChannelLayout::Mono => "pan=mono|c0=c0".to_string(),
            ChannelLayout::Stereo => "pan=stereo|c0=1.0*c0|c1=1.0*c0".to_string(), // Duplicate c0
            ChannelLayout::Surround5_1 => {
                "pan=5.1|c0=1.0*c0|c1=1.0*c0|c2=1.0*c0|c3=1.0*c0|c4=1.0*c0|c5=1.0*c0".to_string()
            } // Duplicate c0 to all channels.
        }
    }
}

/// Utility function to generate a test video.
pub fn generate_test_video(
    parameters: &TestVideoParameters,
    output_file: impl AsRef<Path>,
) -> Result<(), anyhow::Error> {
    let mut cmd = Command::new(get_ffmpeg_binary());
    cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        &format!(
            "testsrc=duration={}:size={}x{}:rate={}",
            parameters.duration.as_secs(),
            parameters.width,
            parameters.height,
            parameters.frame_rate
        ),
        "-f",
        "lavfi",
        "-i",
        &format!(
            "sine=frequency=1000:duration=0.1:sample_rate={},apad=pad_dur=0.9",
            parameters.sample_rate
        ),
        "-af",
        &format!(
            "aloop=loop=-1:size=48000,{}",
            parameters.channel_layout.ffmpeg_pan_filter()
        ),
        "-c:v",
        &parameters.video_codec,
        "-c:a",
        &parameters.audio_codec,
    ]);

    if let Some(ref pix_fmt) = parameters.pixel_format {
        cmd.args(["-pix_fmt", pix_fmt]);
    }

    // Pass color metadata flags to FFmpeg when specified.
    if let Some(ref cs) = parameters.colorspace {
        cmd.args(["-colorspace", cs]);
    }
    if let Some(ref cp) = parameters.color_primaries {
        cmd.args(["-color_primaries", cp]);
    }
    if let Some(ref ct) = parameters.color_trc {
        cmd.args(["-color_trc", ct]);
    }
    if let Some(ref cr) = parameters.color_range {
        cmd.args(["-color_range", cr]);
    }
    if let Some(b_frames) = parameters.b_frames {
        cmd.args(["-bf", &b_frames.to_string()]);
    }

    // libx264 does not propagate ffmpeg's -color_primaries/-color_trc flags
    // into the bitstream VUI (decoders would see them as "unknown"), so write
    // them through the encoder's own parameters as well.
    if parameters.video_codec == "libx264" {
        let mut x264_params: Vec<String> = Vec::new();
        if let Some(ref cs) = parameters.colorspace {
            x264_params.push(format!("colormatrix={cs}"));
        }
        if let Some(ref cp) = parameters.color_primaries {
            x264_params.push(format!("colorprim={cp}"));
        }
        if let Some(ref ct) = parameters.color_trc {
            x264_params.push(format!("transfer={ct}"));
        }
        // -bf only caps the B-frame run; with adaptive placement libx264 can
        // still choose fewer (or none) per GOP. Pin the pattern.
        if parameters.b_frames.is_some() {
            x264_params.push("b-adapt=0".to_string());
        }
        if !x264_params.is_empty() {
            cmd.args(["-x264-params", &x264_params.join(":")]);
        }
    }

    cmd.args([
        "-t",
        &format!("{}", parameters.duration.as_secs()),
        output_file
            .as_ref()
            .to_str()
            .context("Could not convert output file path to string")?,
    ]);

    let status = cmd.status().context("running ffmpeg")?;
    anyhow::ensure!(status.success(), "ffmpeg exited with {status}");
    Ok(())
}

pub fn generate_test_video_file(
    params: &TestVideoParameters,
) -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(".mp4")?;
    generate_test_video(params, file.path())?;
    Ok(file)
}

/// Generates a VP9 + Opus WebM file.
pub fn generate_test_webm_file(duration: Duration) -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(".webm")?;
    let params = TestVideoParameters {
        width: 320,
        height: 240,
        duration,
        video_codec: "libvpx-vp9".to_string(),
        audio_codec: "libopus".to_string(),
        sample_rate: 48000,
        channel_layout: ChannelLayout::Stereo,
        ..Default::default()
    };
    generate_test_video(&params, file.path())?;
    Ok(file)
}

/// Copies an H.264 `video` with its VUI matrix coefficients rewritten to
/// `matrix_coefficients` (ITU-T H.273 code point). Covers matrices ffmpeg's
/// own `-colorspace` cannot encode (its scale filter rejects e.g. `bt2020c`).
pub fn retag_matrix_coefficients(
    video: &Path,
    matrix_coefficients: u8,
) -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(".mp4")?;
    run_ffmpeg(&[
        "-i",
        video.to_str().context("non-UTF-8 path")?,
        "-c",
        "copy",
        "-bsf:v",
        &format!("h264_metadata=matrix_coefficients={matrix_coefficients}"),
        file.path().to_str().context("non-UTF-8 path")?,
    ])?;
    Ok(file)
}

/// Generates a 1 s, 64x48 rawvideo clip in `xyz12le`, the pixel format of
/// DCP JPEG2000 (NUT, since MP4 cannot carry raw video).
pub fn generate_xyz12_video_file() -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(".nut")?;
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=1:size=64x48:rate=30",
        "-c:v",
        "rawvideo",
        "-pix_fmt",
        "xyz12le",
        file.path().to_str().context("non-UTF-8 path")?,
    ])?;
    Ok(file)
}

/// Runs an ffmpeg command, failing loudly on a non-zero exit.
pub fn run_ffmpeg(args: &[&str]) -> Result<(), anyhow::Error> {
    let status = Command::new(get_ffmpeg_binary())
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(args)
        .status()
        .context("running ffmpeg")?;
    anyhow::ensure!(status.success(), "ffmpeg exited with {status}");
    Ok(())
}

/// Runs ffmpeg with `args` (inputs and filters) and returns its rgb24
/// output frames, as `ffmpeg ... -pix_fmt rgb24 -f rawvideo -` emits them.
pub fn ffmpeg_rgb24_frames(
    args: &[&str],
    width: usize,
    height: usize,
) -> Result<Vec<Vec<u8>>, anyhow::Error> {
    let output = Command::new(get_ffmpeg_binary())
        .args(["-hide_banner", "-loglevel", "error"])
        .args(args)
        .args(["-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
        .output()
        .context("running ffmpeg")?;
    anyhow::ensure!(
        output.status.success(),
        "ffmpeg exited with {}",
        output.status
    );
    let frame = width * height * 3;
    anyhow::ensure!(
        output.stdout.len() % frame == 0,
        "partial frame in ffmpeg output"
    );
    Ok(output.stdout.chunks(frame).map(<[u8]>::to_vec).collect())
}

/// Runs ffmpeg with `args` (inputs and filters) and returns its interleaved
/// float32 audio samples, as `ffmpeg ... -f f32le -` emits them.
pub fn ffmpeg_f32le_samples(args: &[&str]) -> Result<Vec<f32>, anyhow::Error> {
    let output = Command::new(get_ffmpeg_binary())
        .args(["-hide_banner", "-loglevel", "error"])
        .args(args)
        .args(["-f", "f32le", "-"])
        .output()
        .context("running ffmpeg")?;
    anyhow::ensure!(
        output.status.success(),
        "ffmpeg exited with {}",
        output.status
    );
    let (samples, rest) = output.stdout.as_chunks::<4>();
    anyhow::ensure!(rest.is_empty(), "partial sample in ffmpeg output");
    Ok(samples.iter().map(|&b| f32::from_le_bytes(b)).collect())
}

/// The default timestamp expression of [`generate_vfr_video_file`]: jitter
/// plus two gaps, in frames (`N` is the frame index).
pub const JITTER_AND_GAPS: &str = "N+0.45*sin(N*1.3)+2*gt(N,30)+3*gt(N,60)";

/// Encodes a `width`x`height` H.264 clip (3 s of 30 fps frames) whose frame
/// timestamps follow `setpts` (in frames; `N` is the frame index), so the
/// ffmpeg CLI's constant-frame-rate output drops and duplicates frames.
/// `input` precedes the video input (e.g. `-itsoffset`); `extra` follows it
/// (e.g. `-bf 2`, or an audio input).
pub fn generate_vfr_video_file(
    suffix: &str,
    width: usize,
    height: usize,
    setpts: &str,
    input: &[&str],
    extra: &[&str],
) -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(suffix)?;
    let size = format!("testsrc2=size={width}x{height}:rate=30");
    let filter = format!("setpts='({setpts})/(30*TB)'");
    let mut args = input.to_vec();
    args.extend_from_slice(&["-f", "lavfi", "-t", "3", "-i", size.as_str()]);
    args.extend_from_slice(extra);
    args.extend_from_slice(&[
        "-vf",
        filter.as_str(),
        "-fps_mode",
        "passthrough",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        file.path().to_str().context("temp path")?,
    ]);
    run_ffmpeg(&args)?;
    Ok(file)
}

/// [`generate_vfr_video_file`] as Matroska written to a pipe, as a stream
/// is: the file stores no duration. Encoding it directly keeps timestamps
/// the ffmpeg CLI would fix on input (a remux would apply its fixes).
pub fn generate_streamed_vfr_mkv(
    width: usize,
    height: usize,
    setpts: &str,
) -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(".mkv")?;
    let size = format!("testsrc2=size={width}x{height}:rate=30");
    let filter = format!("setpts='({setpts})/(30*TB)'");
    let output = Command::new(get_ffmpeg_binary())
        .args(["-hide_banner", "-loglevel", "error"])
        .args([
            "-f",
            "lavfi",
            "-t",
            "3",
            "-i",
            size.as_str(),
            "-vf",
            filter.as_str(),
        ])
        .args([
            "-fps_mode",
            "passthrough",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
        ])
        .args(["-pix_fmt", "yuv420p", "-bf", "0", "-map_metadata", "-1"])
        .args(["-f", "matroska", "-"])
        .output()
        .context("running ffmpeg")?;
    anyhow::ensure!(
        output.status.success(),
        "ffmpeg exited with {}",
        output.status
    );
    std::fs::write(file.path(), output.stdout)?;
    Ok(file)
}

/// Remuxes `video` into a `suffix` file whose video track starts `offset`
/// seconds late, optionally beside an AAC audio track that starts at 0.
pub fn make_late_video(
    video: &Path,
    suffix: &str,
    offset: &str,
    with_audio: bool,
) -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(suffix)?;
    let video = video.to_str().context("input path")?;
    let out = file.path().to_str().context("temp path")?;
    if with_audio {
        run_ffmpeg(&[
            "-itsoffset",
            offset,
            "-i",
            video,
            "-f",
            "lavfi",
            "-i",
            "sine=sample_rate=48000",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            out,
        ])?;
    } else {
        run_ffmpeg(&["-itsoffset", offset, "-i", video, "-c", "copy", out])?;
    }
    Ok(file)
}

/// Encodes 2 s of a 30 fps `width`x`height` test pattern into an MPEG-TS
/// (`suffix` ".ts") or MPEG-PS (".mpg") segment whose timestamps start
/// `offset` seconds in. `extra` adds inputs/options (e.g. an audio track).
pub fn generate_segment(
    suffix: &str,
    width: usize,
    height: usize,
    offset: &str,
    extra: &[&str],
) -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(suffix)?;
    let size = format!("testsrc2=size={width}x{height}:rate=30");
    let codec: &[&str] = if suffix == ".mpg" {
        &["-c:v", "mpeg2video", "-bf", "2"]
    } else {
        &["-c:v", "libx264", "-preset", "ultrafast", "-bf", "0"]
    };
    let mut args = vec!["-f", "lavfi", "-t", "2", "-i", size.as_str()];
    args.extend_from_slice(extra);
    args.extend_from_slice(codec);
    args.extend_from_slice(&[
        "-pix_fmt",
        "yuv420p",
        "-t",
        "2",
        "-output_ts_offset",
        offset,
    ]);
    args.push(file.path().to_str().context("temp path")?);
    run_ffmpeg(&args)?;
    Ok(file)
}

/// Concatenates `parts` byte for byte (as `cat` does), e.g. MPEG-TS
/// segments into a stream with a timestamp discontinuity.
pub fn concat_files(suffix: &str, parts: &[&Path]) -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(suffix)?;
    let mut bytes = Vec::new();
    for part in parts {
        bytes.extend(std::fs::read(part)?);
    }
    std::fs::write(file.path(), bytes)?;
    Ok(file)
}

/// Generates an audio-only FLAC file containing a sine tone.
pub fn generate_test_flac_file(
    sample_rate: usize,
    duration: Duration,
) -> Result<NamedTempFile, anyhow::Error> {
    generate_test_audio_file(sample_rate, duration, "flac", ".flac")
}

/// Generates an audio-only file containing a sine tone, encoded with
/// `audio_codec`. The container is inferred from `suffix` (e.g. ".opus" for
/// Ogg, ".webm" for Matroska/WebM).
pub fn generate_test_audio_file(
    sample_rate: usize,
    duration: Duration,
    audio_codec: &str,
    suffix: &str,
) -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(suffix)?;
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        &format!(
            "sine=frequency=440:duration={}:sample_rate={}",
            duration.as_secs(),
            sample_rate
        ),
        "-c:a",
        audio_codec,
        file.path().to_str().context("temp path")?,
    ])?;
    Ok(file)
}

/// Generates a lossless (FFV1) BT.709 limited-range gray ramp: 220 columns
/// whose luma steps through every legal code value (16..=235 at 8 bits, or
/// 64..=940 in steps of 4 at 10 bits) with neutral chroma, so the exact RGB
/// value of column `x` is `x / 219`.
pub fn generate_limited_range_luma_ramp(ten_bit: bool) -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(".mkv")?;
    let (pix_fmt, lum, chroma) = if ten_bit {
        ("yuv444p10le", "64+4*X", "512")
    } else {
        ("yuv444p", "16+X", "128")
    };
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        &format!("nullsrc=s=224x16:r=24:d=0.25,format={pix_fmt},geq=lum='min({lum},{max})':cb={chroma}:cr={chroma}",
            max = if ten_bit { 940 } else { 235 }),
        "-c:v",
        "ffv1",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        "tv",
        file.path().to_str().context("temp path")?,
    ])?;
    Ok(file)
}

/// Generates a short lossless (FFV1) BT.709 limited-range video at any size
/// and pixel format, including sizes that are not divisible by the chroma
/// subsampling factor (e.g. 4:2:0 at 321x241).
pub fn generate_bt709_ffv1_video(
    width: usize,
    height: usize,
    pixel_format: &str,
) -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(".mkv")?;
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        &format!("testsrc=s={width}x{height}:r=24:d=0.25"),
        "-pix_fmt",
        pixel_format,
        "-c:v",
        "ffv1",
        "-colorspace",
        "bt709",
        "-color_range",
        "tv",
        file.path().to_str().context("temp path")?,
    ])?;
    Ok(file)
}

/// Generates a 1 s lossless (FFV1) `testsrc` video at any size (odd sizes
/// included) and frame rate, optionally tagged with a YUV matrix.
pub fn generate_ffv1_video(
    width: usize,
    height: usize,
    frame_rate: u32,
    pixel_format: &str,
    colorspace: Option<&str>,
) -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(".mkv")?;
    let source = format!("testsrc=s={width}x{height}:r={frame_rate}:d=1");
    let mut args = vec![
        "-f",
        "lavfi",
        "-i",
        &source,
        "-pix_fmt",
        pixel_format,
        "-c:v",
        "ffv1",
    ];
    if let Some(colorspace) = colorspace {
        args.extend(["-colorspace", colorspace]);
    }
    let path = file.path().to_str().context("temp path")?.to_string();
    args.push(&path);
    run_ffmpeg(&args)?;
    Ok(file)
}

/// Generates a short lossless (FFV1) 10-bit 4:2:0 PQ video at any size
/// (odd sizes included). The transfer is always tagged PQ; the matrix and
/// primaries are tagged BT.2020 only when requested, to exercise untagged
/// HDR. The tags are set on the frames with `setparams`, because Matroska
/// does not keep FFmpeg's `-color_*` output options for FFV1.
pub fn generate_pq_ffv1_video(
    width: usize,
    height: usize,
    tag_matrix: bool,
    tag_primaries: bool,
) -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(".mkv")?;
    // `testsrc` (unlike `testsrc2`) keeps odd sizes through the 4:2:0
    // conversion.
    let source = format!("testsrc=s={width}x{height}:r=24:d=0.25");
    let mut params = vec!["color_trc=smpte2084", "range=tv"];
    if tag_matrix {
        params.push("colorspace=bt2020nc");
    }
    if tag_primaries {
        params.push("color_primaries=bt2020");
    }
    let filter = format!("format=yuv420p10le,setparams={}", params.join(":"));
    let path = file.path().to_str().context("temp path")?.to_string();
    run_ffmpeg(&[
        "-f", "lavfi", "-i", &source, "-vf", &filter, "-c:v", "ffv1", &path,
    ])?;
    Ok(file)
}

/// Generates a 1 s lossless (FFV1) 10-bit 4:2:0 luma ramp at 50 fps: each
/// row runs through all 877 limited-range codes (64..=940) across its 1024
/// columns, and the ramp shifts 3 columns per frame, so frames differ and a
/// cross-fade of two of them still spans every code. Chroma is neutral.
/// `pq` tags the frames PQ / BT.2020 (with `setparams`, as in
/// [`generate_pq_ffv1_video`]); otherwise they are BT.709.
pub fn generate_10bit_ramp_video(pq: bool) -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(".mkv")?;
    let tags = if pq {
        "color_trc=smpte2084:colorspace=bt2020nc:color_primaries=bt2020:range=tv"
    } else {
        "color_trc=bt709:colorspace=bt709:color_primaries=bt709:range=tv"
    };
    let filter = format!(
        "color=c=black:s=1024x64:r=50:d=1,format=yuv420p10le,\
         geq=lum='64+mod(X+3*N\\,1024)*876/1023':cb=512:cr=512,setparams={tags}"
    );
    let path = file.path().to_str().context("temp path")?.to_string();
    run_ffmpeg(&["-f", "lavfi", "-i", &filter, "-c:v", "ffv1", &path])?;
    Ok(file)
}

/// Generates a 1 s lossless (FFV1) 10-bit 4:2:0 PQ / BT.2020 video at 50 fps
/// with `testsrc2`'s texture and motion, tagged with `setparams` (as in
/// [`generate_pq_ffv1_video`]). Unlike a smooth ramp, its edges and fine
/// detail resample differently in swscale and zscale.
pub fn generate_textured_pq_video() -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(".mkv")?;
    let filter = "testsrc2=s=320x180:r=50:d=1,format=yuv420p10le,\
                  setparams=color_trc=smpte2084:colorspace=bt2020nc:color_primaries=bt2020:range=tv";
    let path = file.path().to_str().context("temp path")?.to_string();
    run_ffmpeg(&["-f", "lavfi", "-i", filter, "-c:v", "ffv1", &path])?;
    Ok(file)
}

/// Generates a uniform 8-bit gray PNG (FFmpeg tags it `gbr`).
pub fn generate_gray_png(level: u8) -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(".png")?;
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        &format!("color=c=0x{level:02x}{level:02x}{level:02x}:s=64x64"),
        "-frames:v",
        "1",
        "-pix_fmt",
        "gray",
        file.path().to_str().context("temp path")?,
    ])?;
    Ok(file)
}

/// Generates a video with exactly `num_frames` frames at 24000/1001
/// (23.976...) fps. `duration * frame_rate` for such streams lands just above
/// the integer frame count, which historically produced a phantom trailing
/// frame.
pub fn generate_fractional_fps_video(num_frames: usize) -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(".mp4")?;
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=320x240:rate=24000/1001",
        "-frames:v",
        &num_frames.to_string(),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        file.path().to_str().context("temp path")?,
    ])?;
    Ok(file)
}

/// Generates a 320x240 video of a 16 px wide white bar on black, moving
/// right at `speed` px/s, at `frame_rate` fps for `duration`. Encoded near
/// losslessly so the bar's position can be measured from decoded frames.
pub fn generate_moving_bar_video(
    frame_rate: u32,
    speed: u32,
    duration: Duration,
) -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(".mp4")?;
    let secs = duration.as_secs();
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        &format!(
            "color=black:s=320x240:r={frame_rate}:d={secs}[bg];\
             color=white:s=16x240:r={frame_rate}:d={secs}[bar];\
             [bg][bar]overlay=x='8+t*{speed}':y=0:eval=frame"
        ),
        "-c:v",
        "libx264",
        "-crf",
        "10",
        "-pix_fmt",
        "yuv420p",
        file.path().to_str().context("temp path")?,
    ])?;
    Ok(file)
}

/// A 2 s, 50 fps, 320x240 clip with a hard cut after frame 22 (t = 0.46 s):
/// a moving `testsrc2` pattern, then a moving Mandelbrot zoom. At 24 fps,
/// output frame 11 (source time 22.92 frames) falls between the two shots.
pub fn generate_hard_cut_video() -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(".mp4")?;
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=320x240:r=50:d=0.46[a];\
         mandelbrot=s=320x240:r=50,trim=duration=1.54,setpts=PTS-STARTPTS[b];\
         [a][b]concat=n=2:v=1:a=0",
        "-c:v",
        "libx264",
        "-crf",
        "10",
        "-pix_fmt",
        "yuv420p",
        file.path().to_str().context("temp path")?,
    ])?;
    Ok(file)
}

/// Re-encodes `input` as a variable-frame-rate video: the first 75 frames
/// keep 30 fps timing, the rest switch to 15 fps timing, producing
/// non-uniform PTS gaps.
pub fn make_vfr_video(input: &Path) -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(".mp4")?;
    run_ffmpeg(&[
        "-i",
        input.to_str().context("input path")?,
        "-vf",
        "setpts=if(lt(N\\,75)\\,N/30/TB\\,(2.5+(N-75)/15)/TB)",
        "-fps_mode",
        "vfr",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        file.path().to_str().context("temp path")?,
    ])?;
    Ok(file)
}

/// Remuxes `input` with the audio stream's timestamps shifted forward by
/// `offset_seconds`, so audio starts later than video.
pub fn make_av_offset_video(
    input: &Path,
    offset_seconds: f64,
) -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(".mp4")?;
    let input = input.to_str().context("input path")?;
    run_ffmpeg(&[
        "-i",
        input,
        "-itsoffset",
        &offset_seconds.to_string(),
        "-i",
        input,
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c",
        "copy",
        file.path().to_str().context("temp path")?,
    ])?;
    Ok(file)
}

/// Encodes `seconds` of 320x240 video at 24000/1001 fps beside mono 48 kHz
/// audio that is silent except for a 0.8 click (2 ms) at the start of every
/// second, so sample positions can be measured exactly. Both are lossless
/// (H.264 `-qp 0`, FLAC). The audio track, which is one second shorter than
/// the video, starts `audio_offset` seconds after the video when positive,
/// or the video starts `-audio_offset` seconds after the audio when
/// negative. `suffix` picks the container: ".mp4" stores the offset as an
/// edit list, and its 24000 Hz movie timescale keeps the offset exact;
/// ".mkv" rounds it to Matroska's 1 ms timestamps.
pub fn generate_av_click_video(
    suffix: &str,
    seconds: u32,
    audio_offset: f64,
) -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(suffix)?;
    let video = format!("testsrc=s=320x240:r=24000/1001:d={seconds}");
    let audio = format!(
        "aevalsrc='if(lt(mod(t\\,1)\\,0.002)\\,0.8\\,0)':s=48000:d={}",
        seconds - 1
    );
    let (video_offset, audio_offset) = if audio_offset >= 0.0 {
        (0.0, audio_offset)
    } else {
        (-audio_offset, 0.0)
    };
    let (video_offset, audio_offset) = (video_offset.to_string(), audio_offset.to_string());
    let mut args = vec![
        "-itsoffset",
        &video_offset,
        "-f",
        "lavfi",
        "-i",
        &video,
        "-itsoffset",
        &audio_offset,
        "-f",
        "lavfi",
        "-i",
        &audio,
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:v",
        "libx264",
        "-qp",
        "0",
        "-preset",
        "ultrafast",
        "-c:a",
        "flac",
    ];
    if suffix == ".mp4" {
        args.extend(["-movflags", "+faststart", "-movie_timescale", "24000"]);
    }
    let path = file.path().to_str().context("temp path")?.to_string();
    args.push(&path);
    run_ffmpeg(&args)?;
    Ok(file)
}

/// Encodes 4 s of mono 48 kHz `codec` audio into a `suffix` file, silent
/// except for a 0.8 click (2 ms) at the start of every second of audio,
/// with the timestamps rewritten by the `asetpts` expression `pts` (in the
/// filter's terms: `PTS`, `T`, `TB`), e.g. `PTS+if(gte(T,1.5),0.5/TB,0)`
/// for a 0.5 s jump after 1.5 s of audio. MPEG-TS files start at 1.4 s.
pub fn generate_retimed_click_audio(
    codec: &str,
    suffix: &str,
    pts: &str,
) -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(suffix)?;
    let filter = format!("asetpts='{pts}'");
    let path = file.path().to_str().context("temp path")?.to_string();
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "aevalsrc='if(lt(mod(t\\,1)\\,0.002)\\,0.8\\,0)':s=48000:d=4",
        "-af",
        &filter,
        "-c:a",
        codec,
        &path,
    ])?;
    Ok(file)
}

/// Remuxes `input` with a display-matrix rotation of `degrees`
/// (counterclockwise, ffprobe's `rotation`).
pub fn make_rotated_video(input: &Path, degrees: i32) -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(".mp4")?;
    run_ffmpeg(&[
        "-display_rotation",
        &degrees.to_string(),
        "-i",
        input.to_str().context("input path")?,
        "-c",
        "copy",
        file.path().to_str().context("temp path")?,
    ])?;
    Ok(file)
}

/// Remuxes an H.264 `input` with a 4:3 sample aspect ratio.
pub fn make_anamorphic_video(input: &Path) -> Result<NamedTempFile, anyhow::Error> {
    let file = NamedTempFile::with_suffix(".mp4")?;
    run_ffmpeg(&[
        "-i",
        input.to_str().context("input path")?,
        "-c",
        "copy",
        "-bsf:v",
        "h264_metadata=sample_aspect_ratio=4/3",
        file.path().to_str().context("temp path")?,
    ])?;
    Ok(file)
}

/// Serves `path` over HTTP on an ephemeral localhost port, returning the URL.
///
/// Minimal single-file server for exercising FFmpeg's http protocol in
/// tests: each GET receives the full file (no Range support, mirroring the
/// simplest possible origin). The serving thread is detached and exits with
/// the test process.
#[cfg(test)]
pub(crate) fn serve_file_over_http(path: &Path) -> Result<String, anyhow::Error> {
    use std::io::{Read as _, Write as _};
    use std::net::TcpListener;

    let data = std::fs::read(path).context("reading file to serve")?;
    let listener = TcpListener::bind("127.0.0.1:0").context("binding test HTTP server")?;
    let addr = listener.local_addr()?;
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let mut stream = stream;
            let mut buf = [0u8; 8192];
            let _ = stream.read(&mut buf); // consume the request
            let header = format!(
                "HTTP/1.0 200 OK\r\nContent-Type: video/mp4\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                data.len()
            );
            let _ = stream.write_all(header.as_bytes());
            let _ = stream.write_all(&data);
        }
    });
    Ok(format!("http://{addr}/test.mp4"))
}

/// Path to the `ffmpeg` binary used to generate test media. Set
/// `AVTENSOR_FFMPEG` to point at a specific build; otherwise `ffmpeg` is
/// resolved from `PATH`.
fn get_ffmpeg_binary() -> String {
    std::env::var("AVTENSOR_FFMPEG").unwrap_or_else(|_| "ffmpeg".to_string())
}

pub fn init_logger() {
    let _ = env_logger::builder().is_test(true).try_init();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generate_test_video_reports_ffmpeg_failure() {
        let output = NamedTempFile::with_suffix(".mp4").unwrap();
        let result = generate_test_video(
            &TestVideoParameters {
                video_codec: "not-a-real-video-codec".to_string(),
                ..Default::default()
            },
            output.path(),
        );

        let error = result.expect_err("an unavailable encoder must fail generation");
        assert!(error.to_string().contains("ffmpeg exited with"));
    }

    #[test]
    fn test_generating_multi_channel_test_video() {
        generate_test_video_file(&TestVideoParameters {
            channel_layout: ChannelLayout::Stereo,
            ..Default::default()
        })
        .unwrap();

        generate_test_video_file(&TestVideoParameters {
            channel_layout: ChannelLayout::Surround5_1,
            ..Default::default()
        })
        .unwrap();
    }
}

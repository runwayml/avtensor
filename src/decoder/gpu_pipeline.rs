//! GPU pipeline for every `device="cuda"` decode.
//!
//! NVDEC decodes at the stream's own size (its scaler blurs), except when
//! `width`/`height` are set without `resize_filter`, where FFmpeg's
//! `*_cuvid` decoder scales. Frames are picked for the output exactly as
//! FFmpeg's `fps` filter picks them on the CPU path, from timestamps alone
//! ([`FpsSelect`]), so dropped frames are never converted. (The direct NVDEC
//! session still copies each displayed picture out of its surface before the
//! pick, see `nvdec::Session::map_displayed`.) Picked frames are staged as NV12 on the GPU, a chunk at a
//! time (sized from a memory budget, see [`batch_sizes`]); each chunk is resized (antialiased bilinear, on the Y plane and on
//! the half-size interleaved UV plane), converted to RGB with the stream's own
//! matrix and range, rounded to uint8 and written to the output rows, which
//! may be pinned host memory. GPU memory per decode follows the chunk, not the
//! clip length.
//!
//! The conversion skips same-size resizes and otherwise follows
//! the Python reference it replaces (`F.interpolate(..., mode="bilinear",
//! antialias=True)` and elementwise float32 math), so its output is
//! bit-identical to that reference on the same NV12 input.
//!
//! Streams: NVDEC's frame copies and the torch operators both run on the
//! decoding thread's side stream ([`crate::alloc::side_stream`], also set as
//! FFmpeg's device stream), so they are ordered without synchronisation and
//! concurrent decodes on other threads do not serialise on the legacy default
//! stream. The side stream is torch's current stream only inside the
//! pipeline's calls. A GPU output is allocated on the caller's stream, so the
//! side stream waits for that stream before writing it. Host copies are
//! asynchronous except the last one, which waits for the whole decode; device
//! output is synchronised before it is returned, and dropping the pipeline
//! (also on errors) waits for its queued work.

use std::collections::BTreeMap;
use std::ops::Range;

use anyhow::{bail, Context};
use rsmpeg::avcodec::{AVCodecParameters, AVPacket};
use rsmpeg::avutil::AVFrame;
use rsmpeg::ffi;
use tch::{Device, Kind, Tensor};

use super::{nvdec, Frame};

/// Most NV12 frames staged on the GPU before a conversion.
const MAX_CHUNK: i64 = 32;
/// Most frames per float resize + colour step.
const MAX_FRAMES_PER_CONVERT: i64 = 8;
/// GPU memory for the staged frames and their converted uint8 RGB.
const STAGING_BUDGET: i64 = 512 << 20;
/// GPU memory for one conversion step's float32 temporaries.
const CONVERT_BUDGET: i64 = 1 << 30;

/// Frames per chunk and per conversion step: as many as fit the budgets (at
/// least one, at most [`MAX_CHUNK`] and [`MAX_FRAMES_PER_CONVERT`]), so GPU
/// memory per decode stays near `STAGING_BUDGET + CONVERT_BUDGET` up to 4K;
/// larger frames go one at a time and can exceed it. `staged` is the even (height, width) staged at `bytes` per
/// sample, `odd` whether the frame within it is smaller, `out` the output
/// (height, width).
fn batch_sizes(
    staged: (i64, i64),
    bytes: i64,
    odd: bool,
    out: (i64, i64),
    tonemap: bool,
    host_output: bool,
) -> (i64, i64) {
    let in_px = staged.0 * staged.1;
    let out_px = out.0 * out.1;
    // Budget for NV12, the packed output rows and any host transfer buffer.
    // Counting the final rows here keeps the existing chunk boundaries.
    let staging = in_px * 3 / 2 * bytes + 3 * out_px * if host_output { 2 } else { 1 };
    // float32 luma and half-size chroma (twice that while 16-bit samples are
    // widened; full-size chroma for odd sizes), then about a dozen
    // output-size planes (two dozen with tone mapping).
    let input = in_px * (if bytes > 1 { 12 } else { 6 } + if odd { 8 } else { 0 });
    let output = out_px * 4 * if tonemap { 24 } else { 12 };
    let fit = |budget: i64, per_frame: i64, max: i64| (budget / per_frame.max(1)).clamp(1, max);
    (
        fit(STAGING_BUDGET, staging, MAX_CHUNK),
        fit(CONVERT_BUDGET, input + output, MAX_FRAMES_PER_CONVERT),
    )
}

/// YUV -> RGB parameters of the stream: Kr, Kb, range and, for HDR or
/// wide-gamut sources decoded with `hdr_mode="tonemap"`, the tone mapping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StreamColor {
    kr: f64,
    kb: f64,
    full_range: bool,
    tonemap: Option<Tonemap>,
}

/// Transfer function of a tone-mapped source.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Transfer {
    /// SMPTE ST 2084.
    Pq,
    /// ARIB STD-B67.
    Hlg,
    /// A gamma (BT.709/BT.2020/BT.601) transfer on wide-gamut primaries.
    Gamma,
}

/// The CPU path's HDR chain, `zscale=t=linear:npl=100, tonemap=hable:desat=0,
/// zscale=p=bt709:t=bt709`: linear light (1.0 = 100 nits, zimg's
/// display-referred EOTFs), Hable on the brightest component, BT.2020 ->
/// BT.709 primaries, BT.1886 inverse EOTF.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Tonemap {
    pub(crate) transfer: Transfer,
    /// Linear RGB -> BT.709 RGB for wide-gamut primaries; `None` for BT.709.
    pub(crate) to_bt709: Option<[[f64; 3]; 3]>,
}

impl Transfer {
    /// The tone mapping's transfer for an HDR stream's `color_trc`. Gamma
    /// covers the SDR transfers of wide-gamut streams (and untagged, as
    /// zimg's display-referred BT.709); others are not converted on the GPU.
    pub(crate) fn new(trc: ffi::AVColorTransferCharacteristic) -> Result<Self, anyhow::Error> {
        Ok(match trc {
            ffi::AVCOL_TRC_SMPTE2084 => Transfer::Pq,
            ffi::AVCOL_TRC_ARIB_STD_B67 => Transfer::Hlg,
            ffi::AVCOL_TRC_BT709
            | ffi::AVCOL_TRC_SMPTE170M
            | ffi::AVCOL_TRC_BT2020_10
            | ffi::AVCOL_TRC_BT2020_12
            | ffi::AVCOL_TRC_UNSPECIFIED => Transfer::Gamma,
            other => super::gpu_unsupported!(
                "tone mapping transfer characteristic {other} (only PQ, HLG and \
                 BT.709-family gammas)"
            ),
        })
    }
}

/// CIE xy chromaticities of R, G, B and the white point.
type Chromaticities = [[f64; 2]; 4];

const D65: [f64; 2] = [0.3127, 0.3290];
const BT709: Chromaticities = [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06], D65];

/// Linear RGB -> BT.709 RGB for a stream's primaries (as `zscale=p=bt709`;
/// `None` for BT.709). HDR streams without a primaries tag are BT.2020, as
/// the CPU path's `setparams` makes them. Primaries with a white point other
/// than D65 would need chromatic adaptation and are not converted.
pub(crate) fn primaries_to_bt709(
    primaries: ffi::AVColorPrimaries,
) -> Result<Option<[[f64; 3]; 3]>, anyhow::Error> {
    let src: Chromaticities = match primaries {
        ffi::AVCOL_PRI_BT709 => return Ok(None),
        ffi::AVCOL_PRI_BT2020 | ffi::AVCOL_PRI_UNSPECIFIED => {
            [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046], D65]
        }
        ffi::AVCOL_PRI_SMPTE432 => [[0.680, 0.320], [0.265, 0.690], [0.150, 0.060], D65],
        ffi::AVCOL_PRI_BT470BG => [[0.64, 0.33], [0.29, 0.60], [0.15, 0.06], D65],
        ffi::AVCOL_PRI_SMPTE170M | ffi::AVCOL_PRI_SMPTE240M => {
            [[0.630, 0.340], [0.310, 0.595], [0.155, 0.070], D65]
        }
        ffi::AVCOL_PRI_EBU3213 => [[0.630, 0.340], [0.295, 0.605], [0.155, 0.077], D65],
        other => super::gpu_unsupported!(
            "converting colour primaries {other} to BT.709 (only D65 primaries)"
        ),
    };
    Ok(Some(mul3(&inv3(&rgb_to_xyz(&BT709)), &rgb_to_xyz(&src))))
}

/// The RGB -> XYZ matrix of a set of primaries (SMPTE RP 177).
fn rgb_to_xyz(c: &Chromaticities) -> [[f64; 3]; 3] {
    let xyz = |[x, y]: [f64; 2]| [x / y, 1.0, (1.0 - x - y) / y];
    let (r, g, b, w) = (xyz(c[0]), xyz(c[1]), xyz(c[2]), xyz(c[3]));
    let p = [[r[0], g[0], b[0]], [r[1], g[1], b[1]], [r[2], g[2], b[2]]];
    let pi = inv3(&p);
    let s: [f64; 3] = std::array::from_fn(|i| (0..3).map(|j| pi[i][j] * w[j]).sum());
    std::array::from_fn(|i| std::array::from_fn(|j| p[i][j] * s[j]))
}

fn mul3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn inv3(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c = |i: usize, j: usize| {
        let (r0, r1) = ((i + 1) % 3, (i + 2) % 3);
        let (c0, c1) = ((j + 1) % 3, (j + 2) % 3);
        m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0]
    };
    let det: f64 = (0..3).map(|j| m[0][j] * c(0, j)).sum();
    std::array::from_fn(|i| std::array::from_fn(|j| c(j, i) / det))
}

impl StreamColor {
    /// The stream's matrix (BT.601 when untagged, as swscale assumes) and
    /// range (full for `yuvj*` formats or a "pc"/"jpeg" range tag). Matrices
    /// that aren't a Kr/Kb pair (BT.2020 constant luminance, YCgCo, ICtCp,
    /// RGB, chroma-derived) are not converted on the GPU.
    pub(crate) fn new(
        colorspace: ffi::AVColorSpace,
        full_range: bool,
        tonemap: Option<Tonemap>,
    ) -> Result<Self, anyhow::Error> {
        let (kr, kb) = match colorspace {
            ffi::AVCOL_SPC_BT709 => (0.2126, 0.0722),
            ffi::AVCOL_SPC_BT2020_NCL => (0.2627, 0.0593),
            ffi::AVCOL_SPC_FCC => (0.30, 0.11),
            ffi::AVCOL_SPC_SMPTE240M => (0.212, 0.087),
            ffi::AVCOL_SPC_BT470BG
            | ffi::AVCOL_SPC_SMPTE170M
            | ffi::AVCOL_SPC_UNSPECIFIED
            | ffi::AVCOL_SPC_RESERVED => (0.299, 0.114),
            other => super::gpu_unsupported!("YUV matrix {other}"),
        };
        Ok(Self {
            kr,
            kb,
            full_range,
            tonemap,
        })
    }
}

/// HDR metadata seen so far: what FFmpeg's software decoders attach to
/// frames, which `tonemap` reads its signal peak from.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct HdrMetadata {
    /// MaxCLL, cd/m2.
    pub(crate) max_cll: Option<f64>,
    /// Mastering display peak luminance, cd/m2.
    pub(crate) mastering_max: Option<f64>,
}

impl HdrMetadata {
    /// Each field from `self`, else from `other`: FFmpeg's decoders attach
    /// the container's side data to a frame per type, only for the types the
    /// bitstream didn't provide.
    fn or(self, other: Self) -> Self {
        Self {
            max_cll: self.max_cll.or(other.max_cll),
            mastering_max: self.mastering_max.or(other.mastering_max),
        }
    }

    /// `ff_determine_signal_peak` on the linearized frame (in units of 100
    /// nits): MaxCLL, else the mastering peak, else 10 (the frame's transfer
    /// is linear by then, so never the PQ default of 100).
    fn peak(&self) -> f64 {
        match (self.max_cll, self.mastering_max) {
            (Some(cll), _) if cll > 0.0 => cll / 100.0,
            (_, Some(m)) if m > 0.0 => m / 100.0,
            _ => 10.0,
        }
    }
}

/// Frame-rate selection state: FFmpeg's `fps` filter (rounding to nearest),
/// which gives output slot `k` (time `k / fps`) the last frame whose
/// timestamp rounds to `k` or earlier.
/// Pure timestamp arithmetic, kept apart from the surfaces so it can be
/// tested on the CPU.
struct FpsSelect {
    /// Output time base (1 / fps).
    out_tb: ffi::AVRational,
    /// Next slot to fill; set from the first frame.
    next_slot: Option<i64>,
    /// pts and duration of the held frame (the last one pushed).
    held: Option<(i64, i64)>,
}

impl FpsSelect {
    fn new(out_tb: ffi::AVRational) -> Self {
        Self {
            out_tb,
            next_slot: None,
            held: None,
        }
    }

    /// Takes a frame (display order, pts in `time_base`) and returns the
    /// output slots the previously held frame fills: every slot before this
    /// frame's. This frame is held next.
    fn push(&mut self, pts: i64, duration: i64, time_base: ffi::AVRational) -> Range<i64> {
        let slot = rescale_near(pts, time_base, self.out_tb);
        let start = *self.next_slot.get_or_insert(slot);
        let slots = if self.held.is_some() {
            start..slot
        } else {
            start..start
        };
        self.next_slot = Some(start.max(slot));
        self.held = Some((pts, duration));
        slots
    }

    /// The slots the held frame fills at the end of the stream, which the
    /// `fps` filter puts at the held frame's end, rounded to the nearest
    /// slot: buffersrc closes at the last pts plus duration, so a frame
    /// without a duration ends at its own pts, as on the CPU path.
    fn finish(&mut self, time_base: ffi::AVRational) -> Range<i64> {
        let Some((pts, duration)) = self.held.take() else {
            return 0..0;
        };
        let end = rescale_near(pts + duration.max(0), time_base, self.out_tb);
        let start = self.next_slot.unwrap_or(end);
        self.next_slot = Some(start.max(end));
        start..end
    }
}

fn rescale_near(ts: i64, from: ffi::AVRational, to: ffi::AVRational) -> i64 {
    unsafe {
        ffi::av_rescale_q_rnd(
            ts,
            from,
            to,
            ffi::AV_ROUND_NEAR_INF | ffi::AV_ROUND_PASS_MINMAX,
        )
    }
}

/// Same rounding as the CPU paths, so frame_pts match them bit for bit.
fn ts_seconds(ts: i64, tb: ffi::AVRational) -> f64 {
    crate::util::pts_to_seconds(ts, tb)
}

/// A decoded picture: an FFmpeg CUDA frame (`*_cuvid`) or a compact
/// NV12/P016 tensor from the direct NVDEC session.
enum Surface {
    Av(AVFrame),
    Nvdec(nvdec::Picture),
}

pub(crate) struct GpuPipeline {
    device: i64,
    /// Torch id of this thread's side stream, where the pipeline's work runs.
    stream: i64,
    color: StreamColor,
    /// Output (height, width).
    out_size: (i64, i64),
    fps: Option<FpsSelect>,
    /// The last decoded frame with `fps` (one surface reference), held until
    /// the next frame says how many output slots it fills.
    held: Option<Surface>,
    /// `[chunk, H * 3 / 2, W]` NV12 rows waiting for conversion, allocated on
    /// the first frame (the native size is only known then).
    staging: Option<Tensor>,
    staged: i64,
    /// Rows of `staging`, and frames per conversion step ([`batch_sizes`]),
    /// set with `staging`.
    chunk: i64,
    frames_per_convert: i64,
    /// (height, width) of the frames within `staging`, whose rows are padded
    /// to even sizes for 4:2:0; set on the first frame.
    frame_size: (i64, i64),
    /// Output row of `staging[0]`.
    first_row: i64,
    /// Whether the output rows are in host memory.
    host_output: bool,
    /// Whether that host memory is pinned (see `copy_to_host`).
    pin_memory: bool,
    /// Bits per sample of the decoded surfaces (8 for NV12; 10/12 in the
    /// high bits of 16-bit P010/P016 samples), set on the first frame.
    bits: i64,
    /// The codec's bit depth (`bits_per_raw_sample`), for P016 surfaces.
    codec_bits: i32,
    /// Bitstream reading for HDR metadata (tone-mapped streams only).
    metadata: Option<MetadataReader>,
    /// Direct NVDEC decoding (see [`nvdec`]), when the stream allows it;
    /// otherwise frames come from FFmpeg's `*_cuvid` decoders.
    nvdec: Option<nvdec::Session>,
    /// Packet durations by pts, for the frames of FFmpeg's `*_cuvid`
    /// decoders, which leave `AVFrame.duration` at 0. The end of the stream
    /// is the last frame's pts plus its duration, so without them `fps`
    /// selection gives the last frame no slot.
    cuvid_durations: BTreeMap<i64, i64>,
    /// The caller's current stream, captured as each call switches to the
    /// side stream.
    caller_stream: i64,
    /// Data pointer of the GPU output the side stream was last ordered after
    /// (see [`GpuPipeline::order_after_caller`]); 0 before the first.
    ordered_output: usize,
}

/// Reads HDR metadata from the stream's packets (SEI / metadata OBUs), as
/// FFmpeg's software decoders do; NVDEC (`*_cuvid`) frames carry none.
struct MetadataReader {
    codec: ffi::AVCodecID,
    /// NAL length size of length-prefixed (avcC/hvcC) H.264/HEVC; `None`
    /// for Annex B start codes.
    nal_length_size: Option<usize>,
    /// Found in the bitstream (preferred, as by the decoders).
    bitstream: HdrMetadata,
    /// From the container (`coded_side_data`).
    container: HdrMetadata,
}

// SAFETY: the pipeline is created, used and dropped on the decoding thread;
// AVFrame and Tensor hold raw pointers that are not shared.
unsafe impl Send for GpuPipeline {}

impl GpuPipeline {
    pub(crate) fn new(
        device: i32,
        color: StreamColor,
        out_size: (i64, i64),
        frame_rate: Option<f64>,
        host_output: bool,
        pin_memory: bool,
        codec_bits: i32,
    ) -> Result<Self, anyhow::Error> {
        let fps = frame_rate
            .map(|fps| {
                if !(fps > 0.0 && fps.is_finite()) {
                    bail!("fps must be positive, got {fps}");
                }
                // The fps filter parses its rate as a rational; its output
                // time base is the inverse.
                let rate = unsafe { ffi::av_d2q(fps, 1_001_000) };
                Ok(FpsSelect::new(ffi::AVRational {
                    num: rate.den,
                    den: rate.num,
                }))
            })
            .transpose()?;
        let (stream, _) = crate::alloc::side_stream(device as i8)?;
        Ok(Self {
            device: device as i64,
            stream,
            color,
            out_size,
            fps,
            held: None,
            staging: None,
            frame_size: (0, 0),
            staged: 0,
            chunk: MAX_CHUNK,
            frames_per_convert: MAX_FRAMES_PER_CONVERT,
            first_row: 0,
            host_output,
            pin_memory,
            bits: 8,
            codec_bits,
            metadata: None,
            nvdec: None,
            cuvid_durations: BTreeMap::new(),
            caller_stream: 0,
            ordered_output: 0,
        })
    }

    /// Decodes the stream with NVDEC directly instead of FFmpeg's decoder.
    pub(crate) fn use_nvdec(&mut self, codecpar: &AVCodecParameters) -> Result<(), anyhow::Error> {
        self.nvdec = Some(nvdec::Session::new(
            self.device as i32,
            codecpar,
            self.codec_bits,
        )?);
        Ok(())
    }

    pub(crate) fn decodes_directly(&self) -> bool {
        self.nvdec.is_some()
    }

    /// Feeds a packet (`None` ends the stream) to the direct NVDEC session
    /// and takes the pictures it completes. Returns the pts of the first
    /// picture, for the caller's stream start.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode(
        &mut self,
        packet: Option<&AVPacket>,
        frame_data: &mut Tensor,
        frame_data_ptr: &mut usize,
        frame_pts: &mut Vec<f64>,
        frames: &mut Vec<Frame>,
        time_base: ffi::AVRational,
        start_time: Option<f64>,
    ) -> Result<Option<i64>, anyhow::Error> {
        let _stream = self.on_side_stream()?;
        let session = self.nvdec.as_mut().context("no direct NVDEC session")?;
        let pictures = session.decode(packet)?;
        let first = pictures.first().map(|p| p.pts);
        for picture in pictures {
            let (pts, duration) = (picture.pts, picture.duration);
            self.push_surface(
                Surface::Nvdec(picture),
                pts,
                duration,
                frame_data,
                frame_data_ptr,
                frame_pts,
                frames,
                time_base,
                start_time,
            )?;
        }
        Ok(first)
    }

    /// Ends a direct NVDEC session whose decode stopped early (the output is
    /// full), checking that its pictures matched its packets.
    pub(crate) fn end_early(&mut self) -> Result<(), anyhow::Error> {
        let _stream = self.on_side_stream()?;
        match self.nvdec.as_mut() {
            Some(session) => session.end_early(),
            None => Ok(()),
        }
    }

    /// Makes the side stream torch's current stream until the guard drops,
    /// noting the caller's stream it replaces.
    fn on_side_stream(&mut self) -> Result<crate::alloc::StreamGuard, anyhow::Error> {
        let guard = crate::alloc::StreamGuard::new(self.device as i8, self.stream)?;
        self.caller_stream = guard.previous();
        Ok(guard)
    }

    /// Orders the side stream after the caller's stream before it first
    /// writes a GPU output: torch's allocator handed the output out on the
    /// caller's stream, where earlier work may still use that memory. Only
    /// the output writes wait, so NVDEC keeps decoding meanwhile.
    fn order_after_caller(&mut self, frame_data: &Tensor) -> Result<(), anyhow::Error> {
        if self.host_output {
            return Ok(());
        }
        let output = frame_data.data_ptr() as usize;
        if output != self.ordered_output {
            crate::alloc::wait_stream(self.device as i8, self.stream, self.caller_stream)?;
            self.ordered_output = output;
        }
        Ok(())
    }

    fn cuda(&self) -> Device {
        Device::Cuda(self.device as usize)
    }

    /// Starts reading HDR metadata for tone mapping: the codec, its
    /// extradata (avcC/hvcC/av1C, which may carry SEI/OBUs) and the
    /// container's side data. A no-op unless the stream is tone-mapped.
    pub(crate) fn set_bitstream(
        &mut self,
        codec: ffi::AVCodecID,
        extradata: &[u8],
        container: HdrMetadata,
    ) {
        if self.color.tonemap.is_none() {
            return;
        }
        let mut reader = MetadataReader {
            codec,
            nal_length_size: None,
            bitstream: HdrMetadata::default(),
            container,
        };
        reader.read_extradata(extradata);
        self.metadata = Some(reader);
    }

    /// Records a packet's duration by its pts for `fps` selection on the
    /// `*_cuvid` path (the direct NVDEC session times its own pictures).
    /// Callers stop once the output is full: frames are then no longer
    /// pushed, and `push` is what spends the entries.
    pub(crate) fn observe_timing(&mut self, pts: i64, duration: i64) {
        if self.nvdec.is_none() && self.fps.is_some() && pts != ffi::AV_NOPTS_VALUE && duration > 0
        {
            self.cuvid_durations.insert(pts, duration);
        }
    }

    /// Reads HDR metadata from a packet about to be decoded.
    pub(crate) fn observe_packet(&mut self, data: &[u8]) {
        if let Some(reader) = self.metadata.as_mut() {
            reader.read_packet(data);
        }
    }

    fn peak(&self) -> f64 {
        match &self.metadata {
            Some(r) => r.bitstream.or(r.container).peak(),
            None => HdrMetadata::default().peak(),
        }
    }

    /// Takes one decoded frame (display order, pts in `time_base`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push(
        &mut self,
        frame: &AVFrame,
        frame_data: &mut Tensor,
        frame_data_ptr: &mut usize,
        frame_pts: &mut Vec<f64>,
        frames: &mut Vec<Frame>,
        time_base: ffi::AVRational,
        start_time: Option<f64>,
    ) -> Result<(), anyhow::Error> {
        let _stream = self.on_side_stream()?;
        if frame.format != ffi::AV_PIX_FMT_CUDA {
            bail!(
                "expected a CUDA frame on the GPU pipeline, got pixel format {}",
                frame.format
            );
        }
        if frame.pts == ffi::AV_NOPTS_VALUE {
            super::gpu_unsupported!("the GPU pipeline needs frame timestamps");
        }
        // Frames come out in display order, so earlier entries are spent
        // (pictures the decoder dropped included).
        let recorded = self.cuvid_durations.remove(&frame.pts);
        self.cuvid_durations = self.cuvid_durations.split_off(&frame.pts);
        let duration = if frame.duration > 0 {
            frame.duration
        } else {
            recorded.unwrap_or(0)
        };
        self.push_surface(
            Surface::Av(frame.clone()),
            frame.pts,
            duration,
            frame_data,
            frame_data_ptr,
            frame_pts,
            frames,
            time_base,
            start_time,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn push_surface(
        &mut self,
        surface: Surface,
        pts: i64,
        duration: i64,
        frame_data: &mut Tensor,
        frame_data_ptr: &mut usize,
        frame_pts: &mut Vec<f64>,
        frames: &mut Vec<Frame>,
        time_base: ffi::AVRational,
        start_time: Option<f64>,
    ) -> Result<(), anyhow::Error> {
        let retired = if let Some(fps) = self.fps.as_mut() {
            let slots = fps.push(pts, duration, time_base);
            self.fill(
                slots,
                frame_data,
                frame_data_ptr,
                frame_pts,
                frames,
                start_time,
            )?;
            self.held.replace(surface)
        } else {
            let seconds = ts_seconds(pts, time_base);
            if !start_time.is_some_and(|s| seconds < s) {
                self.emit(
                    &surface,
                    seconds,
                    frame_data,
                    frame_data_ptr,
                    frame_pts,
                    frames,
                    time_base,
                    pts,
                )?;
            }
            Some(surface)
        };
        // emit copies into staging on the session's stream. Only retire
        // the prior FPS picture after every slot that needs it is queued.
        if let (Some(Surface::Nvdec(picture)), Some(session)) = (retired, self.nvdec.as_mut()) {
            session.recycle(picture);
        }
        Ok(())
    }

    /// Emits the held frame for `slots`, dropping slots before the window
    /// start and stopping when the output is full.
    fn fill(
        &mut self,
        slots: Range<i64>,
        frame_data: &mut Tensor,
        frame_data_ptr: &mut usize,
        frame_pts: &mut Vec<f64>,
        frames: &mut Vec<Frame>,
        start_time: Option<f64>,
    ) -> Result<(), anyhow::Error> {
        let Some(held) = self.held.take() else {
            return Ok(());
        };
        let out_tb = self.fps.as_ref().expect("fps selection").out_tb;
        let capacity = frame_data.size()[0];
        for k in slots {
            if *frame_data_ptr as i64 >= capacity {
                break;
            }
            let t = ts_seconds(k, out_tb);
            if !start_time.is_some_and(|s| t < s) {
                self.emit(
                    &held,
                    t,
                    frame_data,
                    frame_data_ptr,
                    frame_pts,
                    frames,
                    out_tb,
                    k,
                )?;
            }
        }
        self.held = Some(held);
        Ok(())
    }

    /// Stages `frame` as the next output row.
    #[allow(clippy::too_many_arguments)]
    fn emit(
        &mut self,
        surface: &Surface,
        seconds: f64,
        frame_data: &mut Tensor,
        frame_data_ptr: &mut usize,
        frame_pts: &mut Vec<f64>,
        frames: &mut Vec<Frame>,
        time_base: ffi::AVRational,
        pts: i64,
    ) -> Result<(), anyhow::Error> {
        let row = *frame_data_ptr as i64;
        if row >= frame_data.size()[0] {
            log::warn!("Insufficient storage available for decoded frames, dropping frame");
            return Ok(());
        }
        // (w, h) is the frame; (pw, ph) the even, 4:2:0 size staged.
        let ((w, h), (pw, ph)) = match surface {
            Surface::Av(frame) => {
                let (w, h) = (frame.width as i64, frame.height as i64);
                ((w, h), (w + (w & 1), h + (h & 1)))
            }
            Surface::Nvdec(p) => {
                let [rows, wb] = p.nv12.size()[..] else {
                    bail!("NVDEC picture is not 2-D");
                };
                let pw = if p.bits > 8 { wb / 2 } else { wb };
                let ph = rows * 2 / 3;
                ((p.size.0.min(pw), p.size.1.min(ph)), (pw, ph))
            }
        };
        if w <= 0 || h <= 0 || pw % 2 != 0 || ph % 2 != 0 {
            super::gpu_unsupported!("unusable frame size {w}x{h} (staged as {pw}x{ph})");
        }
        let bits = match surface {
            Surface::Av(frame) => surface_bits(frame, self.codec_bits)?,
            Surface::Nvdec(p) => p.bits,
        };
        if self.staging.is_none() {
            self.bits = bits;
            let bytes = if bits > 8 { 2 } else { 1 };
            (self.chunk, self.frames_per_convert) = batch_sizes(
                (ph, pw),
                bytes,
                (h, w) != (ph, pw),
                self.out_size,
                self.color.tonemap.is_some(),
                self.host_output,
            );
            self.staging = Some(
                Tensor::f_empty(
                    [self.chunk, ph * 3 / 2, pw * bytes],
                    (Kind::Uint8, self.cuda()),
                )
                .context("allocating the NV12 staging buffer")?,
            );
            self.frame_size = (h, w);
            self.first_row = row;
        } else if bits != self.bits {
            super::gpu_unsupported!(
                "the bit depth changed mid-stream ({} -> {bits} bits)",
                self.bits
            );
        }
        let bytes = if self.bits > 8 { 2 } else { 1 };
        let (wb, pwb) = (w * bytes, pw * bytes);
        if self.staged == self.chunk {
            self.convert(frame_data, false)?;
        }
        if self.staged == 0 {
            self.first_row = row;
        }
        let staging = self.staging.as_mut().expect("allocated above");
        let mut dst = staging.f_select(0, self.staged)?;
        if dst.size() != [ph * 3 / 2, pwb] || self.frame_size != (h, w) {
            super::gpu_unsupported!(
                "frame size changed mid-stream ({}x{} -> {w}x{h})",
                self.frame_size.1,
                self.frame_size.0
            );
        }
        let device = self.cuda();
        let frame = match surface {
            Surface::Av(frame) => frame,
            Surface::Nvdec(p) => {
                dst.f_copy_(&p.nv12)?;
                return self.emitted(
                    seconds,
                    frame_data,
                    frame_data_ptr,
                    frame_pts,
                    frames,
                    time_base,
                    pts,
                    row,
                );
            }
        };
        anyhow::ensure!(
            !frame.data[0].is_null()
                && !frame.data[1].is_null()
                && i64::from(frame.linesize[0]) >= wb
                && i64::from(frame.linesize[1]) >= pwb,
            "CUDA frame planes are missing or narrower than {w}x{h}"
        );
        // SAFETY: data[0]/data[1] are the frame's device Y and UV planes
        // (checked non-null): `h` rows of `wb` luma bytes and `ph / 2` rows of
        // `pwb` interleaved chroma bytes (4:2:0 rounds chroma up), within
        // their linesizes (checked above). The views are only read by the
        // copies queued here, on the stream NVDEC writes the frame on, before
        // the frame is released.
        unsafe {
            let y = Tensor::f_from_blob(
                frame.data[0] as *const u8,
                &[h, wb],
                &[frame.linesize[0] as i64, 1],
                Kind::Uint8,
                device,
            )?;
            let uv = Tensor::f_from_blob(
                frame.data[1] as *const u8,
                &[ph / 2, pwb],
                &[frame.linesize[1] as i64, 1],
                Kind::Uint8,
                device,
            )?;
            dst.f_narrow(0, 0, h)?.f_narrow(1, 0, wb)?.f_copy_(&y)?;
            dst.f_narrow(0, ph, ph / 2)?.f_copy_(&uv)?;
        }
        // Odd sizes: repeat the last luma column / row into the padding,
        // which the conversion crops.
        if pw > w {
            let last = dst.f_narrow(1, wb - bytes, bytes)?.f_narrow(0, 0, h)?;
            dst.f_narrow(1, wb, bytes)?
                .f_narrow(0, 0, h)?
                .f_copy_(&last)?;
        }
        if ph > h {
            let last = dst.f_narrow(0, h - 1, 1)?;
            dst.f_narrow(0, h, 1)?.f_copy_(&last)?;
        }
        self.emitted(
            seconds,
            frame_data,
            frame_data_ptr,
            frame_pts,
            frames,
            time_base,
            pts,
            row,
        )
    }

    /// Records the row just staged.
    #[allow(clippy::too_many_arguments)]
    fn emitted(
        &mut self,
        seconds: f64,
        frame_data: &mut Tensor,
        frame_data_ptr: &mut usize,
        frame_pts: &mut Vec<f64>,
        frames: &mut Vec<Frame>,
        time_base: ffi::AVRational,
        pts: i64,
        row: i64,
    ) -> Result<(), anyhow::Error> {
        self.staged += 1;
        *frame_data_ptr += 1;
        frame_pts.push(seconds);
        frames.push(Frame::Video {
            width: self.out_size.1 as i32,
            height: self.out_size.0 as i32,
            pts,
            best_effort_timestamp: pts,
            data: frame_data.f_narrow(0, row, 1)?,
            time_base,
        });
        Ok(())
    }

    /// Converts the staged rows into the output; `last` waits for the copy.
    fn convert(&mut self, frame_data: &mut Tensor, last: bool) -> Result<(), anyhow::Error> {
        let n = self.staged;
        if n == 0 {
            if last && self.host_output && self.pin_memory {
                // Earlier chunks were copied asynchronously; with no chunk
                // left to copy synchronously, wait for them here.
                crate::alloc::synchronize_stream(self.device as i8, self.stream)?;
            }
            return Ok(());
        }
        let staging = self.staging.as_ref().expect("staged rows imply a buffer");
        let mut nv12 = staging.f_narrow(0, 0, n)?;
        if self.bits > 8 {
            nv12 = nv12.f_view_dtype(Kind::Int16)?;
        }
        let (oh, ow) = self.out_size;
        let rows = frame_data.f_narrow(0, self.first_row, n)?;
        // Pack into the final rows on the GPU. A host transfer still needs
        // one contiguous GPU buffer for the entire chunk.
        let staging_rgb;
        let rgb = if self.host_output {
            staging_rgb = Tensor::f_empty([n, oh, ow, 3], (Kind::Uint8, self.cuda()))?;
            &staging_rgb
        } else {
            self.order_after_caller(frame_data)?;
            &rows
        };
        let peak = self.peak();
        nv12_to_rgb_resized(
            &nv12,
            self.frame_size,
            self.color,
            self.bits,
            peak,
            (oh, ow),
            self.frames_per_convert,
            rgb,
        )?;
        if self.host_output {
            crate::alloc::copy_to_host(&rows, rgb, last, self.pin_memory)?;
        }
        self.first_row += n;
        self.staged = 0;
        Ok(())
    }

    /// Emits the held frame up to the end of the stream and converts what is
    /// left. EOF follows the `fps` filter: the last frame's end (its pts plus
    /// duration), rounded to the nearest slot.
    pub(crate) fn finish(
        &mut self,
        frame_data: &mut Tensor,
        frame_data_ptr: &mut usize,
        frame_pts: &mut Vec<f64>,
        frames: &mut Vec<Frame>,
        time_base: ffi::AVRational,
        start_time: Option<f64>,
    ) -> Result<(), anyhow::Error> {
        let _stream = self.on_side_stream()?;
        if let Some(fps) = self.fps.as_mut() {
            let slots = fps.finish(time_base);
            self.fill(
                slots,
                frame_data,
                frame_data_ptr,
                frame_pts,
                frames,
                start_time,
            )?;
        }
        self.held = None;
        self.convert(frame_data, true)?;
        if !self.host_output {
            // GPU output: the caller may read the tensor on any stream.
            crate::alloc::synchronize_stream(self.device as i8, self.stream)?;
        }
        Ok(())
    }
}

impl Drop for GpuPipeline {
    /// Waits for the side stream's queued work, so that on an error exit the
    /// output (dropped after the pipeline, see `FilteringContext`) is not
    /// freed, and reused, while copies into it are still queued. After a
    /// completed decode the stream is idle and this returns at once.
    fn drop(&mut self) {
        if let Err(e) = crate::alloc::synchronize_stream(self.device as i8, self.stream) {
            log::warn!("could not synchronize the GPU pipeline's stream: {e:#}");
        }
    }
}

/// Bits per sample of the decoder's 4:2:0 surfaces: 8 (NV12), 10 (P010) or
/// the codec's depth (P016, 12-bit sources).
fn surface_bits(frame: &AVFrame, codec_bits: i32) -> Result<i64, anyhow::Error> {
    let frames_ctx = frame.hw_frames_ctx;
    if frames_ctx.is_null() {
        bail!("CUDA frame without a hardware frames context");
    }
    let sw_format = unsafe { (*((*frames_ctx).data as *const ffi::AVHWFramesContext)).sw_format };
    match sw_format {
        ffi::AV_PIX_FMT_NV12 => Ok(8),
        ffi::AV_PIX_FMT_P010LE => Ok(10),
        ffi::AV_PIX_FMT_P016LE => Ok(if (9..=16).contains(&codec_bits) {
            codec_bits as i64
        } else {
            12
        }),
        _ => super::gpu_unsupported!(
            "the GPU pipeline supports 4:2:0 (NV12/P010/P016) surfaces, got pixel format {sw_format}"
        ),
    }
}

/// Check each plane after cropping. At native size Y already matches, and
/// at half size the interleaved UV plane usually does. Keep its strides.
fn resize_plane(plane: Tensor, size: [i64; 2]) -> Result<Tensor, tch::TchError> {
    let (_, _, h, w) = plane.size4()?;
    if [h, w] == size {
        return Ok(plane);
    }
    plane.f_internal_upsample_bilinear2d_aa(size, false, None::<f64>, None::<f64>)
}

/// `[T, H * 3 / 2, W]` NV12 (uint8) or P010/P016 (int16 holding 16-bit
/// samples) on the GPU -> `out` `[T, h, w, 3]` uint8: antialiased bilinear
/// resize of Y and of the half-size UV planes to `size`, then YUV -> RGB
/// (and the tone mapping of `color`), in float32, rounded. `frame` is the
/// (height, width) of the picture within the even `H x W` surface; for an odd
/// size, chroma is first upsampled to the surface size and both planes are
/// cropped to `frame` before the resize. Converts `per_step` frames at a
/// time.
#[allow(clippy::too_many_arguments)]
fn nv12_to_rgb_resized(
    nv12: &Tensor,
    frame: (i64, i64),
    color: StreamColor,
    bits: i64,
    peak: f64,
    size: (i64, i64),
    per_step: i64,
    out: &Tensor,
) -> Result<(), anyhow::Error> {
    let s = nv12.size();
    let (t, h3, w) = (s[0], s[1], s[2]);
    let h = h3 * 2 / 3;
    let y = nv12.f_narrow(1, 0, h)?.f_unsqueeze(1)?;
    let uv = nv12
        .f_narrow(1, h, h / 2)?
        .f_view([t, h / 2, w / 2, 2])?
        .f_permute([0, 3, 1, 2])?;
    let StreamColor {
        kr,
        kb,
        full_range,
        tonemap,
    } = color;
    let kg = 1.0 - kr - kb;
    // Range in units of the source's `bits`: 8-bit values are the
    // reference's (16/219/128/224, 0/255/128/255) exactly.
    let unit = (1i64 << (bits - 8)) as f64;
    let (ys, yo, co, cs) = if full_range {
        let max = ((1i64 << bits) - 1) as f64;
        (1.0 / max, 0.0, 128.0 * unit, 1.0 / max)
    } else {
        (
            1.0 / (219.0 * unit),
            16.0 * unit,
            128.0 * unit,
            1.0 / (224.0 * unit),
        )
    };
    // 16-bit surfaces hold the sample in the high bits.
    let to_float = |x: Tensor| -> Result<Tensor, anyhow::Error> {
        if bits > 8 {
            Ok(x.f_to_kind(Kind::Int)?
                .f_bitwise_and(0xFFFF)?
                .f_to_kind(Kind::Float)?
                .f_mul_scalar(1.0 / (1i64 << (16 - bits)) as f64)?)
        } else {
            Ok(x.f_to_kind(Kind::Float)?)
        }
    };
    let mut i = 0;
    while i < t {
        let n = per_step.min(t - i);
        let size = [size.0, size.1];
        let mut yf = to_float(y.f_narrow(0, i, n)?)?;
        let mut cf = to_float(uv.f_narrow(0, i, n)?)?;
        if frame != (h, w) {
            cf = cf
                .f_upsample_bilinear2d(&[h, w][..], false, None::<f64>, None::<f64>)?
                .f_narrow(2, 0, frame.0)?
                .f_narrow(3, 0, frame.1)?;
            yf = yf.f_narrow(2, 0, frame.0)?.f_narrow(3, 0, frame.1)?;
        }
        let yy = resize_plane(yf, size)?;
        let cc = resize_plane(cf, size)?;
        let yy = yy.f_select(1, 0)?.f_sub_scalar(yo)?.f_mul_scalar(ys)?;
        let cb = cc.f_select(1, 0)?.f_sub_scalar(co)?.f_mul_scalar(cs)?;
        let cr = cc.f_select(1, 1)?.f_sub_scalar(co)?.f_mul_scalar(cs)?;
        let r = yy.f_add(&cr.f_mul_scalar(2.0 * (1.0 - kr))?)?;
        let b = yy.f_add(&cb.f_mul_scalar(2.0 * (1.0 - kb))?)?;
        let g = yy
            .f_sub(&r.f_mul_scalar(kr)?)?
            .f_sub(&b.f_mul_scalar(kb)?)?
            .f_div_scalar(kg)?;
        let mut rgb = Tensor::f_stack(&[r, g, b], 1)?;
        if let Some(tm) = tonemap {
            rgb = tone_map(&rgb, tm, peak)?;
        }
        let _ = rgb.f_mul_scalar_(255)?;
        let _ = rgb.f_round_()?;
        let _ = rgb.f_clamp_(0, 255)?;
        let mut dst = out.f_narrow(0, i, n)?;
        // The permutation is a view. Let copy_ cast and pack in one pass.
        dst.f_copy_(&rgb.f_permute([0, 2, 3, 1])?)?;
        i += n;
    }
    Ok(())
}

/// Hable's filmic curve, as FFmpeg's `tonemap` filter evaluates it.
fn hable(x: &Tensor) -> Result<Tensor, anyhow::Error> {
    let (a, b, c, d, e, f) = (0.15, 0.50, 0.10, 0.20, 0.02, 0.30);
    let num = x
        .f_mul(&x.f_mul_scalar(a)?.f_add_scalar(b * c)?)?
        .f_add_scalar(d * e)?;
    let den = x
        .f_mul(&x.f_mul_scalar(a)?.f_add_scalar(b)?)?
        .f_add_scalar(d * f)?;
    Ok(num.f_div(&den)?.f_sub_scalar(e / f)?)
}

fn hable_scalar(x: f64) -> f64 {
    let (a, b, c, d, e, f) = (0.15, 0.50, 0.10, 0.20, 0.02, 0.30);
    (x * (x * a + b * c) + d * e) / (x * (x * a + b) + d * f) - e / f
}

/// Non-linear R'G'B' `[n, 3, h, w]` (BT.2020 or tagged primaries) -> tone
/// mapped non-linear BT.709 R'G'B', following the CPU path's filter chain.
fn tone_map(rgb: &Tensor, tm: Tonemap, peak: f64) -> Result<Tensor, anyhow::Error> {
    let x = rgb.f_clamp_min(0.0)?;
    // 1. Linear light, 1.0 = 100 nits (zscale npl=100).
    let lin = match tm.transfer {
        Transfer::Pq => {
            let (m1, m2) = (0.1593017578125, 78.84375);
            let (c1, c2, c3) = (0.8359375, 18.8515625, 18.6875);
            let xp = x.f_pow_tensor_scalar(1.0 / m2)?;
            let num = xp.f_sub_scalar(c1)?.f_clamp_min(0.0)?;
            let den = xp.f_mul_scalar(-c3)?.f_add_scalar(c2)?;
            num.f_div(&den)?
                .f_pow_tensor_scalar(1.0 / m1)?
                .f_mul_scalar(100.0)?
        }
        Transfer::Hlg => {
            let (a, b, c) = (0.17883277, 0.28466892, 0.55991073);
            let low = x.f_mul(&x)?.f_div_scalar(3.0)?;
            let high = x
                .f_sub_scalar(c)?
                .f_div_scalar(a)?
                .f_exp()?
                .f_add_scalar(b)?
                .f_div_scalar(12.0)?;
            let e = low.f_where_self(&x.f_le(0.5)?, &high)?;
            // OOTF as zimg applies it: system gamma 1.2 on each component
            // (not on BT.2100's luminance, which desaturates bright
            // colours against the CPU path), 1000-nit peak.
            e.f_pow_tensor_scalar(1.2)?.f_mul_scalar(10.0)?
        }
        Transfer::Gamma => x.f_pow_tensor_scalar(2.4)?,
    };
    // 2. Hable on the brightest component, scaling all three alike.
    let sig = lin.f_amax(&[1i64][..], true)?.f_clamp_min(1e-6)?;
    let scale = hable(&sig)?.f_div_scalar(hable_scalar(peak))?.f_div(&sig)?;
    let mut lin = lin.f_mul(&scale)?;
    // 3. Wide-gamut primaries -> BT.709.
    if let Some(m) = tm.to_bt709 {
        let c = [
            lin.f_select(1, 0)?,
            lin.f_select(1, 1)?,
            lin.f_select(1, 2)?,
        ];
        let row = |m: [f64; 3]| -> Result<Tensor, anyhow::Error> {
            Ok(c[0]
                .f_mul_scalar(m[0])?
                .f_add(&c[1].f_mul_scalar(m[1])?)?
                .f_add(&c[2].f_mul_scalar(m[2])?)?)
        };
        lin = Tensor::f_stack(&[row(m[0])?, row(m[1])?, row(m[2])?], 1)?;
    }
    // 4. BT.1886 inverse EOTF (zimg's display-referred BT.709 transfer).
    Ok(lin.f_clamp_min(0.0)?.f_pow_tensor_scalar(1.0 / 2.4)?)
}

fn be16(b: &[u8]) -> u32 {
    u32::from(b[0]) << 8 | u32::from(b[1])
}

fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

/// Removes H.264/HEVC emulation prevention bytes (00 00 03 -> 00 00).
fn unescape(nal: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(nal.len());
    let mut zeros = 0;
    for &b in nal {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    out
}

/// Reads a leb128 value; returns it and its byte length.
fn leb128(b: &[u8]) -> Option<(usize, usize)> {
    let mut v = 0usize;
    for (i, &byte) in b.iter().enumerate().take(8) {
        v |= ((byte & 0x7f) as usize) << (7 * i);
        if byte & 0x80 == 0 {
            return Some((v, i + 1));
        }
    }
    None
}

impl MetadataReader {
    fn read_extradata(&mut self, ex: &[u8]) {
        match self.codec {
            ffi::AV_CODEC_ID_HEVC if ex.len() >= 23 && ex[0] == 1 => {
                self.nal_length_size = Some((ex[21] & 3) as usize + 1);
                // hvcC NAL arrays: SEI may be stored here.
                let mut i = 23;
                for _ in 0..ex[22] {
                    if i + 3 > ex.len() {
                        return;
                    }
                    let n = be16(&ex[i + 1..]) as usize;
                    i += 3;
                    for _ in 0..n {
                        if i + 2 > ex.len() {
                            return;
                        }
                        let len = be16(&ex[i..]) as usize;
                        if i + 2 + len > ex.len() {
                            return;
                        }
                        let nal = ex[i + 2..i + 2 + len].to_vec();
                        self.read_nal(&nal);
                        i += 2 + len;
                    }
                }
            }
            ffi::AV_CODEC_ID_H264 if ex.len() >= 5 && ex[0] == 1 => {
                self.nal_length_size = Some((ex[4] & 3) as usize + 1);
            }
            ffi::AV_CODEC_ID_AV1 if ex.len() > 4 => self.read_obus(&ex[4..]),
            _ => {}
        }
    }

    fn read_packet(&mut self, data: &[u8]) {
        match self.codec {
            ffi::AV_CODEC_ID_HEVC | ffi::AV_CODEC_ID_H264 => match self.nal_length_size {
                Some(n) => {
                    let mut i = 0;
                    while i + n <= data.len() {
                        let len = data[i..i + n]
                            .iter()
                            .fold(0usize, |a, &b| a << 8 | b as usize);
                        i += n;
                        if len == 0 || i + len > data.len() {
                            return;
                        }
                        self.read_nal(&data[i..i + len]);
                        i += len;
                    }
                }
                None => {
                    // Annex B: NAL units between 00 00 01 start codes.
                    let mut starts = Vec::new();
                    let mut i = 0;
                    while i + 3 <= data.len() {
                        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
                            starts.push(i + 3);
                            i += 3;
                        } else {
                            i += 1;
                        }
                    }
                    for (k, &st) in starts.iter().enumerate() {
                        let end = starts.get(k + 1).map_or(data.len(), |&e| e - 3);
                        if st < end {
                            self.read_nal(&data[st..end]);
                        }
                    }
                }
            },
            ffi::AV_CODEC_ID_AV1 => self.read_obus(data),
            _ => {}
        }
    }

    fn read_nal(&mut self, nal: &[u8]) {
        let payload = match self.codec {
            // HEVC prefix SEI (type 39), 2-byte header.
            ffi::AV_CODEC_ID_HEVC if nal.len() > 2 && (nal[0] >> 1) & 0x3f == 39 => &nal[2..],
            // H.264 SEI (type 6), 1-byte header.
            ffi::AV_CODEC_ID_H264 if nal.len() > 1 && nal[0] & 0x1f == 6 => &nal[1..],
            _ => return,
        };
        let sei = unescape(payload);
        let mut i = 0;
        while i < sei.len() {
            let read = |i: &mut usize| -> Option<usize> {
                let mut v = 0;
                while *i < sei.len() && sei[*i] == 0xff {
                    v += 255;
                    *i += 1;
                }
                let b = *sei.get(*i)? as usize;
                *i += 1;
                Some(v + b)
            };
            let (Some(ty), Some(size)) = (read(&mut i), read(&mut i)) else {
                return;
            };
            if i + size > sei.len() {
                return;
            }
            let p = &sei[i..i + size];
            match ty {
                // mastering_display_colour_volume: max luminance, 0.0001 cd/m2.
                137 if size >= 24 => {
                    self.bitstream.mastering_max = Some(f64::from(be32(&p[16..])) / 10000.0)
                }
                // content_light_level_info: MaxCLL, cd/m2.
                144 if size >= 4 => self.bitstream.max_cll = Some(f64::from(be16(p))),
                _ => {}
            }
            i += size;
            // rbsp_trailing_bits
            if i + 1 == sei.len() && sei[i] == 0x80 {
                return;
            }
        }
    }

    /// AV1 metadata OBUs (type 5): HDR_CLL (1) and HDR_MDCV (2).
    fn read_obus(&mut self, data: &[u8]) {
        let mut i = 0;
        while i < data.len() {
            let h = data[i];
            let ty = (h >> 3) & 0xf;
            let ext = ((h >> 2) & 1) as usize;
            i += 1 + ext;
            let size = if (h >> 1) & 1 == 1 {
                let Some((size, n)) = data.get(i..).and_then(leb128) else {
                    return;
                };
                i += n;
                size
            } else {
                data.len().saturating_sub(i)
            };
            if i + size > data.len() {
                return;
            }
            let obu = &data[i..i + size];
            if ty == 5 {
                if let Some((kind, n)) = leb128(obu) {
                    let body = &obu[n..];
                    match kind {
                        1 if body.len() >= 4 => {
                            self.bitstream.max_cll = Some(f64::from(be16(body)))
                        }
                        // luminance_max is 24.8 fixed point.
                        2 if body.len() >= 24 => {
                            self.bitstream.mastering_max =
                                Some(f64::from(be32(&body[16..])) / 256.0)
                        }
                        _ => {}
                    }
                }
            }
            i += size;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_reuses_matching_planes_only() -> anyhow::Result<()> {
        let data = Tensor::arange(120, (Kind::Float, Device::Cpu));
        let cropped_y = data.view([2, 1, 6, 10]).narrow(2, 0, 5).narrow(3, 0, 9);
        let uv = data.view([2, 3, 10, 2]).permute([0, 3, 1, 2]);
        for plane in [cropped_y, uv] {
            let (_, _, h, w) = plane.size4()?;
            for size in [[h, w], [h, w + 1], [h - 1, w]] {
                let expected = plane.f_internal_upsample_bilinear2d_aa(
                    size,
                    false,
                    None::<f64>,
                    None::<f64>,
                )?;
                let actual = resize_plane(plane.shallow_clone(), size)?;
                assert!(actual.equal(&expected));
                assert_eq!(actual.data_ptr() == plane.data_ptr(), size == [h, w]);
            }
        }
        Ok(())
    }

    #[test]
    fn peak_takes_each_field_from_the_bitstream_else_the_container() {
        let meta = |max_cll, mastering_max| HdrMetadata {
            max_cll,
            mastering_max,
        };
        // Bitstream mastering only, container MaxCLL: MaxCLL wins, as on the CPU.
        let merged = meta(None, Some(4000.0)).or(meta(Some(1000.0), None));
        assert_eq!(merged.peak(), 10.0);
        // Bitstream MaxCLL 0 (unknown) with a container mastering peak.
        let merged = meta(Some(0.0), None).or(meta(None, Some(1000.0)));
        assert_eq!(merged.peak(), 10.0);
        let merged = meta(Some(0.0), None).or(meta(None, Some(4000.0)));
        assert_eq!(merged.peak(), 40.0);
        // The bitstream's own value wins over the container's.
        let merged = meta(Some(600.0), None).or(meta(Some(1000.0), None));
        assert_eq!(merged.peak(), 6.0);
    }

    #[test]
    fn conversion_packs_rgb_into_only_the_requested_rows() -> anyhow::Result<()> {
        // Three 2x2 NV12 frames with neutral, red and blue chroma. The
        // last frame is a partial step, between untouched output rows.
        let nv12 = Tensor::from_slice(&[
            0u8, 64, 128, 255, 128, 128, // neutral
            128, 128, 128, 128, 128, 255, // red
            128, 128, 128, 128, 255, 128, // blue
        ])
        .view([3, 3, 2]);
        let output = Tensor::full([5, 2, 2, 3], 42, (Kind::Uint8, Device::Cpu));
        nv12_to_rgb_resized(
            &nv12,
            (2, 2),
            StreamColor {
                kr: 0.299,
                kb: 0.114,
                full_range: true,
                tonemap: None,
            },
            8,
            1.0,
            (2, 2),
            2,
            &output.narrow(0, 1, 3),
        )?;
        let expected = [
            vec![42u8; 12],
            vec![0, 0, 0, 64, 64, 64, 128, 128, 128, 255, 255, 255],
            [255, 37, 128].repeat(4),
            [128, 84, 255].repeat(4),
            vec![42; 12],
        ]
        .concat();
        assert_eq!(Vec::<u8>::try_from(output.view([-1]))?, expected);
        Ok(())
    }

    fn reader(codec: ffi::AVCodecID) -> MetadataReader {
        MetadataReader {
            codec,
            nal_length_size: Some(4),
            bitstream: HdrMetadata::default(),
            container: HdrMetadata::default(),
        }
    }

    #[test]
    fn hevc_sei_cll_and_mastering() {
        // Prefix SEI NAL: CLL (144, size 4: 1000, 400) and MDCV (137, size 24,
        // max 1000 cd/m2 = 10_000_000), length-prefixed.
        let mut sei = vec![0x4e, 0x01, 144, 4, 0x03, 0xe8, 0x01, 0x90, 137, 24];
        sei.extend_from_slice(&[0u8; 16]);
        sei.extend_from_slice(&10_000_000u32.to_be_bytes());
        sei.extend_from_slice(&1u32.to_be_bytes());
        sei.push(0x80);
        let mut pkt = (sei.len() as u32).to_be_bytes().to_vec();
        pkt.extend_from_slice(&sei);
        let mut r = reader(ffi::AV_CODEC_ID_HEVC);
        r.read_packet(&pkt);
        assert_eq!(r.bitstream.max_cll, Some(1000.0));
        assert_eq!(r.bitstream.mastering_max, Some(1000.0));
        assert_eq!(r.bitstream.peak(), 10.0);
    }

    #[test]
    fn peak_defaults_and_fallbacks() {
        assert_eq!(HdrMetadata::default().peak(), 10.0);
        let m = HdrMetadata {
            max_cll: Some(0.0),
            mastering_max: Some(4000.0),
        };
        assert_eq!(m.peak(), 40.0);
    }

    #[test]
    fn unescape_drops_emulation_prevention() {
        assert_eq!(unescape(&[0, 0, 3, 1, 0, 0, 3, 0]), vec![0, 0, 1, 0, 0, 0]);
    }

    fn assert_close(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) {
        for (ra, rb) in a.iter().zip(&b) {
            for (x, y) in ra.iter().zip(rb) {
                assert!((x - y).abs() < 1e-4, "{a:?} != {b:?}");
            }
        }
    }

    fn is_gpu_unsupported<T: std::fmt::Debug>(r: Result<T, anyhow::Error>) -> bool {
        r.expect_err("must be rejected")
            .is::<crate::decoder::GpuUnsupported>()
    }

    #[test]
    fn primaries_convert_to_bt709() {
        assert_eq!(primaries_to_bt709(ffi::AVCOL_PRI_BT709).unwrap(), None);
        // ITU-R BT.2087 and the P3-D65 -> BT.709 matrix.
        assert_close(
            primaries_to_bt709(ffi::AVCOL_PRI_BT2020).unwrap().unwrap(),
            [
                [1.660491, -0.587641, -0.072850],
                [-0.124550, 1.132900, -0.008349],
                [-0.018151, -0.100579, 1.118730],
            ],
        );
        assert_close(
            primaries_to_bt709(ffi::AVCOL_PRI_SMPTE432)
                .unwrap()
                .unwrap(),
            [
                [1.224940, -0.224940, 0.0],
                [-0.042057, 1.042057, 0.0],
                [-0.019638, -0.078636, 1.098274],
            ],
        );
        // Not D65: would need chromatic adaptation.
        assert!(is_gpu_unsupported(primaries_to_bt709(
            ffi::AVCOL_PRI_SMPTE431
        )));
        assert!(is_gpu_unsupported(primaries_to_bt709(
            ffi::AVCOL_PRI_BT470M
        )));
    }

    #[test]
    fn unsupported_matrices_and_transfers_are_rejected() {
        let new = |spc| StreamColor::new(spc, false, None);
        assert_eq!(new(ffi::AVCOL_SPC_UNSPECIFIED).unwrap().kr, 0.299);
        assert_eq!(new(ffi::AVCOL_SPC_FCC).unwrap().kb, 0.11);
        for spc in [
            ffi::AVCOL_SPC_BT2020_CL,
            ffi::AVCOL_SPC_YCGCO,
            ffi::AVCOL_SPC_ICTCP,
            ffi::AVCOL_SPC_RGB,
        ] {
            assert!(is_gpu_unsupported(new(spc)), "{spc}");
        }
        assert_eq!(
            Transfer::new(ffi::AVCOL_TRC_SMPTE2084).unwrap(),
            Transfer::Pq
        );
        assert!(is_gpu_unsupported(Transfer::new(ffi::AVCOL_TRC_LINEAR)));
    }

    const TB: ffi::AVRational = ffi::AVRational { num: 1, den: 1000 };
    const FPS8: ffi::AVRational = ffi::AVRational { num: 1, den: 8 };

    /// (slot, frame index) pairs `FpsSelect` gives frames (pts, duration).
    fn select(
        frames: &[(i64, i64)],
        tb: ffi::AVRational,
        out_tb: ffi::AVRational,
    ) -> Vec<(i64, usize)> {
        let mut fps = FpsSelect::new(out_tb);
        let mut out = Vec::new();
        for (i, &(pts, duration)) in frames.iter().enumerate() {
            out.extend(fps.push(pts, duration, tb).map(|k| (k, i.wrapping_sub(1))));
        }
        out.extend(fps.finish(tb).map(|k| (k, frames.len() - 1)));
        out
    }

    #[test]
    fn fps_select_slots() {
        // 24 fps -> 8 fps: every third frame, nearest rounding.
        let frames: Vec<_> = (0..12).map(|i| (i * 1000 / 24, 42)).collect();
        let slots = select(&frames, TB, FPS8);
        assert_eq!(slots, vec![(0, 1), (1, 4), (2, 7), (3, 10)]);
        // A gap repeats the frame before it; a start offset starts there.
        let slots = select(&[(250, 125), (375, 125), (875, 125)], TB, FPS8);
        assert_eq!(slots, vec![(2, 0), (3, 1), (4, 1), (5, 1), (6, 1), (7, 2)]);
        // No duration: the stream ends at the last frame's own pts, which
        // then fills no slot (buffersrc's EOF is pts + duration).
        let slots = select(&[(0, 0), (125, 0)], TB, FPS8);
        assert_eq!(slots, vec![(0, 0)]);
        let slots = select(&[(0, 0), (190, 0)], TB, FPS8);
        assert_eq!(slots, vec![(0, 0), (1, 0)]);
    }

    /// Display-order (pts, duration) of `path`'s video packets.
    /// Packet (pts, duration) in pts order, the time base, and the
    /// container's stated duration in seconds.
    fn packet_times(path: &std::path::Path) -> (Vec<(i64, i64)>, ffi::AVRational, f64) {
        let c = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
        let mut input = rsmpeg::avformat::AVFormatContextInput::open(&c).unwrap();
        let (index, _) = input
            .find_best_stream(ffi::AVMEDIA_TYPE_VIDEO)
            .unwrap()
            .unwrap();
        let tb = input.streams()[index].time_base;
        let mut times = Vec::new();
        while let Some(pkt) = input.read_packet().unwrap() {
            if pkt.stream_index as usize == index {
                times.push((pkt.pts, pkt.duration));
            }
        }
        times.sort();
        let duration = input.duration as f64 / f64::from(ffi::AV_TIME_BASE);
        (times, tb, duration)
    }

    /// `FpsSelect` picks the frames and slots FFmpeg's `fps` filter picks on
    /// the CPU path, for constant-rate, variable-rate and B-frame sources,
    /// down- and upsampling.
    #[test_case::test_case("N", &["-bf", "0"], 8.0; "cfr_down")]
    #[test_case::test_case("N", &["-bf", "2"], 50.0; "cfr_up_bframes")]
    #[test_case::test_case(crate::util::test_utils::JITTER_AND_GAPS, &["-bf", "0"], 8.0; "vfr_down")]
    #[test_case::test_case(crate::util::test_utils::JITTER_AND_GAPS, &["-bf", "2"], 24.0; "vfr_bframes")]
    fn fps_select_matches_ffmpeg_fps_filter(setpts: &str, extra: &[&str], fps: f64) {
        use crate::decoder::{decode_media, MediaDecodeRequest, MediaSource, VideoStreamRequest};
        let file =
            crate::util::test_utils::generate_vfr_video_file(".mkv", 64, 48, setpts, &[], extra)
                .unwrap();
        let decode = |frame_rate: Option<f64>| {
            let mut streams = decode_media(
                MediaDecodeRequest {
                    source: MediaSource::Uri(file.path().to_str().unwrap().into()),
                    start_time: None,
                    end_time: None,
                    video_stream: Some(VideoStreamRequest {
                        frame_rate,
                        ..Default::default()
                    }),
                    audio_streams: None,
                    max_output_bytes: None,
                },
                None,
            )
            .unwrap();
            let s = streams.remove(0);
            (s.data.unwrap(), s.frame_pts)
        };
        let (source, _) = decode(None);
        let (resampled, slot_times) = decode(Some(fps));
        let (times, tb, duration) = packet_times(file.path());
        // The CPU path sizes its output from the container duration, which
        // FFmpeg 7.1's Matroska muxer writes as the last pts (no final
        // duration), so its decodes can stop short of the stream's end.
        // Compare what it returned; anything missing must lie at that end.
        let n = source.size()[0] as usize;
        assert!(n <= times.len(), "{n} of {}", times.len());
        for &(pts, _) in &times[n..] {
            assert!(
                ts_seconds(pts, tb) + 1e-6 >= duration - 1.0 / 30.0,
                "frame at {pts} missing"
            );
        }
        let rate = unsafe { ffi::av_d2q(fps, 1_001_000) };
        let out_tb = ffi::AVRational {
            num: rate.den,
            den: rate.num,
        };
        let slots = select(&times, tb, out_tb);
        assert!(slot_times.len() <= slots.len(), "slot count");
        for &(k, _) in &slots[slot_times.len()..] {
            assert!(
                ts_seconds(k + 1, out_tb) > duration - 1e-6,
                "slot {k} missing before the container's end ({duration} s)"
            );
        }
        for (j, &(k, i)) in slots.iter().take(slot_times.len()).enumerate() {
            assert!(i < n, "slot {j} takes frame {i}, past the CPU's {n}");
            assert!(
                (ts_seconds(k, out_tb) - slot_times[j]).abs() < 1e-6,
                "slot {j}: {k} vs {}",
                slot_times[j]
            );
            assert!(
                resampled.get(j as i64).equal(&source.get(i as i64)),
                "slot {j} took a different frame than {i}"
            );
        }
    }
}

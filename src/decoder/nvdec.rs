//! Direct NVDEC decoding for the GPU pipeline.
//!
//! FFmpeg's `*_cuvid` decoders create an NVDEC decoder for every codec
//! context and destroy it when the context is freed (or flushed). Both are
//! slow, and destroying blocks other decodes: on GB300 a decode pays about
//! 220 ms for them (`cuvidDestroyDecoder` ~160 ms, `cuvidCreateDecoder`
//! ~40 ms, `cuvidGetDecoderCaps` 3 x 8 ms), as long as decoding a short clip.
//! Here decoders outlive decodes: idle ones wait in a process-wide pool and
//! the next decode of a compatible stream (on any thread) takes one,
//! reconfiguring it (`cuvidReconfigureDecoder`) when the coded size changes;
//! only the bitstream parser, which is cheap, is per decode.
//!
//! FFmpeg still demuxes. Packets go to NVDEC's parser (Annex B for
//! H.264/HEVC) with their pts, which the parser returns with each displayed
//! picture. Each displayed picture is mapped and copied, on the decoding
//! thread's side stream, into a compact NV12/P016 tensor for the pipeline.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::ffi::{c_int, c_short, c_uint, c_ulong, c_void};
use std::sync::{Mutex, OnceLock};

use anyhow::{anyhow, bail, Context};
use libloading::os::unix::{Library, RTLD_LAZY, RTLD_LOCAL};
use rsmpeg::avcodec::{AVBSFContextUninit, AVBitStreamFilter, AVCodecParameters, AVPacket};
use rsmpeg::error::RsmpegError;
use rsmpeg::ffi;
use tch::{Device, Kind, Tensor};

type CuResult = c_int;
type Handle = *mut c_void;

// cudaVideoCodec
const CODEC_H264: c_uint = 4;
const CODEC_HEVC: c_uint = 8;
const CODEC_VP9: c_uint = 10;
const CODEC_AV1: c_uint = 11;
// cudaVideoChromaFormat_420
const CHROMA_420: c_uint = 1;
// cudaVideoSurfaceFormat
const SURFACE_NV12: c_uint = 0;
const SURFACE_P016: c_uint = 1;
// cudaVideoCreateFlags: PreferCUVID (the dedicated decoder engine)
const CREATE_PREFER_CUVID: c_ulong = 0x04;
// CUvideopacketflags
const PKT_ENDOFSTREAM: c_ulong = 0x01;
const PKT_TIMESTAMP: c_ulong = 0x02;
const PKT_ENDOFPICTURE: c_ulong = 0x08;

/// Decode surfaces per decoder: at least the stream's minimum plus room for
/// pipelining (NVDEC's guidance), and no fewer than this so one decoder fits
/// most streams without being recreated.
const MIN_SURFACES: u32 = 20;
const EXTRA_SURFACES: u32 = 4;
/// Pictures the parser holds back before display, for decode/display overlap.
const DISPLAY_DELAY: c_uint = 2;
/// Decoders are created for at least this coded size, so smaller streams
/// reuse them through `cuvidReconfigureDecoder`.
const MIN_MAX_SIZE: (u32, u32) = (2048, 1152);
/// Idle decoders the process keeps (`AVTENSOR_NVDEC_IDLE_DECODERS`, default
/// 16): about one per concurrent decode.
fn max_idle() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("AVTENSOR_NVDEC_IDLE_DECODERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16)
    })
}

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct Rect16 {
    left: c_short,
    top: c_short,
    right: c_short,
    bottom: c_short,
}

/// `CUVIDDECODECREATEINFO`
#[repr(C)]
struct CreateInfo {
    width: c_ulong,
    height: c_ulong,
    num_decode_surfaces: c_ulong,
    codec: c_uint,
    chroma_format: c_uint,
    creation_flags: c_ulong,
    bit_depth_minus8: c_ulong,
    intra_decode_only: c_ulong,
    max_width: c_ulong,
    max_height: c_ulong,
    reserved1: c_ulong,
    display_area: Rect16,
    output_format: c_uint,
    deinterlace_mode: c_uint,
    target_width: c_ulong,
    target_height: c_ulong,
    num_output_surfaces: c_ulong,
    vid_lock: Handle,
    target_rect: Rect16,
    enable_histogram: c_ulong,
    reserved2: [c_ulong; 4],
}

/// `CUVIDRECONFIGUREDECODERINFO`
#[repr(C)]
struct ReconfigureInfo {
    width: c_uint,
    height: c_uint,
    target_width: c_uint,
    target_height: c_uint,
    num_decode_surfaces: c_uint,
    reserved1: [c_uint; 12],
    display_area: Rect16,
    target_rect: Rect16,
    reserved2: [c_uint; 11],
}

/// `CUVIDPROCPARAMS`
#[repr(C)]
struct ProcParams {
    progressive_frame: c_int,
    second_field: c_int,
    top_field_first: c_int,
    unpaired_field: c_int,
    reserved_flags: c_uint,
    reserved_zero: c_uint,
    raw_input_dptr: u64,
    raw_input_pitch: c_uint,
    raw_input_format: c_uint,
    raw_output_dptr: u64,
    raw_output_pitch: c_uint,
    reserved1: c_uint,
    output_stream: Handle,
    reserved: [c_uint; 46],
    histogram_dptr: *mut u64,
    reserved2: [Handle; 1],
}

/// `CUVIDDECODECAPS`
#[repr(C)]
#[derive(Clone, Copy)]
struct DecodeCaps {
    codec: c_uint,
    chroma_format: c_uint,
    bit_depth_minus8: c_uint,
    reserved1: [c_uint; 3],
    is_supported: u8,
    num_nvdecs: u8,
    output_format_mask: u16,
    max_width: c_uint,
    max_height: c_uint,
    max_mb_count: c_uint,
    min_width: u16,
    min_height: u16,
    is_histogram_supported: u8,
    counter_bit_depth: u8,
    max_histogram_bins: u16,
    reserved3: [c_uint; 10],
}

/// The leading fields of `CUVIDEOFORMAT` (read through the parser's
/// pointer; copies hold only these fields).
#[repr(C)]
#[derive(Clone, Copy)]
struct VideoFormat {
    codec: c_uint,
    frame_rate: [c_uint; 2],
    progressive_sequence: u8,
    bit_depth_luma_minus8: u8,
    bit_depth_chroma_minus8: u8,
    min_num_decode_surfaces: u8,
    coded_width: c_uint,
    coded_height: c_uint,
    display_area: [c_int; 4],
    chroma_format: c_uint,
}

/// `CUVIDPARSERPARAMS`
#[repr(C)]
struct ParserParams {
    codec: c_uint,
    max_num_decode_surfaces: c_uint,
    clock_rate: c_uint,
    error_threshold: c_uint,
    max_display_delay: c_uint,
    annexb_and_reserved: c_uint,
    reserved1: [c_uint; 4],
    user_data: *mut c_void,
    sequence_callback: Option<unsafe extern "C" fn(*mut c_void, *mut VideoFormat) -> c_int>,
    decode_picture: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int>,
    display_picture: Option<unsafe extern "C" fn(*mut c_void, *mut DisplayInfo) -> c_int>,
    get_operating_point: Handle,
    get_sei_msg: Handle,
    reserved2: [Handle; 5],
    ext_video_info: Handle,
}

/// `CUVIDSOURCEDATAPACKET`
#[repr(C)]
struct SourcePacket {
    flags: c_ulong,
    payload_size: c_ulong,
    payload: *const u8,
    timestamp: i64,
}

/// `CUVIDPARSERDISPINFO`
#[repr(C)]
#[derive(Clone, Copy)]
struct DisplayInfo {
    picture_index: c_int,
    progressive_frame: c_int,
    top_field_first: c_int,
    repeat_first_field: c_int,
    timestamp: i64,
}

/// The nvcuvid entry points, loaded once per process.
struct Api {
    _lib: Library,
    create_parser: unsafe extern "C" fn(*mut Handle, *mut ParserParams) -> CuResult,
    parse: unsafe extern "C" fn(Handle, *mut SourcePacket) -> CuResult,
    destroy_parser: unsafe extern "C" fn(Handle) -> CuResult,
    create_decoder: unsafe extern "C" fn(*mut Handle, *mut CreateInfo) -> CuResult,
    reconfigure_decoder: unsafe extern "C" fn(Handle, *mut ReconfigureInfo) -> CuResult,
    decode_picture: unsafe extern "C" fn(Handle, *mut c_void) -> CuResult,
    map_frame:
        unsafe extern "C" fn(Handle, c_int, *mut u64, *mut c_uint, *mut ProcParams) -> CuResult,
    unmap_frame: unsafe extern "C" fn(Handle, u64) -> CuResult,
    destroy_decoder: unsafe extern "C" fn(Handle) -> CuResult,
    get_caps: unsafe extern "C" fn(*mut DecodeCaps) -> CuResult,
}

// SAFETY: plain C function pointers into a library that is never unloaded.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

fn api() -> Result<&'static Api, anyhow::Error> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| {
        let lib = ["libnvcuvid.so.1", "libnvcuvid.so"]
            .iter()
            .find_map(|name| unsafe { Library::open(Some(name), RTLD_LAZY | RTLD_LOCAL).ok() })
            .ok_or_else(|| "could not load libnvcuvid (NVDEC)".to_owned())?;
        unsafe {
            macro_rules! sym {
                ($name:literal) => {
                    *lib.get($name)
                        .map_err(|e| format!("resolving {:?}: {e}", $name))?
                };
            }
            Ok(Api {
                create_parser: sym!(b"cuvidCreateVideoParser\0"),
                parse: sym!(b"cuvidParseVideoData\0"),
                destroy_parser: sym!(b"cuvidDestroyVideoParser\0"),
                create_decoder: sym!(b"cuvidCreateDecoder\0"),
                reconfigure_decoder: sym!(b"cuvidReconfigureDecoder\0"),
                decode_picture: sym!(b"cuvidDecodePicture\0"),
                map_frame: sym!(b"cuvidMapVideoFrame64\0"),
                unmap_frame: sym!(b"cuvidUnmapVideoFrame64\0"),
                destroy_decoder: sym!(b"cuvidDestroyDecoder\0"),
                get_caps: sym!(b"cuvidGetDecoderCaps\0"),
                _lib: lib,
            })
        }
    })
    .as_ref()
    .map_err(|e| anyhow!("{e}"))
}

fn check(rc: CuResult, what: &str) -> Result<(), anyhow::Error> {
    if rc != 0 {
        bail!("{what} failed: CUresult {rc}");
    }
    Ok(())
}

/// The NVDEC codec for an FFmpeg codec, when the pipeline decodes it
/// directly: 4:2:0 H.264, HEVC, VP9 and AV1 at 8 to 12 bits, unless
/// `AVTENSOR_DISABLE_DIRECT_NVDEC` is set (FFmpeg's `*_cuvid` decoders then).
pub(crate) fn supported(codec: ffi::AVCodecID, pix_fmt: i32) -> bool {
    let codec_ok = matches!(
        codec,
        ffi::AV_CODEC_ID_H264 | ffi::AV_CODEC_ID_HEVC | ffi::AV_CODEC_ID_VP9 | ffi::AV_CODEC_ID_AV1
    );
    let fmt_ok = [
        ffi::AV_PIX_FMT_YUV420P,
        ffi::AV_PIX_FMT_YUVJ420P,
        ffi::AV_PIX_FMT_YUV420P10LE,
        ffi::AV_PIX_FMT_YUV420P12LE,
    ]
    .contains(&pix_fmt);
    let disabled = std::env::var_os("AVTENSOR_DISABLE_DIRECT_NVDEC").is_some_and(|v| v != "0");
    codec_ok && fmt_ok && !disabled && api().is_ok()
}

/// Raises `GpuUnsupported` when this GPU's NVDEC can't decode the codec at
/// all, before anything is allocated for the decode. Bit depth and size are
/// checked per sequence when the decoder is created: the container's values
/// describe the stream's first sequence, which a seek window may not reach.
pub(crate) fn check_supported(device: i32, codec: ffi::AVCodecID) -> Result<(), anyhow::Error> {
    crate::decoder::cuda::make_primary_context_current(device)?;
    // 8-bit 4:2:0 is the least any NVDEC that has the codec decodes.
    let c = caps(device, nvdec_codec(codec)?, CHROMA_420, 0)?;
    if c.is_supported == 0 {
        crate::decoder::gpu_unsupported!("NVDEC on this GPU does not decode codec {codec}");
    }
    Ok(())
}

fn nvdec_codec(codec: ffi::AVCodecID) -> Result<c_uint, anyhow::Error> {
    Ok(match codec {
        ffi::AV_CODEC_ID_H264 => CODEC_H264,
        ffi::AV_CODEC_ID_HEVC => CODEC_HEVC,
        ffi::AV_CODEC_ID_VP9 => CODEC_VP9,
        ffi::AV_CODEC_ID_AV1 => CODEC_AV1,
        other => bail!("codec {other} is not decoded directly on NVDEC"),
    })
}

/// `cuvidGetDecoderCaps` for (device, codec, chroma, bit depth), once per
/// process. Needs `device`'s context current.
fn caps(
    device: i32,
    codec: c_uint,
    chroma: c_uint,
    bit_depth_minus8: c_uint,
) -> Result<DecodeCaps, anyhow::Error> {
    type CapsCache = Mutex<HashMap<(i32, c_uint, c_uint, c_uint), DecodeCaps>>;
    static CAPS: OnceLock<CapsCache> = OnceLock::new();
    let key = (device, codec, chroma, bit_depth_minus8);
    let cache = CAPS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(c) = cache
        .lock()
        .map_err(|_| anyhow!("caps cache poisoned"))?
        .get(&key)
    {
        return Ok(*c);
    }
    // SAFETY: an all-zero CUVIDDECODECAPS is valid input.
    let mut c: DecodeCaps = unsafe { std::mem::zeroed() };
    c.codec = codec;
    c.chroma_format = chroma;
    c.bit_depth_minus8 = bit_depth_minus8;
    check(unsafe { (api()?.get_caps)(&mut c) }, "cuvidGetDecoderCaps")?;
    cache
        .lock()
        .map_err(|_| anyhow!("caps cache poisoned"))?
        .insert(key, c);
    Ok(c)
}

/// An NVDEC decoder and the stream shape it is configured for.
struct Decoder {
    handle: Handle,
    device: i32,
    codec: c_uint,
    chroma: c_uint,
    bit_depth_minus8: c_uint,
    surfaces: u32,
    max_size: (u32, u32),
    coded: (u32, u32),
    display_area: Rect16,
}

impl Decoder {
    fn create(device: i32, f: &VideoFormat, display_area: Rect16) -> Result<Self, anyhow::Error> {
        let bd = c_uint::from(f.bit_depth_luma_minus8);
        let c = caps(device, f.codec, f.chroma_format, bd)?;
        if c.is_supported == 0 {
            crate::decoder::gpu_unsupported!(
                "NVDEC on this GPU does not decode this stream (codec {}, chroma {}, {} bits)",
                f.codec,
                f.chroma_format,
                bd + 8
            );
        }
        if f.coded_width > c.max_width || f.coded_height > c.max_height {
            crate::decoder::gpu_unsupported!(
                "{}x{} exceeds NVDEC's {}x{} limit",
                f.coded_width,
                f.coded_height,
                c.max_width,
                c.max_height
            );
        }
        let max_size = (
            f.coded_width.max(MIN_MAX_SIZE.0.min(c.max_width)),
            f.coded_height.max(MIN_MAX_SIZE.1.min(c.max_height)),
        );
        let surfaces = (u32::from(f.min_num_decode_surfaces) + EXTRA_SURFACES).max(MIN_SURFACES);
        let (tw, th) = target_size(display_area);
        let mut info = CreateInfo {
            width: f.coded_width as c_ulong,
            height: f.coded_height as c_ulong,
            num_decode_surfaces: surfaces as c_ulong,
            codec: f.codec,
            chroma_format: f.chroma_format,
            creation_flags: CREATE_PREFER_CUVID,
            bit_depth_minus8: bd as c_ulong,
            intra_decode_only: 0,
            max_width: max_size.0 as c_ulong,
            max_height: max_size.1 as c_ulong,
            reserved1: 0,
            display_area,
            output_format: if bd > 0 { SURFACE_P016 } else { SURFACE_NV12 },
            deinterlace_mode: 0,
            target_width: tw as c_ulong,
            target_height: th as c_ulong,
            num_output_surfaces: 2,
            vid_lock: std::ptr::null_mut(),
            target_rect: Rect16::default(),
            enable_histogram: 0,
            reserved2: [0; 4],
        };
        let mut handle: Handle = std::ptr::null_mut();
        check(
            unsafe { (api()?.create_decoder)(&mut handle, &mut info) },
            "cuvidCreateDecoder",
        )?;
        Ok(Self {
            handle,
            device,
            codec: f.codec,
            chroma: f.chroma_format,
            bit_depth_minus8: bd,
            surfaces,
            max_size,
            coded: (f.coded_width, f.coded_height),
            display_area,
        })
    }

    /// Whether this decoder can take the stream (directly or reconfigured).
    fn fits(&self, device: i32, f: &VideoFormat) -> bool {
        self.device == device
            && self.codec == f.codec
            && self.chroma == f.chroma_format
            && self.bit_depth_minus8 == c_uint::from(f.bit_depth_luma_minus8)
            && u32::from(f.min_num_decode_surfaces) <= self.surfaces
            && f.coded_width <= self.max_size.0
            && f.coded_height <= self.max_size.1
    }

    /// Configures the decoder for the stream's coded size and display area.
    fn configure(&mut self, f: &VideoFormat, display_area: Rect16) -> Result<(), anyhow::Error> {
        if self.coded == (f.coded_width, f.coded_height) && self.display_area == display_area {
            return Ok(());
        }
        let (tw, th) = target_size(display_area);
        let mut info = ReconfigureInfo {
            width: f.coded_width,
            height: f.coded_height,
            target_width: tw,
            target_height: th,
            num_decode_surfaces: self.surfaces,
            reserved1: [0; 12],
            display_area,
            target_rect: Rect16::default(),
            reserved2: [0; 11],
        };
        check(
            unsafe { (api()?.reconfigure_decoder)(self.handle, &mut info) },
            "cuvidReconfigureDecoder",
        )?;
        self.coded = (f.coded_width, f.coded_height);
        self.display_area = display_area;
        Ok(())
    }

    fn output_size(&self) -> (u32, u32) {
        target_size(self.display_area)
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        if let Ok(api) = api() {
            let _ = crate::decoder::cuda::make_primary_context_current(self.device);
            // SAFETY: the handle came from cuvidCreateDecoder and is dropped once.
            unsafe { (api.destroy_decoder)(self.handle) };
        }
    }
}

/// Output size of a display area, rounded down to even dimensions (the
/// area is extended to even first where the coded size allows).
fn target_size(a: Rect16) -> (u32, u32) {
    let w = (i32::from(a.right) - i32::from(a.left)).max(2) as u32 & !1;
    let h = (i32::from(a.bottom) - i32::from(a.top)).max(2) as u32 & !1;
    (w, h)
}

// SAFETY: a decoder handle is usable from any thread with its context
// current; each decoder is used by one decode at a time.
unsafe impl Send for Decoder {}

/// Idle decoders, most recently used last. A static, so never dropped:
/// destroying decoders while the process exits can block in the driver.
static IDLE: Mutex<Vec<Decoder>> = Mutex::new(Vec::new());

fn take_idle(device: i32, f: &VideoFormat) -> Option<Decoder> {
    let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
    let i = idle.iter().rposition(|d| d.fits(device, f))?;
    Some(idle.remove(i))
}

/// Returns a decoder to the pool; the least recently used one past the
/// limit is destroyed on a background thread (destroying takes ~150 ms).
fn put_idle(decoder: Decoder) {
    let evicted = {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        idle.push(decoder);
        (idle.len() > max_idle()).then(|| idle.remove(0))
    };
    if let Some(d) = evicted {
        destroy_in_background(d);
    }
}

fn destroy_in_background(decoder: Decoder) {
    let spawned = std::thread::Builder::new()
        .name("avtensor-nvdec-destroy".into())
        .spawn(move || drop(decoder));
    if let Err(e) = spawned {
        log::warn!("could not destroy an NVDEC decoder in the background: {e}");
    }
}

/// Parser callback state; lives in a `Box` the parser points at.
struct ParseState {
    device: i32,
    decoder: Option<Decoder>,
    /// The stream's display size, before rounding up to even for NVDEC.
    display: (u32, u32),
    displayed: Vec<DisplayInfo>,
    error: Option<anyhow::Error>,
}

impl ParseState {
    fn sequence(&mut self, f: &VideoFormat) -> Result<u32, anyhow::Error> {
        // VP9 and AV1 can code odd sizes. Decode into an even surface (blocks
        // are at least 4x4, so the extra column / row is decoded picture), so
        // the display area below can widen to even instead of NVDEC scaling.
        let mut f = *f;
        f.coded_width += f.coded_width % 2;
        f.coded_height += f.coded_height % 2;
        let f = &f;
        if f.chroma_format != CHROMA_420 {
            crate::decoder::gpu_unsupported!(
                "NVDEC direct decoding needs 4:2:0 chroma, got format {}",
                f.chroma_format
            );
        }
        let clamp = |v: c_int| v.clamp(0, i32::from(c_short::MAX)) as c_short;
        let mut area = Rect16 {
            left: clamp(f.display_area[0]),
            top: clamp(f.display_area[1]),
            right: clamp(f.display_area[2]),
            bottom: clamp(f.display_area[3]),
        };
        self.display = (
            (i32::from(area.right) - i32::from(area.left)).max(0) as u32,
            (i32::from(area.bottom) - i32::from(area.top)).max(0) as u32,
        );
        // NVDEC outputs even sizes: take one more decoded column / row, which
        // the even coded size always has, and let the pipeline crop it,
        // rather than have NVDEC's scaler squeeze an odd size.
        if self.display.0 % 2 == 1 && u32::try_from(area.right).is_ok_and(|r| r < f.coded_width) {
            area.right += 1;
        }
        if self.display.1 % 2 == 1 && u32::try_from(area.bottom).is_ok_and(|b| b < f.coded_height) {
            area.bottom += 1;
        }
        let changes = self.decoder.as_ref().is_some_and(|d| {
            !d.fits(self.device, f)
                || d.coded != (f.coded_width, f.coded_height)
                || d.display_area != area
        });
        if changes && !self.displayed.is_empty() {
            // Pictures the parser flushed before this sequence are mapped
            // after the parse, from the decoder they were decoded on.
            crate::decoder::gpu_unsupported!(
                "the stream's format changed mid-stream with pictures still to be output"
            );
        }
        if self
            .decoder
            .as_ref()
            .is_some_and(|d| !d.fits(self.device, f))
        {
            // A new stream shape this decoder can't take: back to the pool.
            put_idle(self.decoder.take().expect("checked above"));
        }
        if self.decoder.is_none() {
            self.decoder = Some(match take_idle(self.device, f) {
                Some(d) => d,
                None => Decoder::create(self.device, f, area)?,
            });
        }
        let decoder = self.decoder.as_mut().expect("set above");
        decoder.configure(f, area)?;
        Ok(decoder.surfaces)
    }
}

unsafe extern "C" fn on_sequence(user: *mut c_void, format: *mut VideoFormat) -> c_int {
    let state = &mut *(user as *mut ParseState);
    match state.sequence(&*format) {
        Ok(surfaces) => surfaces as c_int,
        Err(e) => {
            state.error.get_or_insert(e);
            0
        }
    }
}

unsafe extern "C" fn on_decode(user: *mut c_void, pic: *mut c_void) -> c_int {
    let state = &mut *(user as *mut ParseState);
    let Some(decoder) = state.decoder.as_ref() else {
        state
            .error
            .get_or_insert(anyhow!("NVDEC picture before its sequence header"));
        return 0;
    };
    match api().and_then(|api| {
        check(
            (api.decode_picture)(decoder.handle, pic),
            "cuvidDecodePicture",
        )
    }) {
        Ok(()) => 1,
        Err(e) => {
            state.error.get_or_insert(e);
            0
        }
    }
}

unsafe extern "C" fn on_display(user: *mut c_void, info: *mut DisplayInfo) -> c_int {
    let state = &mut *(user as *mut ParseState);
    if !info.is_null() {
        state.displayed.push(*info);
    }
    1
}

/// A decoded picture: compact `[H * 3 / 2, W * bytes]` NV12/P016 rows on the
/// GPU, with its pts and duration (stream time base; 0 when unknown).
pub(crate) struct Picture {
    pub nv12: Tensor,
    /// Width and height of the picture within `nv12`, whose size is rounded
    /// up to even.
    pub size: (i64, i64),
    pub bits: i64,
    pub pts: i64,
    pub duration: i64,
}

/// One decode's NVDEC session: the parser, the decoder it configures and the
/// packet conversion feeding it.
pub(crate) struct Session {
    parser: Handle,
    state: Box<ParseState>,
    bsf: Option<rsmpeg::avcodec::AVBSFContext>,
    /// Bytes put before the first packet (AV1's `av1C` config OBUs).
    prefix: Option<Vec<u8>>,
    durations: HashMap<i64, i64>,
    /// Timestamps of packets the demuxer marked `AV_PKT_FLAG_DISCARD` (mp4
    /// edit-list pre-roll): decoded as references, never output, as
    /// FFmpeg's software decoders drop them.
    discard: HashSet<i64>,
    /// For packets without a pts, their dts (the parser's timestamp): such
    /// pictures take the smallest dts not yet used, so in display order they
    /// carry the dts sequence, as `best_effort_timestamp` gives them.
    dts_pending: BinaryHeap<Reverse<i64>>,
    dts_stamped: HashSet<i64>,
    /// VP9 and AV1: packet times in decode order. Each packet (a VP9
    /// superframe, an AV1 temporal unit) shows exactly one frame and shown
    /// frames are never reordered, so displayed pictures take these in turn.
    /// NVDEC's own stamps go wrong around hidden alt-ref frames (a VP9
    /// superframe's shown frame takes the previous packet's time until the
    /// alt-ref is shown).
    packet_order: Option<VecDeque<i64>>,
    /// Decode-order time of the next packet, for streams with neither pts
    /// nor dts (raw Annex B): the previous packet's time plus its duration.
    next_dts: Option<i64>,
    /// This thread's side stream: torch id and CUDA handle.
    stream_id: i64,
    stream: *mut c_void,
    bits: i64,
    ended: bool,
    /// Whether a decode call failed: the decoder is then destroyed, not
    /// returned to the pool, as it may hold pictures in an unknown state.
    failed: bool,
}

impl Session {
    pub(crate) fn new(
        device: i32,
        codecpar: &AVCodecParameters,
        bits: i32,
    ) -> Result<Self, anyhow::Error> {
        let api = api()?;
        crate::decoder::cuda::make_primary_context_current(device)?;
        let codec = nvdec_codec(codecpar.codec_id)?;
        let extradata = if codecpar.extradata.is_null() || codecpar.extradata_size <= 0 {
            &[][..]
        } else {
            // SAFETY: extradata holds extradata_size bytes.
            unsafe {
                std::slice::from_raw_parts(codecpar.extradata, codecpar.extradata_size as usize)
            }
        };
        // Length-prefixed (avcC/hvcC, first byte 1) H.264/HEVC becomes Annex B.
        let bsf = match codecpar.codec_id {
            ffi::AV_CODEC_ID_H264 | ffi::AV_CODEC_ID_HEVC if extradata.first() == Some(&1) => {
                let name = if codecpar.codec_id == ffi::AV_CODEC_ID_H264 {
                    c"h264_mp4toannexb"
                } else {
                    c"hevc_mp4toannexb"
                };
                let filter = AVBitStreamFilter::find_by_name(name)
                    .with_context(|| format!("FFmpeg has no {name:?} bitstream filter"))?;
                let mut ctx = AVBSFContextUninit::new(&filter);
                ctx.set_par_in(codecpar);
                Some(
                    ctx.init()
                        .context("initialising the Annex B bitstream filter")?,
                )
            }
            _ => None,
        };
        let prefix = (codecpar.codec_id == ffi::AV_CODEC_ID_AV1 && extradata.len() > 4)
            .then(|| extradata[4..].to_vec());
        let mut state = Box::new(ParseState {
            device,
            decoder: None,
            displayed: Vec::new(),
            display: (0, 0),
            error: None,
        });
        let mut params = ParserParams {
            codec,
            max_num_decode_surfaces: MIN_SURFACES,
            clock_rate: 0,
            // Decode damaged pictures (concealed) rather than skip them, as
            // FFmpeg's software decoders output them: a skipped picture
            // would leave no frame for its timestamp.
            error_threshold: 100,
            max_display_delay: DISPLAY_DELAY,
            annexb_and_reserved: 0,
            reserved1: [0; 4],
            user_data: &mut *state as *mut ParseState as *mut c_void,
            sequence_callback: Some(on_sequence),
            decode_picture: Some(on_decode),
            display_picture: Some(on_display),
            get_operating_point: std::ptr::null_mut(),
            get_sei_msg: std::ptr::null_mut(),
            reserved2: [std::ptr::null_mut(); 5],
            ext_video_info: std::ptr::null_mut(),
        };
        // Before the parser: nothing frees the parser until `Self` exists.
        let (stream_id, stream) = crate::alloc::side_stream(device as i8)?;
        let mut parser: Handle = std::ptr::null_mut();
        check(
            unsafe { (api.create_parser)(&mut parser, &mut params) },
            "cuvidCreateVideoParser",
        )?;
        Ok(Self {
            parser,
            state,
            bsf,
            prefix,
            durations: HashMap::new(),
            discard: HashSet::new(),
            dts_pending: BinaryHeap::new(),
            dts_stamped: HashSet::new(),
            next_dts: None,
            packet_order: matches!(
                codecpar.codec_id,
                ffi::AV_CODEC_ID_VP9 | ffi::AV_CODEC_ID_AV1
            )
            .then(VecDeque::new),
            stream_id,
            stream,
            bits: i64::from(bits.max(8)),
            ended: false,
            failed: false,
        })
    }

    /// Feeds a packet (`None` ends the stream) and returns the pictures it
    /// completes, in display order. Runs GPU work on the current stream,
    /// which must be this thread's side stream.
    pub(crate) fn decode(
        &mut self,
        packet: Option<&AVPacket>,
    ) -> Result<Vec<Picture>, anyhow::Error> {
        let decoded = self.decode_inner(packet);
        self.failed |= decoded.is_err();
        decoded
    }

    fn decode_inner(&mut self, packet: Option<&AVPacket>) -> Result<Vec<Picture>, anyhow::Error> {
        crate::decoder::cuda::make_primary_context_current(self.state.device)?;
        match packet {
            Some(pkt) => {
                // An empty packet shows no frame (see `parse_packet`), so it
                // takes no timing state.
                let ts = if pkt.size > 0 && !pkt.data.is_null() {
                    self.time_packet(pkt)?
                } else {
                    pkt.pts
                };
                match self.bsf.as_mut() {
                    Some(bsf) => {
                        // The filter takes ownership of a reference to the packet.
                        let mut input = AVPacket::new();
                        // SAFETY: both pointers come from live, owned AVPackets;
                        // `input` is freshly allocated and blank, as
                        // av_packet_ref requires, and frees its reference on drop.
                        let rc = unsafe { ffi::av_packet_ref(input.as_mut_ptr(), pkt.as_ptr()) };
                        if rc < 0 {
                            bail!("av_packet_ref failed: {rc}");
                        }
                        bsf.send_packet(Some(&mut input))
                            .context("converting a packet to Annex B")?;
                        let mut converted = Vec::new();
                        loop {
                            let mut out = AVPacket::new();
                            match bsf.receive_packet(&mut out) {
                                Ok(()) => converted.push(out),
                                Err(RsmpegError::BitstreamDrainError)
                                | Err(RsmpegError::BitstreamFlushedError) => break,
                                Err(e) => return Err(e).context("converting a packet to Annex B"),
                            }
                        }
                        for out in &converted {
                            self.parse_packet(out, ts)?;
                        }
                    }
                    None => self.parse_packet(pkt, ts)?,
                }
            }
            None => self.end_stream()?,
        }
        let pictures = self.map_displayed()?;
        if self.ended {
            self.check_all_timed()?;
        }
        Ok(pictures)
    }

    /// Ends a decode that stops before the end of the stream (its output is
    /// full), so that a VP9/AV1 picture/packet mismatch still raises: the
    /// pictures still in the display delay are decoded and dropped, not
    /// copied. A no-op for other codecs, which are not timed by packet order.
    pub(crate) fn end_early(&mut self) -> Result<(), anyhow::Error> {
        if self.packet_order.is_none() || self.ended {
            return Ok(());
        }
        let ended = self.end_early_inner();
        self.failed |= ended.is_err();
        ended
    }

    fn end_early_inner(&mut self) -> Result<(), anyhow::Error> {
        crate::decoder::cuda::make_primary_context_current(self.state.device)?;
        self.end_stream()?;
        let shown = std::mem::take(&mut self.state.displayed).len();
        if let Some(order) = self.packet_order.as_mut() {
            if shown > order.len() {
                crate::decoder::gpu_unsupported!(
                    "NVDEC output more pictures than the stream has packets"
                );
            }
            order.drain(..shown);
        }
        self.check_all_timed()
    }

    fn end_stream(&mut self) -> Result<(), anyhow::Error> {
        if self.ended {
            return Ok(());
        }
        self.ended = true;
        let mut eos = SourcePacket {
            flags: PKT_ENDOFSTREAM,
            payload_size: 0,
            payload: std::ptr::null(),
            timestamp: 0,
        };
        self.parse(&mut eos)
    }

    /// After the end of the stream, every packet must have shown a picture.
    fn check_all_timed(&self) -> Result<(), anyhow::Error> {
        if let Some(left) = self
            .packet_order
            .as_ref()
            .map(VecDeque::len)
            .filter(|&n| n > 0)
        {
            // Fewer pictures than packets: the frames could not be timed.
            crate::decoder::gpu_unsupported!(
                "NVDEC output {left} fewer pictures than the stream has packets"
            );
        }
        Ok(())
    }

    /// Records a non-empty packet's timing and returns the time its picture
    /// is stamped with.
    fn time_packet(&mut self, pkt: &AVPacket) -> Result<i64, anyhow::Error> {
        let dts = if pkt.dts != ffi::AV_NOPTS_VALUE {
            Some(pkt.dts)
        } else if pkt.duration > 0 {
            // Raw Annex B: libavformat leaves both unset, so count
            // decode-order time from the durations.
            Some(self.next_dts.unwrap_or(0))
        } else {
            None
        };
        if let Some(dts) = dts {
            self.next_dts = Some(dts + pkt.duration.max(0));
        }
        let ts = if pkt.pts != ffi::AV_NOPTS_VALUE {
            pkt.pts
        } else if let Some(dts) = dts {
            // Displayed pictures take the smallest pending decode time, so
            // they come out in order.
            self.dts_pending.push(Reverse(dts));
            self.dts_stamped.insert(dts);
            dts
        } else {
            crate::decoder::gpu_unsupported!("a packet has no pts, dts or duration");
        };
        if let Some(order) = self.packet_order.as_mut() {
            order.push_back(ts);
        }
        if pkt.duration > 0 {
            self.durations.insert(ts, pkt.duration);
        }
        if pkt.flags & ffi::AV_PKT_FLAG_DISCARD as i32 != 0 {
            self.discard.insert(ts);
        }
        Ok(ts)
    }

    fn parse_packet(&mut self, pkt: &AVPacket, pts: i64) -> Result<(), anyhow::Error> {
        let size = match usize::try_from(pkt.size) {
            Ok(size) if size > 0 && !pkt.data.is_null() => size,
            _ => return Ok(()),
        };
        // SAFETY: `data` is non-null and FFmpeg guarantees a packet's buffer
        // holds `size` bytes; the slice is only used while `pkt` is borrowed.
        let data = unsafe { std::slice::from_raw_parts(pkt.data, size) };
        let joined;
        let payload = match self.prefix.take() {
            Some(mut prefix) => {
                prefix.extend_from_slice(data);
                joined = prefix;
                &joined[..]
            }
            None => data,
        };
        let mut sp = SourcePacket {
            flags: PKT_TIMESTAMP | PKT_ENDOFPICTURE,
            payload_size: payload.len() as c_ulong,
            payload: payload.as_ptr(),
            timestamp: pts,
        };
        self.parse(&mut sp)
    }

    fn parse(&mut self, packet: &mut SourcePacket) -> Result<(), anyhow::Error> {
        let rc = unsafe { (api()?.parse)(self.parser, packet) };
        if let Some(e) = self.state.error.take() {
            return Err(e);
        }
        check(rc, "cuvidParseVideoData")
    }

    /// Maps each displayed picture and copies it into a compact tensor.
    fn map_displayed(&mut self) -> Result<Vec<Picture>, anyhow::Error> {
        let displayed = std::mem::take(&mut self.state.displayed);
        if displayed.is_empty() {
            return Ok(Vec::new());
        }
        let decoder = self
            .state
            .decoder
            .as_ref()
            .context("NVDEC displayed a picture without a decoder")?;
        let api = api()?;
        let (w, h) = decoder.output_size();
        let (w, h) = (i64::from(w), i64::from(h));
        let p016 = decoder.bit_depth_minus8 > 0;
        let wb = if p016 { w * 2 } else { w };
        let device = Device::Cuda(decoder.device as usize);
        let mut pictures = Vec::with_capacity(displayed.len());
        for info in displayed {
            let stamped = match self.packet_order.as_mut() {
                Some(order) => match order.pop_front() {
                    Some(ts) => ts,
                    // More pictures than packets: the frames can't be timed.
                    None => crate::decoder::gpu_unsupported!(
                        "NVDEC output more pictures than the stream has packets"
                    ),
                },
                None => info.timestamp,
            };
            let mut timestamp = stamped;
            if self.dts_stamped.remove(&timestamp) {
                if let Some(Reverse(dts)) = self.dts_pending.pop() {
                    timestamp = dts;
                }
            }
            if self.discard.remove(&stamped) {
                self.durations.remove(&stamped);
                continue;
            }
            // SAFETY: an all-zero CUVIDPROCPARAMS is valid; the fields set
            // below describe the picture.
            let mut proc: ProcParams = unsafe { std::mem::zeroed() };
            proc.progressive_frame = info.progressive_frame;
            proc.top_field_first = info.top_field_first;
            proc.unpaired_field = c_int::from(info.repeat_first_field < 0);
            proc.output_stream = self.stream;
            let (mut ptr, mut pitch) = (0u64, 0 as c_uint);
            check(
                unsafe {
                    (api.map_frame)(
                        decoder.handle,
                        info.picture_index,
                        &mut ptr,
                        &mut pitch,
                        &mut proc,
                    )
                },
                "cuvidMapVideoFrame",
            )?;
            let copied = (|| -> Result<Tensor, anyhow::Error> {
                let nv12 = Tensor::f_empty([h * 3 / 2, wb], (Kind::Uint8, device))?;
                let pitch = i64::from(pitch);
                // The chroma plane starts after the luma rows, at the
                // even-rounded surface height; checked, as `ptr` and `pitch`
                // come from the driver.
                anyhow::ensure!(
                    ptr != 0 && h > 0 && wb > 0 && wb <= pitch,
                    "cuvidMapVideoFrame returned an unusable surface \
                     (pitch {pitch} for {wb}-byte rows)"
                );
                let uv_ptr = pitch
                    .checked_mul((h + 1) & !1)
                    .and_then(|offset| u64::try_from(offset).ok())
                    .and_then(|offset| ptr.checked_add(offset))
                    .ok_or_else(|| anyhow::anyhow!("NVDEC surface offset overflows"))?;
                // SAFETY: the mapped surface holds `h` luma rows then, from
                // `uv_ptr`, `h / 2` chroma rows, each `pitch` bytes of which
                // the views read the first `wb <= pitch` (checked above); the
                // views are read only by the copies queued here, on the
                // stream the surface was mapped on, which is synchronised
                // before the surface is unmapped.
                unsafe {
                    let y = Tensor::f_from_blob(
                        ptr as *const u8,
                        &[h, wb],
                        &[pitch, 1],
                        Kind::Uint8,
                        device,
                    )?;
                    let uv = Tensor::f_from_blob(
                        uv_ptr as *const u8,
                        &[h / 2, wb],
                        &[pitch, 1],
                        Kind::Uint8,
                        device,
                    )?;
                    nv12.f_narrow(0, 0, h)?.f_copy_(&y)?;
                    nv12.f_narrow(0, h, h / 2)?.f_copy_(&uv)?;
                }
                Ok(nv12)
            })();
            // The surface returns to NVDEC on unmap: wait for the copies.
            let synced = crate::alloc::synchronize_stream(decoder.device as i8, self.stream_id);
            let unmapped = check(
                unsafe { (api.unmap_frame)(decoder.handle, ptr) },
                "cuvidUnmapVideoFrame",
            );
            let nv12 = copied?;
            synced?;
            unmapped?;
            let (dw, dh) = self.state.display;
            pictures.push(Picture {
                nv12,
                size: (i64::from(dw).min(w), i64::from(dh).min(h)),
                bits: if p016 { self.bits.max(10) } else { 8 },
                pts: timestamp,
                duration: self.durations.remove(&stamped).unwrap_or(0),
            });
        }
        Ok(pictures)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if let Ok(api) = api() {
            // SAFETY: the parser came from cuvidCreateVideoParser.
            unsafe { (api.destroy_parser)(self.parser) };
        }
        if let Some(decoder) = self.state.decoder.take() {
            if self.failed {
                destroy_in_background(decoder);
            } else {
                put_idle(decoder);
            }
        }
    }
}

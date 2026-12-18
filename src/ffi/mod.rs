use log::LevelFilter;
/// Python interface for the avtensor crate.
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
mod tensor;
use anyhow::Context;
use pyo3_log::Logger;
use rsmpeg::ffi::{self, av_log_set_level};
pub use tensor::PyTensor;

use crate::decoder::{self, decode_media, interpolate_rgb_pair, DecodedStream, Frame};

pyo3::create_exception!(avtensor, MissingStreamError, PyValueError);
pyo3::create_exception!(avtensor, DecoderUnavailableError, PyValueError);
pyo3::create_exception!(avtensor, OutputLimitExceededError, PyValueError);
pyo3::create_exception!(avtensor, ResizeRequestError, PyValueError);
pyo3::create_exception!(avtensor, GpuUnsupportedError, PyValueError);

fn request_error(error: anyhow::Error) -> PyErr {
    let message = format!("Failed to convert request: {error:?}");
    if error
        .chain()
        .any(|cause| cause.is::<decoder::ResizeRequestError>())
    {
        ResizeRequestError::new_err(message)
    } else {
        PyValueError::new_err(message)
    }
}

#[derive(Debug, PartialEq)]
enum MediaErrorKind {
    MissingStream,
    DecoderUnavailable,
    OutputLimitExceeded,
    GpuUnsupported,
}

fn media_error_kind(error: &anyhow::Error) -> Option<MediaErrorKind> {
    use decoder::StreamSelectionError;

    // Follow both anyhow context and source links from other error wrappers.
    for cause in error.chain() {
        if cause.is::<decoder::OutputLimitExceeded>() {
            return Some(MediaErrorKind::OutputLimitExceeded);
        }
        if cause.is::<decoder::GpuUnsupported>() {
            return Some(MediaErrorKind::GpuUnsupported);
        }
        match cause.downcast_ref::<StreamSelectionError>() {
            Some(StreamSelectionError::MissingStream(_)) => {
                return Some(MediaErrorKind::MissingStream)
            }
            Some(StreamSelectionError::DecoderUnavailable { .. }) => {
                return Some(MediaErrorKind::DecoderUnavailable);
            }
            None => {}
        }
        // Automatic stream selection can return a native decoder-not-found code.
        // Other FFmpeg errors stay unclassified.
        if cause
            .downcast_ref::<rsmpeg::error::RsmpegError>()
            .is_some_and(|error| error.raw_error() == Some(ffi::AVERROR_DECODER_NOT_FOUND))
        {
            return Some(MediaErrorKind::DecoderUnavailable);
        }
    }
    None
}

fn media_error(operation: &str, error: anyhow::Error) -> PyErr {
    // Keep existing text and ValueError catch compatibility. Only the known
    // stream-selection and output-limit failures gain specific exception types.
    let message = format!("Failed to {operation} media: {error:?}");
    match media_error_kind(&error) {
        Some(MediaErrorKind::MissingStream) => MissingStreamError::new_err(message),
        Some(MediaErrorKind::DecoderUnavailable) => DecoderUnavailableError::new_err(message),
        Some(MediaErrorKind::OutputLimitExceeded) => OutputLimitExceededError::new_err(message),
        Some(MediaErrorKind::GpuUnsupported) => GpuUnsupportedError::new_err(message),
        None => PyValueError::new_err(message),
    }
}

/// Different stream types that can be decoded.
#[pyclass(eq, eq_int)]
#[derive(Debug, PartialEq, Clone, Copy)]
pub enum StreamType {
    /// Video stream type
    Video,
    /// Audio stream type
    Audio, // TODO: Data / caption streams
}

impl From<decoder::StreamType> for StreamType {
    fn from(stream_type: decoder::StreamType) -> Self {
        match stream_type {
            decoder::StreamType::Video => StreamType::Video,
            decoder::StreamType::Audio => StreamType::Audio,
        }
    }
}

/// A request to decode a video stream.
#[pyclass(eq)]
#[derive(Debug, Clone, PartialEq)]
pub struct VideoStreamRequest {
    /// The index of the video stream in the media file.
    ///
    /// If the index is not provided this will default to the first video stream in the media file.
    #[pyo3(get, set)]
    index: Option<usize>,
    /// The desired width of the video frames to decode.
    ///
    /// If None is provided then the width of the frames returned will correspond to the original width.
    #[pyo3(get, set)]
    width: Option<u32>,
    /// The desired height of the video frames to decode.
    ///
    /// If None is provided then the height of the frames returned will correspond to the orginal height.
    #[pyo3(get, set)]
    height: Option<u32>,
    /// The desired frame rate of the video stream to decode, this will cause video frames to be subsampled, or duplicated depending
    /// on the frame rate of the original video stream.
    ///
    /// If the frame rate is not provided this will default to the frame rate of the video stream.
    #[pyo3(get, set)]
    fps: Option<f64>,
    /// The number of FFmpeg threads to use for decoding.
    ///
    /// Defaults to 1, which is the right choice when many decodes run
    /// concurrently (e.g. a threaded data loader). Set to 0 to let FFmpeg
    /// pick automatically, which is faster for a single decode.
    #[pyo3(get, set)]
    number_of_threads: Option<usize>,
    /// Decode on GPU hardware (NVDEC via FFmpeg's `*_cuvid` decoders).
    ///
    /// Fails if the FFmpeg build has no hardware decoder for the stream's
    /// codec or no GPU is available.
    #[pyo3(get, set)]
    hardware_acceleration: Option<bool>,
    /// Dimension order of the returned video tensor: "NCHW" (the default,
    /// `[T, C, H, W]`, a non-contiguous view) or "NHWC" (`[T, H, W, C]`,
    /// contiguous — frames are decoded in this layout, so no permute is
    /// applied).
    #[pyo3(get, set)]
    dimension_order: Option<String>,
    /// Decode on the GPU: "cuda" (ordinal 0) or "cuda:N". See `device` in
    /// `avtensor.pyi` for what the GPU path supports; streams it can't
    /// decode raise `GpuUnsupportedError`.
    #[pyo3(get, set)]
    device: Option<String>,
    /// Where the frames end up when `device` is set: "cpu" (host memory,
    /// copied back chunk by chunk as frames are converted) or the default,
    /// the decode device ("cuda" or "cuda:N" naming the same ordinal).
    #[pyo3(get, set)]
    output_device: Option<String>,
    /// With `output_device="cpu"`: return pinned (page-locked) memory, for an
    /// asynchronous copy to a GPU in the same process. Off by default: pinned
    /// memory comes from torch's caching host allocator, which holds about
    /// twice the output and keeps it after the tensor is freed.
    #[pyo3(get, set)]
    pin_memory: Option<bool>,
    /// Element type of the decoded video tensor: "uint8" (the default) or
    /// "float32". With "float32", frames are converted to 16-bit RGB by
    /// FFmpeg and returned as float32 in [0, 1], preserving the full depth
    /// of 10/12-bit sources instead of quantizing them to 8 bits.
    #[pyo3(get, set)]
    dtype: Option<String>,
    /// HDR handling for PQ/HLG or wide-gamut sources: "tonemap" (the
    /// default) tone maps to an SDR BT.709 preview; "raw" preserves the
    /// source's code values — YUV→RGB uses the tagged matrix/range only
    /// and the transfer function is left untouched. Use "raw" whenever the
    /// consumer needs the actual HDR signal (training on PQ masters,
    /// colorimetric measurement); the tone-mapped default is display-
    /// oriented and substantially alters both luminance and chroma.
    #[pyo3(get, set)]
    hdr_mode: Option<String>,
    /// YUV->RGB conversion: "fast" (libswscale's default path) or
    /// "accurate" (zimg: exact float output, round-to-nearest uint8).
    /// Defaults to "fast" for uint8 (bit-identical to earlier releases) and
    /// "accurate" for float32 ("fast" with a warning when FFmpeg lacks
    /// zscale/libzimg). Not supported with device="cuda". swscale's fast
    /// path biases uint8 output low by ~0.5-1.4 code values per channel on
    /// 4:2:0 sources and scales float32 output by 255/256 (white decodes to
    /// 0.99615).
    #[pyo3(get, set)]
    color_conversion: Option<String>,
    /// Resampling kernel for `width`/`height` resizes; unset is bicubic.
    /// libswscale kernels: "nearest", "fast_bilinear", "bilinear",
    /// "bicubic", "bicublin", "experimental", "area", "gauss", "sinc",
    /// "lanczos", "spline". zimg kernels: "nearest", "bilinear", "bicubic",
    /// "lanczos", "spline16", "spline36". The resize runs in zimg with
    /// color_conversion="accurate" and in libswscale with "fast"; a kernel
    /// that library lacks is an error. "accurate" with fps_conversion="blend"
    /// or "motion", and float32 output without color_conversion, accept only
    /// "nearest", "bilinear", "bicubic" and "lanczos": the library there
    /// depends on the source or the FFmpeg build. Ignored when neither
    /// `width` nor `height` is set. An error with device="cuda" (NVDEC's
    /// scaler resizes there), even without them; with
    /// hardware_acceleration=True the whole resize runs on the CPU.
    #[pyo3(get, set)]
    resize_filter: Option<String>,
    /// Kernel parameters; see `ResizeParams`. Need `resize_filter`; an
    /// error for a kernel that does not read them.
    #[pyo3(get, set)]
    resize_params: Option<ResizeParams>,
    /// How `fps` resampling builds each output frame: "nearest" (the
    /// default) keeps the nearest source frame, dropping or repeating
    /// whole frames; "blend" cross-fades the two neighbouring frames;
    /// "motion" interpolates along estimated block motion (the model of
    /// FFmpeg's `minterpolate`). Nearest gives uneven frame spacing for
    /// non-integer ratios (e.g. 30 -> 24 fps); blend and motion keep it
    /// even. Motion costs about 1.2-1.6x nearest's decode time.
    #[pyo3(get, set)]
    fps_conversion: Option<String>,
    /// Scene-cut handling for `fps_conversion="blend"`/`"motion"`:
    /// "detect" (the default) finds hard cuts and takes the nearer source
    /// frame for output frames that fall between the two shots, instead of
    /// mixing them; "off" interpolates across cuts. Frame count and
    /// timestamps are the same either way.
    #[pyo3(get, set)]
    scene_cuts: Option<String>,
    /// Apply the stream's display-matrix rotation, as the ffmpeg CLI's
    /// `-autorotate` does (90°/270° swap the output width and height; other
    /// angles rotate within the coded size). `width`/`height` refer to the
    /// rotated frame. Defaults to False: frames are returned as coded, and
    /// the rotation is reported by `probe_asset`. Only the stream-level
    /// display matrix is applied: orientation carried per frame (JPEG EXIF
    /// Orientation, H.264/HEVC display-orientation SEI) is not, unlike the
    /// CLI.
    #[pyo3(get, set)]
    autorotate: Option<bool>,
    /// How frames are mapped onto the output frame rate: "filter" (the
    /// default) resamples with FFmpeg's `fps` filter when `fps` is set and
    /// otherwise returns every decoded frame; "cli" returns the ffmpeg CLI's
    /// constant-frame-rate output at the stream's guessed frame rate
    /// (`ffmpeg -i <input> -f rawvideo -`), duplicating and dropping frames
    /// by their timestamps as the CLI does, after its timestamp-discontinuity
    /// correction for MPEG-TS/PS/HLS. "cli" requires `fps` unset and decodes
    /// whole files (no `start_time`/`end_time`); `device` and
    /// `hardware_acceleration=True` are not supported. Unlike the CLI it
    /// autorotates only with `autorotate=True`, and `plan_asset` is an
    /// estimate rather than an upper bound for it.
    #[pyo3(get, set)]
    fps_mode: Option<String>,
}

impl VideoStreamRequest {
    /// Whether the caller asked for NHWC output; errors on any value other
    /// than "NCHW"/"NHWC".
    fn wants_nhwc(&self) -> Result<bool, anyhow::Error> {
        match self.dimension_order.as_deref() {
            None | Some("NCHW") => Ok(false),
            Some("NHWC") => Ok(true),
            Some(other) => Err(anyhow::anyhow!(
                "dimension_order must be \"NCHW\" or \"NHWC\", got {other:?}"
            )),
        }
    }
}

#[pymethods]
impl VideoStreamRequest {
    #[new]
    #[pyo3(signature = (*, index=None, width=None, height=None, fps=None, number_of_threads=None, hardware_acceleration=None, dimension_order=None, device=None, output_device=None, pin_memory=None, dtype=None, hdr_mode=None, color_conversion=None, resize_filter=None, resize_params=None, fps_conversion=None, scene_cuts=None, autorotate=None, fps_mode=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn py_new(
        index: Option<usize>,
        width: Option<u32>,
        height: Option<u32>,
        fps: Option<f64>,
        number_of_threads: Option<usize>,
        hardware_acceleration: Option<bool>,
        dimension_order: Option<String>,
        device: Option<String>,
        output_device: Option<String>,
        pin_memory: Option<bool>,
        dtype: Option<String>,
        hdr_mode: Option<String>,
        color_conversion: Option<String>,
        resize_filter: Option<String>,
        resize_params: Option<ResizeParams>,
        fps_conversion: Option<String>,
        scene_cuts: Option<String>,
        autorotate: Option<bool>,
        fps_mode: Option<String>,
    ) -> Self {
        VideoStreamRequest {
            index,
            width,
            height,
            fps,
            number_of_threads,
            hardware_acceleration,
            dimension_order,
            device,
            output_device,
            pin_memory,
            dtype,
            hdr_mode,
            color_conversion,
            resize_filter,
            resize_params,
            fps_conversion,
            scene_cuts,
            autorotate,
            fps_mode,
        }
    }
}

/// The ordinal of "cuda" (0) or "cuda:N".
fn cuda_ordinal(device: &str) -> Option<i32> {
    match device {
        "cuda" => Some(0),
        s => s.strip_prefix("cuda:")?.parse().ok(),
    }
}

impl VideoStreamRequest {
    /// Parses `device` into a CUDA ordinal.
    fn device_ordinal(&self) -> Result<Option<i32>, anyhow::Error> {
        self.device
            .as_deref()
            .map(|s| {
                cuda_ordinal(s).ok_or_else(|| {
                    anyhow::anyhow!("device must be \"cuda\" or \"cuda:N\", got {s:?}")
                })
            })
            .transpose()
    }

    /// Parses `output_device`: true for "cpu"; the decode device (or unset)
    /// keeps the frames on the GPU.
    fn output_cpu(&self) -> Result<bool, anyhow::Error> {
        match self.output_device.as_deref() {
            None => Ok(false),
            Some("cpu") => {
                if self.device.is_none() {
                    return Err(anyhow::anyhow!("output_device needs device"));
                }
                Ok(true)
            }
            Some(s) if cuda_ordinal(s).is_some() && cuda_ordinal(s) == self.device_ordinal()? => {
                Ok(false)
            }
            Some(s) => Err(anyhow::anyhow!(
                "output_device must be \"cpu\" or the decode device, got {s:?}"
            )),
        }
    }

    /// Validates `pin_memory`, which only applies to host output.
    fn pin_memory_parsed(&self) -> Result<bool, anyhow::Error> {
        let pin = self.pin_memory.unwrap_or(false);
        if pin && !self.output_cpu()? {
            return Err(anyhow::anyhow!("pin_memory needs output_device=\"cpu\""));
        }
        Ok(pin)
    }

    /// Parses `dtype` into the decoder enum.
    fn dtype_parsed(&self) -> Result<decoder::OutputDtype, anyhow::Error> {
        match self.dtype.as_deref() {
            None | Some("uint8") => Ok(decoder::OutputDtype::Uint8),
            Some("float32") => Ok(decoder::OutputDtype::Float32),
            Some(other) => Err(anyhow::anyhow!(
                "dtype must be \"uint8\" or \"float32\", got {other:?}"
            )),
        }
    }

    fn to_decoder_request(&self) -> Result<decoder::VideoStreamRequest, anyhow::Error> {
        let request = decoder::VideoStreamRequest {
            index: self.index,
            width: self.width,
            height: self.height,
            frame_rate: self.fps,
            number_of_threads: self.number_of_threads,
            hardware_acceleration: self.hardware_acceleration,
            device: self.device_ordinal()?,
            output_cpu: self.output_cpu()?,
            pin_memory: self.pin_memory_parsed()?,
            dtype: self.dtype_parsed()?,
            hdr_mode: decoder::HdrMode::try_from(self.hdr_mode.as_deref())?,
            color_conversion: self
                .color_conversion
                .as_deref()
                .map(decoder::ColorConversion::try_from)
                .transpose()?,
            resize_filter: self
                .resize_filter
                .as_deref()
                .map(decoder::ResizeFilter::try_from)
                .transpose()?,
            resize_params: self.resize_params.map(Into::into),
            fps_conversion: decoder::FpsConversion::try_from(self.fps_conversion.as_deref())?,
            scene_cuts: decoder::SceneCuts::try_from(self.scene_cuts.as_deref())?,
            autorotate: self.autorotate.unwrap_or(false),
            fps_mode: match self.fps_mode.as_deref() {
                None | Some("filter") => decoder::FpsMode::Filter,
                Some("cli") => decoder::FpsMode::Cli,
                Some(other) => {
                    return Err(anyhow::anyhow!(
                        "fps_mode must be \"filter\" or \"cli\", got {other:?}"
                    ))
                }
            },
        };
        request.check_resize()?;
        Ok(request)
    }
}

/// Kernel parameters for `VideoStreamRequest.resize_filter`. `a` is B for
/// "bicubic"/"bicublin" (default 0, in [-2, 2]), the taps for "lanczos"
/// (default 3, in [1, 32]), the sharpness for "gauss" (default 3, in
/// (0, 100]) or the exponent for "experimental" (default 1, in (0, 100]).
/// `b` is C for "bicubic"/"bicublin" (default 0.6 in libswscale, 0.5 in
/// zimg, in [-2, 2]); other kernels take no `b`. Immutable: assign a new
/// `ResizeParams` to change one.
#[pyclass(frozen, eq, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResizeParams {
    #[pyo3(get)]
    a: f64,
    #[pyo3(get)]
    b: Option<f64>,
}

#[pymethods]
impl ResizeParams {
    #[new]
    #[pyo3(signature = (a, b=None))]
    pub fn py_new(a: f64, b: Option<f64>) -> Self {
        ResizeParams { a, b }
    }

    fn __repr__(&self) -> String {
        match self.b {
            Some(b) => format!("ResizeParams(a={:?}, b={b:?})", self.a),
            None => format!("ResizeParams(a={:?})", self.a),
        }
    }
}

impl From<ResizeParams> for decoder::ResizeParams {
    fn from(value: ResizeParams) -> Self {
        decoder::ResizeParams {
            a: value.a,
            b: value.b,
        }
    }
}

#[pyclass(eq)]
#[derive(Debug, Clone, PartialEq)]
pub struct LoudnessNormalization {
    /// Integrated loudness target. Range is -70.0 - -5.0. Default value is -24.0.
    #[pyo3(get, set)]
    integrated_loudness_target: Option<f32>,
    /// loudness range target. Range is 1.0 - 50.0. Default value is 7.0.
    #[pyo3(get, set)]
    loudness_range_target: Option<f32>,
    /// true peak level. Default value is -2.0.
    #[pyo3(get, set)]
    true_peak_level_target: Option<f32>,
    /// Measured integrated loudness of the input audio. Range is -99.0 - +0.0.
    #[pyo3(get, set)]
    measured_integrated_loudness: Option<f32>,
    /// Measured loudness range of input file. Range is 0.0 - 99.0.
    #[pyo3(get, set)]
    measured_loudness_range: Option<f32>,
    /// Measured true peak level of input file. Range is -99.0 - +99.0
    #[pyo3(get, set)]
    measured_true_peak_level: Option<f32>,
    /// Measured threshold of input file. Range is -99.0 - +0.
    #[pyo3(get, set)]
    measured_threshold: Option<f32>,
    /// Offset gain to apply to input audio. Gain is applied before the true-peak limiter. Range is -99.0 - +99.0. Default is +0.0.
    #[pyo3(get, set)]
    offset_gain: Option<f32>,
    /// Normalize by linearly scaling the source audio. measured_integrated_loudness, measured_loudness_range, measured_true_peak_level, and measured_threshold must all be specified. `loudness_range_target` shouldn’t be lower than source LRA and the change in integrated loudness shouldn’t result in a true peak which exceeds the target TP. If any of these conditions aren’t met, normalization mode will revert to dynamic. Options are true or false. Default is true.
    #[pyo3(get, set)]
    linear: Option<bool>,
    /// Treat mono input files as "dual-mono". If a mono file is intended for playback on a stereo system, its EBU R128 measurement will be perceptually incorrect. If set to true, this option will compensate for this effect. Multi-channel input files are not affected by this option. Options are true or false. Default is false.
    #[pyo3(get, set)]
    dual_mono: Option<bool>,
}

#[pymethods]
impl LoudnessNormalization {
    #[new]
    #[pyo3(signature = (*, integrated_loudness_target=None, loudness_range_target=None, true_peak_level_target=None, measured_integrated_loudness=None, measured_loudness_range=None, measured_true_peak_level=None, measured_threshold=None, offset_gain=None, linear=None, dual_mono=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn py_new(
        integrated_loudness_target: Option<f32>,
        loudness_range_target: Option<f32>,
        true_peak_level_target: Option<f32>,
        measured_integrated_loudness: Option<f32>,
        measured_loudness_range: Option<f32>,
        measured_true_peak_level: Option<f32>,
        measured_threshold: Option<f32>,
        offset_gain: Option<f32>,
        linear: Option<bool>,
        dual_mono: Option<bool>,
    ) -> Self {
        LoudnessNormalization {
            integrated_loudness_target,
            loudness_range_target,
            true_peak_level_target,
            measured_integrated_loudness,
            measured_loudness_range,
            measured_true_peak_level,
            measured_threshold,
            offset_gain,
            linear,
            dual_mono,
        }
    }
}

impl From<LoudnessNormalization> for decoder::LoudnessNormalization {
    fn from(value: LoudnessNormalization) -> Self {
        decoder::LoudnessNormalization {
            integrated_loudness_target: value.integrated_loudness_target,
            loudness_range_target: value.loudness_range_target,
            true_peak_level_target: value.true_peak_level_target,
            measured_integrated_loudness: value.measured_integrated_loudness,
            measured_loudness_range: value.measured_loudness_range,
            measured_true_peak_level: value.measured_true_peak_level,
            measured_threshold: value.measured_threshold,
            offset_gain: value.offset_gain,
            linear: value.linear,
            dual_mono: value.dual_mono,
        }
    }
}

/// A request to decode an audio stream.
///
/// Nested request objects are held by reference: mutating
/// `request.loudness_normalization` after assignment is observed by
/// `decode_asset`.
#[pyclass(eq)]
#[derive(Debug)]
pub struct AudioStreamRequest {
    /// The index of the audio stream in the media file.
    ///
    /// If the index is not provided this will default to the first audio stream in the media file.
    #[pyo3(get, set)]
    index: Option<usize>,
    /// The sample rate of the audio stream to decode. If this is different than the original sample rate of the audio stream, then the audio will be resampled.
    #[pyo3(get, set)]
    sample_rate: Option<u32>,
    /// Loudness normalization configuration.
    #[pyo3(get, set)]
    loudness_normalization: Option<Py<LoudnessNormalization>>,
}

impl PartialEq for AudioStreamRequest {
    fn eq(&self, other: &Self) -> bool {
        if self.index != other.index || self.sample_rate != other.sample_rate {
            return false;
        }
        match (&self.loudness_normalization, &other.loudness_normalization) {
            (None, None) => true,
            (Some(l), Some(r)) => Python::attach(|py| *l.borrow(py) == *r.borrow(py)),
            _ => false,
        }
    }
}

#[pymethods]
impl AudioStreamRequest {
    #[new]
    #[pyo3(signature = (*, index=None, sample_rate=None, loudness_normalization=None))]
    pub fn py_new(
        index: Option<usize>,
        sample_rate: Option<u32>,
        loudness_normalization: Option<Py<LoudnessNormalization>>,
    ) -> Self {
        AudioStreamRequest {
            index,
            sample_rate,
            loudness_normalization,
        }
    }
}

impl AudioStreamRequest {
    fn to_decoder_request(&self, py: Python<'_>) -> decoder::AudioStreamRequest {
        decoder::AudioStreamRequest {
            index: self.index,
            sample_rate: self.sample_rate,
            loudness_normalization: self
                .loudness_normalization
                .as_ref()
                .map(|ln| ln.borrow(py).clone().into()),
        }
    }
}

#[derive(FromPyObject, IntoPyObject, Clone)]
pub enum MediaInput {
    /// Input is a URI to a media file.
    Uri(String),
    /// Input is raw bytes of media data
    Bytes(Vec<u8>), // N.b. this conversion requires copying the input when calling from Python -> Rust, we can't borrow without holding the GIL.
}

/// A request to decode media from a given input URI.
///
/// The stream request objects are held by reference: mutating
/// `request.video_stream` or an element of `request.audio_streams` after
/// assignment is observed by `decode_asset`.
#[pyclass]
pub struct MediaDecodeRequest {
    /// The URI of the media to decode.
    #[pyo3(get)]
    input: MediaInput,
    /// The start time in the presentation timeline to start yielding decoded frames/samples from, in seconds.
    #[pyo3(get, set)]
    start_time: Option<f64>,
    /// The end time in the presentation timeline to stop yielding decoded frames/samples from, in seconds.
    #[pyo3(get, set)]
    end_time: Option<f64>,
    /// The video stream to decode (if any).
    #[pyo3(get, set)]
    video_stream: Option<Py<VideoStreamRequest>>,
    /// The audio streams to decode (if any).
    #[pyo3(get, set)]
    audio_streams: Option<Vec<Py<AudioStreamRequest>>>,
    /// Largest output tensor, in bytes, each stream may allocate (`0` refuses
    /// every non-empty stream). Defaults to `AVTENSOR_MAX_OUTPUT_TENSOR_BYTES`
    /// when set, else 16 GiB.
    #[pyo3(get, set)]
    max_output_bytes: Option<u64>,
}

#[pymethods]
impl MediaDecodeRequest {
    #[new]
    #[pyo3(signature = (input, *, start_time=None, end_time=None, video_stream=None, audio_streams=None, max_output_bytes=None))]
    pub fn py_new(
        input: MediaInput,
        start_time: Option<f64>,
        end_time: Option<f64>,
        video_stream: Option<Py<VideoStreamRequest>>,
        audio_streams: Option<Vec<Py<AudioStreamRequest>>>,
        max_output_bytes: Option<u64>,
    ) -> Self {
        MediaDecodeRequest {
            input,
            start_time,
            end_time,
            video_stream,
            audio_streams,
            max_output_bytes,
        }
    }
}

impl MediaDecodeRequest {
    /// Snapshots the request into plain Rust structs.
    ///
    /// `decode_asset` calls this under the GIL before decoding starts, so an
    /// in-flight decode can never observe Python-side mutation — the nested
    /// request objects being held by reference (for natural Python attribute
    /// semantics) does not weaken that guarantee.
    fn to_decoder_request(
        &self,
        py: Python<'_>,
    ) -> Result<decoder::MediaDecodeRequest, anyhow::Error> {
        let source = match &self.input {
            MediaInput::Uri(uri) => decoder::MediaSource::Uri(uri.clone()),
            MediaInput::Bytes(bytes) => decoder::MediaSource::Bytes(bytes.clone()),
        };

        Ok(decoder::MediaDecodeRequest {
            source,
            start_time: self.start_time,
            end_time: self.end_time,
            video_stream: self
                .video_stream
                .as_ref()
                .map(|v| v.borrow(py).to_decoder_request())
                .transpose()?,
            audio_streams: self.audio_streams.as_ref().map(|streams| {
                streams
                    .iter()
                    .map(|s| s.borrow(py).to_decoder_request(py))
                    .collect()
            }),
            max_output_bytes: self.max_output_bytes,
        })
    }
}

/// Explicit configuration for avtensor's S3 client.
///
/// Fields set here are authoritative — the environment is not consulted for
/// them; unset fields fall back to the standard AWS environment. Requests
/// with distinct configs get distinct cached clients, so one process can
/// read from several S3-compatible stores (with different endpoints and
/// credentials) at the same time.
// No Debug/__repr__: `secret_access_key`/`session_token` must not leak into
// logs or tracebacks.
#[pyclass(eq)]
#[derive(Clone, PartialEq)]
pub struct S3Config {
    /// Endpoint URL of the store.
    #[pyo3(get, set)]
    endpoint_url: Option<String>,
    /// Signing region.
    #[pyo3(get, set)]
    region: Option<String>,
    /// Static credentials; must be set together with `secret_access_key`.
    #[pyo3(get, set)]
    access_key_id: Option<String>,
    #[pyo3(get, set)]
    secret_access_key: Option<String>,
    /// Session token accompanying the static credentials.
    #[pyo3(get, set)]
    session_token: Option<String>,
    /// Credentials mode: "default" (the standard provider chain),
    /// "container" (container credentials exclusively), or "profile" (a named
    /// profile whose `credential_process` mints credentials). Mutually
    /// exclusive with static credentials.
    #[pyo3(get, set)]
    credentials: Option<String>,
    /// Profile name, required when `credentials="profile"`. The profile
    /// supplies credentials only; `region` and `endpoint_url` come from this
    /// config, not the profile.
    #[pyo3(get, set)]
    profile: Option<String>,
    /// Config file to read the profile from; when unset the standard AWS
    /// locations are used. Requires `credentials="profile"` (setting it in
    /// another mode is an error).
    #[pyo3(get, set)]
    profile_config_file: Option<String>,
    /// Use path-style addressing (required by MinIO and some other stores).
    #[pyo3(get, set)]
    force_path_style: Option<bool>,
}

#[pymethods]
impl S3Config {
    #[new]
    #[pyo3(signature = (*, endpoint_url=None, region=None, access_key_id=None, secret_access_key=None, session_token=None, credentials=None, profile=None, profile_config_file=None, force_path_style=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn py_new(
        endpoint_url: Option<String>,
        region: Option<String>,
        access_key_id: Option<String>,
        secret_access_key: Option<String>,
        session_token: Option<String>,
        credentials: Option<String>,
        profile: Option<String>,
        profile_config_file: Option<String>,
        force_path_style: Option<bool>,
    ) -> Self {
        S3Config {
            endpoint_url,
            region,
            access_key_id,
            secret_access_key,
            session_token,
            credentials,
            profile,
            profile_config_file,
            force_path_style,
        }
    }
}

impl S3Config {
    /// Snapshots the config into the decoder-facing struct.
    fn to_decoder_config(&self) -> crate::util::s3::S3Config {
        crate::util::s3::S3Config {
            endpoint_url: self.endpoint_url.clone(),
            region: self.region.clone(),
            access_key_id: self.access_key_id.clone(),
            secret_access_key: self.secret_access_key.clone(),
            session_token: self.session_token.clone(),
            credentials: self.credentials.clone(),
            profile: self.profile.clone(),
            profile_config_file: self.profile_config_file.clone(),
            force_path_style: self.force_path_style,
        }
    }
}

/// Metadata for an audio stream.
#[derive(IntoPyObject, Debug, Clone)]
pub struct AudioStreamMetadata {
    /// The index of the audio stream in the media container.
    index: usize,
    /// The sample rate of the audio stream.
    sample_rate: usize,
    /// The number of audio channels.
    channels: usize,
    /// FFmpeg codec name, e.g. "aac" or "opus".
    codec_name: String,
    /// Stream duration in seconds, falling back to the container's.
    duration_s: Option<f64>,
    /// "stream", "container" or "none".
    duration_source: &'static str,
}

/// Metadata for a video stream.
#[derive(IntoPyObject, Debug, Clone)]
pub struct VideoStreamMetadata {
    /// The index of the video stream in the media container.
    index: usize,
    /// The coded width of the video stream in pixels (the output height
    /// when `autorotate` turns the frame by 90°/270°).
    width: usize,
    /// The coded height of the video stream in pixels (the output width
    /// when `autorotate` turns the frame by 90°/270°).
    height: usize,
    /// FFmpeg's `av_guess_frame_rate` starts with the base rate (`r_frame_rate`).
    /// It may use the stream average if the base rate is unusually high,
    /// or the codec's rate for codecs that support interlaced video.
    fps: f64,
    /// FFmpeg's `avg_frame_rate` in frames per second, if available.
    average_fps: Option<f64>,
    /// FFmpeg codec name, e.g. "h264" or "vp9".
    codec_name: String,
    /// Stream duration in seconds, falling back to the container's.
    duration_s: Option<f64>,
    /// "stream", "container" or "none".
    duration_source: &'static str,
    /// Frame count from the container header, if it stores one.
    nb_frames: Option<i64>,
    /// Stream display-matrix rotation in degrees (counterclockwise,
    /// ffprobe's `rotation`); applied only with `autorotate`. `None` when
    /// the orientation is carried per frame (JPEG EXIF, H.264/HEVC SEI).
    rotation: Option<f64>,
    /// Sample aspect ratio `(num, den)`, `(0, 1)` when unknown; not applied
    /// by the decoder.
    sample_aspect_ratio: (i32, i32),
}

#[derive(IntoPyObject, Debug, Clone)]
pub struct MediaMetadata {
    /// Demuxer name(s), e.g. "mov,mp4,m4a,3gp,3g2,mj2" or "matroska,webm".
    format_name: String,
    /// Container duration in seconds.
    duration_s: Option<f64>,
    /// The video streams in the media container.
    video_streams: Vec<VideoStreamMetadata>,
    /// The audio streams in the media container.
    audio_streams: Vec<AudioStreamMetadata>,
}

fn duration_source_name(source: decoder::DurationSource) -> &'static str {
    match source {
        decoder::DurationSource::Stream => "stream",
        decoder::DurationSource::Container => "container",
        decoder::DurationSource::None => "none",
    }
}

/// The output buffer `decode_asset` would allocate for one stream.
#[derive(IntoPyObject)]
pub enum PlannedStream {
    Video {
        stream_type: StreamType,
        stream_index: usize,
        /// Shape of the returned tensor if every planned frame decodes; the
        /// decoded tensor is trimmed to what was decoded, so this is an
        /// upper bound, except with `fps_mode="cli"`, whose output grows
        /// past it when the CLI emits more frames (a file with no stored
        /// duration plans 1). In the requested `dimension_order`.
        shape: Vec<i64>,
        dtype: &'static str,
        fps: f64,
        duration_s: Option<f64>,
        duration_source: &'static str,
    },
    Audio {
        stream_type: StreamType,
        stream_index: usize,
        /// `[channels, samples]`; an upper bound like the video shape.
        shape: Vec<i64>,
        dtype: &'static str,
        sample_rate: usize,
        duration_s: Option<f64>,
        duration_source: &'static str,
    },
}

impl PlannedStream {
    /// Maps a storage-order plan to the layout `decode_asset` returns (see
    /// [`DecodeResult::from_stream`]).
    fn from_plan(plan: decoder::StreamPlan, nhwc: bool) -> Self {
        let stream_type = plan.stream_type().into();
        let duration_source = duration_source_name(plan.duration_source);
        match plan.metadata {
            decoder::StreamMetadata::Video { frame_rate } => {
                // Storage is [T, H, W, 3] for uint8 and [T, 3, H, W] for float32.
                let s = &plan.shape;
                let channels_first = plan.dtype == decoder::OutputDtype::Float32;
                let (t, h, w) = if channels_first {
                    (s[0], s[2], s[3])
                } else {
                    (s[0], s[1], s[2])
                };
                let shape = if nhwc {
                    vec![t, h, w, 3]
                } else {
                    vec![t, 3, h, w]
                };
                PlannedStream::Video {
                    stream_type,
                    stream_index: plan.stream_index,
                    shape,
                    dtype: if channels_first { "float32" } else { "uint8" },
                    fps: frame_rate,
                    duration_s: plan.duration_seconds,
                    duration_source,
                }
            }
            decoder::StreamMetadata::Audio { sample_rate } => PlannedStream::Audio {
                stream_type,
                stream_index: plan.stream_index,
                shape: plan.shape,
                dtype: "float32",
                sample_rate: sample_rate as usize,
                duration_s: plan.duration_seconds,
                duration_source,
            },
        }
    }
}

/// Output of a decoding operation
#[derive(IntoPyObject)]
pub enum DecodeResult {
    Video {
        /// The decoded data.
        data: PyTensor,
        /// The type of the stream that was decoded.
        stream_type: StreamType,
        /// The index of the stream that was decoded.
        stream_index: usize,
        /// The frame rate
        fps: f64,
        /// Presentation timestamp (seconds) of each frame in `data`, as a
        /// float64 Tensor of shape [T].
        pts: PyTensor,
    },
    Audio {
        /// The decoded data.
        data: PyTensor,
        /// The type of the stream that was decoded.
        stream_type: StreamType,
        /// The index of the stream that was decoded.
        stream_index: usize,
        /// The sample rate
        sample_rate: usize,
        /// Presentation timestamp (seconds) of the first sample of `data`,
        /// on the clock of the video's `pts`; `None` when no sample was
        /// decoded. Sample `i` is at `start_time + i / sample_rate`.
        start_time: Option<f64>,
    },
}

impl DecodeResult {
    /// Converts a decoded stream into the Python-facing result. uint8 video
    /// is decoded in `[T, H, W, C]` layout (NHWC contiguous, NCHW a view);
    /// float32 video is decoded planar, `[T, C, H, W]` (NCHW contiguous,
    /// NHWC a view). The permutes below make `dimension_order` hold either
    /// way.
    fn from_stream(stream: DecodedStream, nhwc: bool) -> Result<Self, anyhow::Error> {
        let stream_type = stream.stream_type().into();
        Ok(match stream {
            DecodedStream {
                src_stream_index: stream_index,
                metadata: decoder::StreamMetadata::Video { frame_rate },
                data,
                decoded_frames,
                frame_pts,
                start_time: _,
            } => DecodeResult::Video {
                data: PyTensor(
                    data.map(|d| {
                        let channels_first = d.kind() == tch::Kind::Float;
                        match (channels_first, nhwc) {
                            (true, false) | (false, true) => Ok(d),
                            (true, true) => d
                                .f_permute([0, 2, 3, 1])
                                .context("Failed to permute video tensor"), // [T, C, H, W] -> [T, H, W, C]
                            (false, false) => d
                                .f_permute([0, 3, 1, 2])
                                .context("Failed to permute video tensor"), // [T, H, W, C] -> [T, C, H, W]
                        }
                    })
                    .unwrap_or_else(|| {
                        // Video Frames are captured in [T, C, H, W] format, concat along the the time dimension.
                        let data = decoded_frames
                            .into_iter()
                            .map(|frame| match frame {
                                Frame::Video { data, .. } => Ok(data),
                                Frame::Audio { .. } => {
                                    Err(anyhow::anyhow!("Expected video frame, got audio frame"))
                                }
                            })
                            .collect::<Result<Vec<_>, _>>()?;

                        tch::Tensor::f_cat(&data, 0)
                            .context("Failed to stack video frames into Tensor")
                    })?,
                ),
                stream_type,
                stream_index,
                fps: frame_rate,
                pts: PyTensor(tch::Tensor::from_slice(&frame_pts)),
            },
            DecodedStream {
                src_stream_index: stream_index,
                metadata: decoder::StreamMetadata::Audio { sample_rate },
                data,
                decoded_frames,
                frame_pts: _,
                start_time,
            } => DecodeResult::Audio {
                data: PyTensor(data.map(Ok).unwrap_or_else(|| {
                    // Audio Frames are captured in [C, T] format, concat along the temporal dimension.
                    let data = decoded_frames
                        .into_iter()
                        .map(|frame| match frame {
                            Frame::Audio { data, .. } => Ok(data),
                            Frame::Video { .. } => {
                                Err(anyhow::anyhow!("Expected audio frame, got video frame"))
                            }
                        })
                        .collect::<Result<Vec<_>, _>>()?;

                    tch::Tensor::f_cat(&data, 1).context("Failed to stack audio frames into Tensor")
                })?),
                stream_type,
                stream_index,
                sample_rate: sample_rate as usize,
                start_time,
            },
        })
    }
}

#[pyfunction]
#[pyo3(signature = (input, *, s3_config=None))]
fn probe_asset(
    py: Python<'_>,
    input: MediaInput,
    s3_config: Option<PyRef<'_, S3Config>>,
) -> PyResult<MediaMetadata> {
    let source = match input {
        MediaInput::Uri(uri) => decoder::MediaSource::Uri(uri),
        MediaInput::Bytes(bytes) => decoder::MediaSource::Bytes(bytes),
    };
    let s3_config = s3_config.map(|c| c.to_decoder_config());

    // Release the GIL while probing (it may perform network I/O).
    let probed = py
        .detach(move || decoder::probe_media(source, s3_config))
        .map_err(|e| PyValueError::new_err(format!("Failed to probe media: {:?}", e)))?;

    Ok(MediaMetadata {
        format_name: probed.format_name,
        duration_s: probed.duration_seconds,
        video_streams: probed
            .video_streams
            .into_iter()
            .map(|s| VideoStreamMetadata {
                index: s.index,
                width: s.width.max(0) as usize,
                height: s.height.max(0) as usize,
                fps: s.fps,
                average_fps: s.average_fps,
                codec_name: s.codec_name,
                duration_s: s.duration_seconds,
                duration_source: duration_source_name(s.duration_source),
                nb_frames: s.nb_frames,
                rotation: s.rotation,
                sample_aspect_ratio: s.sample_aspect_ratio,
            })
            .collect(),
        audio_streams: probed
            .audio_streams
            .into_iter()
            .map(|s| AudioStreamMetadata {
                index: s.index,
                sample_rate: s.sample_rate.max(0) as usize,
                channels: s.channels.max(0) as usize,
                codec_name: s.codec_name,
                duration_s: s.duration_seconds,
                duration_source: duration_source_name(s.duration_source),
            })
            .collect(),
    })
}

/// Returns the buffers `decode_asset(request)` would allocate, without
/// decoding. Stream selection, durations, seek window, fps and size requests
/// are resolved by the same code as `decode_asset`. Default decoder availability
/// is checked without opening decoders.
#[pyfunction]
#[pyo3(signature = (request, *, s3_config=None))]
fn plan_asset(
    py: Python<'_>,
    request: PyRef<'_, MediaDecodeRequest>,
    s3_config: Option<PyRef<'_, S3Config>>,
) -> PyResult<Vec<PlannedStream>> {
    let decoder_request = request.to_decoder_request(py).map_err(request_error)?;
    let s3_config = s3_config.map(|c| c.to_decoder_config());
    let nhwc = match &request.video_stream {
        Some(v) => v
            .borrow(py)
            .wants_nhwc()
            .map_err(|e| PyValueError::new_err(format!("{e}")))?,
        None => false,
    };
    drop(request);

    // Release the GIL while planning (it may perform network I/O).
    let plans = py
        .detach(move || decoder::plan_media(decoder_request, s3_config))
        .map_err(|error| media_error("plan", error))?;
    Ok(plans
        .into_iter()
        .map(|plan| PlannedStream::from_plan(plan, nhwc))
        .collect())
}

#[pyfunction]
#[pyo3(signature = (request, *, s3_config=None))]
fn decode_asset(
    py: Python<'_>,
    request: PyRef<'_, MediaDecodeRequest>,
    s3_config: Option<PyRef<'_, S3Config>>,
) -> PyResult<Vec<DecodeResult>> {
    let decoder_request = request.to_decoder_request(py).map_err(request_error)?;
    // Snapshot into a plain Rust struct before releasing the GIL.
    let s3_config = s3_config.map(|c| c.to_decoder_config());
    let nhwc = match &request.video_stream {
        Some(v) => v
            .borrow(py)
            .wants_nhwc()
            .map_err(|e| PyValueError::new_err(format!("{e}")))?,
        None => false,
    };
    // Release the borrow on the Python object before dropping the GIL.
    drop(request);
    let request = decoder_request;

    // Release the GIL while decoding.
    py.detach(move || {
        // Give the caller's thread back its CUDA context, however this returns.
        let _cuda_context = decoder::CudaContextScope::enter();
        // Decode media.
        let decoded_streams = decode_media(request, s3_config)
            .map_err(|error| media_error("decode", error))?
            .into_iter()
            .inspect(|stream| {
                log::debug!(
                    "Decoded stream: {:?}, type: {:?}, index: {}",
                    stream.src_stream_index,
                    stream.stream_type(),
                    stream.src_stream_index
                );
            })
            .map(|stream| {
                DecodeResult::from_stream(stream, nhwc).map_err(|e| {
                    PyValueError::new_err(format!("Failed to convert decoded stream: {:?}", e))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        log::debug!(
            "Decoded {} streams, returning results to Python",
            decoded_streams.len()
        );
        Ok(decoded_streams)
    })
}

/// Frames at phases `alphas` between two RGB frames (uint8 CPU tensors of
/// one shape, `[3, H, W]` or `[H, W, 3]`), by the motion-compensated
/// interpolation of `fps_conversion="motion"`; returns uint8 `[N, 3, H, W]`.
#[pyfunction]
#[pyo3(signature = (prev, next, alphas))]
fn interpolate_frames(
    py: Python<'_>,
    prev: PyTensor,
    next: PyTensor,
    alphas: Vec<f64>,
) -> PyResult<PyTensor> {
    let (prev, next) = (prev.0, next.0);
    // Release the GIL: the work is pure CPU on tensors we own references to.
    let out = py
        .detach(move || interpolate_rgb_pair(&prev, &next, &alphas))
        .map_err(|e| PyValueError::new_err(format!("Failed to interpolate frames: {:?}", e)))?;
    Ok(PyTensor(out))
}

/// A Python module implemented in Rust.
#[pymodule]
fn avtensor(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // This extension links against torch's shared libraries; importing torch
    // here guarantees they are loaded even when the user imports avtensor
    // first, which would otherwise crash on the first tensor conversion.
    m.py().import("torch")?;

    // Configure the avtensor crate to only forward error logs to Python.
    Logger::default()
        .filter(LevelFilter::Error)
        .install()
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to initialize logging: {}", e)))?;

    m.add_class::<VideoStreamRequest>()?;
    m.add_class::<ResizeParams>()?;
    m.add_class::<AudioStreamRequest>()?;
    m.add_class::<MediaDecodeRequest>()?;
    m.add_class::<S3Config>()?;
    m.add_class::<StreamType>()?;
    m.add_class::<LoudnessNormalization>()?;
    m.add(
        "MissingStreamError",
        m.py().get_type::<MissingStreamError>(),
    )?;
    m.add(
        "DecoderUnavailableError",
        m.py().get_type::<DecoderUnavailableError>(),
    )?;
    m.add(
        "OutputLimitExceededError",
        m.py().get_type::<OutputLimitExceededError>(),
    )?;
    m.add(
        "ResizeRequestError",
        m.py().get_type::<ResizeRequestError>(),
    )?;
    m.add(
        "GpuUnsupportedError",
        m.py().get_type::<GpuUnsupportedError>(),
    )?;
    m.add_function(wrap_pyfunction!(probe_asset, m)?)?;
    m.add_function(wrap_pyfunction!(plan_asset, m)?)?;
    m.add_function(wrap_pyfunction!(decode_asset, m)?)?;
    m.add_function(wrap_pyfunction!(interpolate_frames, m)?)?;

    // Configure FFmpeg to only log error messages to stderr
    // to avoid unwanted output when this is being used from Python.
    unsafe {
        av_log_set_level(ffi::AV_LOG_ERROR as i32);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{media_error_kind, MediaErrorKind};
    use crate::decoder::StreamSelectionError;
    use rsmpeg::{error::RsmpegError, ffi};

    #[derive(Debug, thiserror::Error)]
    #[error("wrapped media failure")]
    struct Wrapped<E: std::error::Error + 'static>(#[source] E);

    fn assert_wrapped_kind(
        error: impl std::error::Error + Send + Sync + 'static,
        expected: Option<MediaErrorKind>,
    ) {
        let error = anyhow::Error::new(Wrapped(Wrapped(error))).context("preparing media");
        assert_eq!(media_error_kind(&error), expected);
    }

    #[test]
    fn pin_memory_needs_host_output() {
        let request = |output_device: Option<&str>, pin_memory: Option<bool>| {
            super::VideoStreamRequest::py_new(
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                Some("cuda".to_owned()),
                output_device.map(str::to_owned),
                pin_memory,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        };
        assert!(!request(Some("cpu"), None).pin_memory_parsed().unwrap());
        assert!(request(Some("cpu"), Some(true))
            .pin_memory_parsed()
            .unwrap());
        assert!(!request(None, Some(false)).pin_memory_parsed().unwrap());
        assert!(request(None, Some(true)).pin_memory_parsed().is_err());
        assert!(request(Some("cuda"), Some(true))
            .pin_memory_parsed()
            .is_err());
    }

    #[test]
    fn output_device_compares_ordinals() {
        assert_eq!(super::cuda_ordinal("cuda"), Some(0));
        assert_eq!(super::cuda_ordinal("cuda:3"), Some(3));
        assert_eq!(super::cuda_ordinal("cpu"), None);
        assert_eq!(super::cuda_ordinal("cuda:x"), None);
    }

    #[test]
    fn gpu_unsupported_has_its_own_kind() {
        assert_wrapped_kind(
            crate::decoder::GpuUnsupported("10-bit H.264".into()),
            Some(MediaErrorKind::GpuUnsupported),
        );
    }

    #[test]
    fn stream_error_categories_survive_source_wrappers() {
        assert_wrapped_kind(
            StreamSelectionError::MissingStream("audio"),
            Some(MediaErrorKind::MissingStream),
        );
        assert_wrapped_kind(
            StreamSelectionError::DecoderUnavailable {
                kind: "video",
                index: 0,
            },
            Some(MediaErrorKind::DecoderUnavailable),
        );
        assert_wrapped_kind(
            RsmpegError::AVError(ffi::AVERROR_DECODER_NOT_FOUND),
            Some(MediaErrorKind::DecoderUnavailable),
        );
        for code in [libc::ENOMEM, libc::EIO, libc::EACCES, libc::ENOENT] {
            assert_wrapped_kind(RsmpegError::AVError(-code), None);
            assert_wrapped_kind(std::io::Error::from_raw_os_error(code), None);
        }
    }

    #[test]
    fn output_limit_category_survives_source_wrappers() -> anyhow::Result<()> {
        use crate::decoder::{self, AudioStreamRequest, MediaDecodeRequest, MediaSource};
        use crate::util::test_utils::generate_test_audio_file;
        use std::time::Duration;

        let audio = generate_test_audio_file(8000, Duration::from_secs(1), "pcm_s16le", ".wav")?;
        let request = MediaDecodeRequest {
            source: MediaSource::Uri(audio.path().to_string_lossy().into_owned()),
            start_time: None,
            end_time: None,
            video_stream: None,
            audio_streams: Some(vec![AudioStreamRequest::default()]),
            max_output_bytes: Some(1),
        };
        let error = decoder::plan_media(request, None).unwrap_err();
        assert_wrapped_kind(
            error.downcast::<decoder::OutputLimitExceeded>().unwrap(),
            Some(MediaErrorKind::OutputLimitExceeded),
        );
        Ok(())
    }

    #[test]
    fn stream_error_categories_survive_context() {
        for kind in ["audio", "video"] {
            let error = anyhow::Error::new(StreamSelectionError::MissingStream(kind));
            assert_eq!(error.to_string(), format!("No {kind} stream found"));
            assert_eq!(
                media_error_kind(&error.context("selecting a stream")),
                Some(MediaErrorKind::MissingStream)
            );
            let error =
                anyhow::Error::new(StreamSelectionError::DecoderUnavailable { kind, index: 2 });
            assert_eq!(
                error.to_string(),
                format!("Failed to find decoder for {kind} stream #2")
            );
            assert_eq!(
                media_error_kind(&error.context("initializing a stream")),
                Some(MediaErrorKind::DecoderUnavailable)
            );
        }
        let error = anyhow::Error::new(RsmpegError::AVError(ffi::AVERROR_DECODER_NOT_FOUND))
            .context("Failed to find best video stream!");
        assert_eq!(
            media_error_kind(&error),
            Some(MediaErrorKind::DecoderUnavailable)
        );
    }

    #[test]
    fn host_and_unclassified_errors_keep_their_category() {
        for code in [libc::ENOMEM, libc::EIO, libc::EACCES, libc::ENOENT] {
            let error = anyhow::Error::new(RsmpegError::AVError(-code))
                .context("Failed to find best video stream!");
            assert_eq!(media_error_kind(&error), None);
            let error = anyhow::Error::new(std::io::Error::from_raw_os_error(code))
                .context("opening reader");
            assert_eq!(media_error_kind(&error), None);
        }
        for message in [
            "No audio stream found",
            "No video stream found",
            "Decoder not found",
            "allocating output Tensor",
            "filter graph missing for graph-path stream",
        ] {
            // Text alone must never select a specialized exception.
            assert_eq!(media_error_kind(&anyhow::anyhow!(message)), None);
        }
    }

    //use crate::util::{generate_test_video_file, TestVideoParameters};

    // (rikheijdens): This test is disabled because Python::initialize() (formerly prepare_freethreaded_python()) causes the test runner to exit with SIGSEGV on shutdown.
    // #[test]
    // fn test_decode_asset() -> anyhow::Result<()> {
    //     Python::initialize();

    //     let test_video = generate_test_video_file(TestVideoParameters::default())?;
    //     Python::attach(|py| {
    //         let request = MediaDecodeRequest::py_new(MediaInput::Uri(
    //             test_video.path().to_str().unwrap().into(),
    //         ));
    //         let result = decode_asset(py, request);
    //         assert!(result.is_ok());
    //     });

    //     Ok(())
    // }
}

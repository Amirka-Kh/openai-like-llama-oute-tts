"""FastAPI server implementing OpenAI-compatible TTS API with OuteTTS backends."""

from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import tempfile
import threading
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enums & Pydantic schemas
# ---------------------------------------------------------------------------

class ResponseFormat(str, Enum):
    """Supported audio output formats."""
    mp3 = "mp3"
    opus = "opus"
    aac = "aac"
    flac = "flac"
    wav = "wav"
    pcm = "pcm"


class VoicePreset(BaseModel):
    """A speaker preset loaded from disk."""
    name: str
    display_name: str = ""
    path: str


class SpeechRequest(BaseModel):
    """Request body for POST /v1/audio/speech (OpenAI-compatible)."""

    model: str = "outeTTS"
    input: str = Field(..., max_length=8192, description="Text to synthesize")
    voice: str = "alloy"          # preset alias or speaker name / path
    response_format: ResponseFormat = ResponseFormat.mp3
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    instructions: Optional[str] = None
    audio_sample: Optional[str] = None   # base64 or file path for voice cloning
    audio_sample_text: Optional[str] = None


# ---------------------------------------------------------------------------
# Audio encoding helpers
# ---------------------------------------------------------------------------

CONTENT_TYPES: dict[ResponseFormat, str] = {
    ResponseFormat.mp3:  "audio/mpeg",
    ResponseFormat.opus: "audio/opus",
    ResponseFormat.aac:  "audio/aac",
    ResponseFormat.flac: "audio/flac",
    ResponseFormat.wav:  "audio/wav",
    ResponseFormat.pcm:  "audio/pcm",
}


def _encode_wav(audio: np.ndarray, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV")
    return buf.getvalue()


def _encode_flac(audio: np.ndarray, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="FLAC")
    return buf.getvalue()


def _encode_pcm(audio: np.ndarray) -> bytes:
    """Return raw 16-bit signed little-endian PCM."""
    int16_arr = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    return int16_arr.tobytes()


def _encode_with_ffmpeg(
    audio: np.ndarray,
    sample_rate: int,
    fmt: ResponseFormat,
) -> bytes:
    """Encode audio via ffmpeg for mp3/opus/aac."""
    wav_bytes = _encode_wav(audio, sample_rate)

    codec_map = {
        ResponseFormat.mp3:  ("libmp3lame", "mp3"),
        ResponseFormat.opus: ("libopus", "ogg"),
        ResponseFormat.aac:  ("aac", "adts"),
    }
    codec, container = codec_map[fmt]

    result = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", "pipe:0",
            "-acodec", codec,
            "-f", container,
            "pipe:1",
        ],
        input=wav_bytes,
        capture_output=True,
    )
    if result.returncode != 0:
        stderr = result.stderr.decode(errors="replace")
        raise HTTPException(status_code=500, detail=f"ffmpeg encoding failed: {stderr}")
    return result.stdout


def encode_audio(audio: np.ndarray, sample_rate: int, fmt: ResponseFormat) -> bytes:
    """Encode a numpy audio array to the requested format."""
    if fmt == ResponseFormat.wav:
        return _encode_wav(audio, sample_rate)
    if fmt == ResponseFormat.flac:
        return _encode_flac(audio, sample_rate)
    if fmt == ResponseFormat.pcm:
        return _encode_pcm(audio)
    return _encode_with_ffmpeg(audio, sample_rate, fmt)


# ---------------------------------------------------------------------------
# Speed adjustment
# ---------------------------------------------------------------------------

def apply_speed(audio: np.ndarray, speed: float) -> np.ndarray:
    """Change playback speed by resampling."""
    if speed == 1.0:
        return audio
    from scipy.signal import resample
    new_length = int(len(audio) / speed)
    if new_length <= 0:
        return audio
    return resample(audio, new_length).astype(np.float32)


# ---------------------------------------------------------------------------
# Voice preset discovery and resolution
# ---------------------------------------------------------------------------

# OpenAI-style voice aliases -> OuteTTS default speaker files or display names
DEFAULT_VOICE_MAP: dict[str, str] = {
    "alloy":  "en-female-1-neutral",   # example mapping — user-configurable via env
    "echo":   "en-male-1-neutral",
    "shimmer": "en-female-2-neutral",
}


def discover_preset_dirs() -> list[Path]:
    """Return directories that may contain JSON speaker presets."""
    dirs: list[Path] = []

    # Look in the outetts package's version/*/default_speakers/json paths
    pkg_dir = Path(__file__).resolve().parent
    for v_folder in ("v1", "v2", "v3"):
        p = pkg_dir / "version" / v_folder / "default_speakers" / "json"
        if p.is_dir():
            dirs.append(p)

    # Also respect a custom presets dir from env var
    custom = os.environ.get("OUTETTS_PRESETS_PATH", "")
    if custom:
        cp = Path(custom)
        if cp.is_dir():
            dirs.append(cp)

    return dirs


def discover_presets(preset_dirs: list[Path] | None = None) -> dict[str, VoicePreset]:
    """Scan preset directories and return {alias_or_name: VoicePreset}."""
    if preset_dirs is None:
        preset_dirs = discover_preset_dirs()

    presets: dict[str, VoicePreset] = {}

    for d in preset_dirs:
        if not d.is_dir():
            continue
        for fp in sorted(d.iterdir()):
            if not fp.suffix.lower() == ".json":
                continue
            try:
                with open(fp, "r") as f:
                    speaker_data = json.load(f)

                # Derive a name from the stem (filename without .json)
                stem = fp.stem.lower().strip()
                display_name = speaker_data.get("speaker", speaker_data.get("name", stem))

                presets[stem] = VoicePreset(
                    name=stem,
                    display_name=display_name.strip(),
                    path=str(fp),
                )
            except Exception:
                logger.warning("Failed to load preset %s, skipping.", fp)

    return presets


# ---------------------------------------------------------------------------
# Resolve voice alias -> (preset_path_or_dict | speaker_name)
# ---------------------------------------------------------------------------

def resolve_voice(voice: str, presets: dict[str, VoicePreset]) -> str | dict:
    """Return a string (file path) or dict representing the resolved voice.

    Resolution order:
      1. If *voice* matches a .json stem in presets → path to that file
      2. If *voice* has dots and exists as filesystem path → use it directly
      3. Look up OPENAI-style alias from DEFAULT_VOICE_MAP (case-insensitive) -> preset
      4. Return voice string itself (prompt_processor will handle speaker names)
    """
    # Exact match on stem (case-insensitive)
    for key, p in presets.items():
        if key.lower() == voice.lower():
            return p.path

    # Treat as filesystem path
    if "." in voice and Path(voice).exists():
        return voice

    # Alias lookup
    alias = DEFAULT_VOICE_MAP.get(voice.lower())
    if alias:
         _preset_key = next((k for k, v in presets.items() if k == alias or v.name == alias), None)
         if _preset_key:
             return presets[_preset_key].path

    # Fallback — let the OuteTTS prompt processor handle it as a speaker keyword/name
    return voice


# ---------------------------------------------------------------------------
# Load OuteTTS model
# ---------------------------------------------------------------------------

def load_outeTTS_model() -> tuple:
    """Load an OuteTTS Interface instance based on environment variables.

    Returns (interface, config) ready for generation calls; raises HTTPException on failure.
    """
    from outetts.models.config import ModelConfig
    from outetts.interface import Interface

    model_path = os.environ.get("OUTETTS_MODEL_PATH", "")
    backend_str = os.environ.get("OUTETTS_BACKEND", "hf").lower()

    if not model_path:
        raise RuntimeError(
            "OUTETTS_MODEL_PATH environment variable must be set to the path of an OuteTTS model.\n"
            "Example: OUTETTS_MODEL_PATH=OuteAI/Llama-OuteTTS-1.0-1B python -m outetts.server"
        )

    # Resolve backend enum
    from outetts.models.info import Backend, InterfaceVersion, Models

    try:
        backend = Backend(backend_str)
    except ValueError:
        valid = ", ".join(b.value for b in Backend)
        raise RuntimeError(f"Invalid OUTETTS_BACKEND='{backend_str}'. Must be one of: {valid}")

    # Resolve model info for interface version and max_seq_length
    target_model = Models(version_1_0_size_1b="VERSION_1_0_SIZE_1B").value  # sentinel — overridden below
    # Heuristic auto-detection by path keywords, or match exactly.
    matched_model: Models | None = None
    for m in Models:
        if model_path.lower().replace("/", "").replace("-", "").replace("_", "").find(
            m.value.lower().replace("outetts-", "").replace("llama-outetts-", "")
        ) >= 0 or model_path.lower() == m.value.lower():
            matched_model = m
            break

    interface_version: InterfaceVersion | None = None
    max_seq_length: int = 8192  # default for V3-era models

    if matched_model is not None:
        from outetts.models.info import MODEL_INFO
        info_entry = MODEL_INFO.get(matched_model, {})
        interface_version = info_entry.get("interface_version", InterfaceVersion.V3)
        max_seq_length = info_entry.get("max_seq_length", 8192)

    # Device & dtype
    device = os.environ.get("OUTETTS_DEVICE", None)
    dtype_str = os.environ.get("OUTETTS_DTYPE", "")

    import torch
    if dtype_str:
        dtype = getattr(torch, dtype_str, None)
        if dtype is None:
            valid_dtypes = [d for d in dir(torch) if isinstance(getattr(torch, d), type(torch.float32))]
            logger.warning(
                "Unknown dtype '%s'. Valid options include: bfloat16, float16, float32.",
                dtype_str,
            )
    else:
        dtype = None  # let ModelConfig auto-detect

    # Additional config — flash attention (HF only)
    additional_model_config: dict = {}
    if backend == Backend.HF and os.environ.get("OUTETTS_FLASH_ATTN", "").lower() in ("1", "true"):
        try:
            import flash_attn  # noqa: F401
            additional_model_config["attn_implementation"] = "flash_attention_2"
            logger.info("Flash attention enabled for HF backend.")
        except ImportError:
            logger.warning(
                "OUTETTS_FLASH_ATTN=1 but flash-attn not installed. "
                "Install with: pip install -U flash-attn --no-build-isolation"
            )

    quantization_str = os.environ.get("OUTETTS_QUANTIZATION", "")
    n_gpu_layers = int(os.environ.get("OUTETTS_N_GPU_LAYERS", "0"))

    try:
        from outetts.models.info import LlamaCppQuantization
        if quantization_str:
            additional_model_config["quantization"] = LlamaCppQuantization(quantization_str)
    except ImportError:
        pass

    config_kwargs: dict = {
        "model_path": model_path,
        "tokenizer_path": os.environ.get("OUTETTS_TOKENIZER_PATH", model_path),
        "backend": backend,
        "verbose": True,
        "device": device,
        "dtype": dtype,
        "additional_model_config": additional_model_config,
        "max_seq_length": max_seq_length,
    }

    if backend == Backend.LLAMACPP or backend == Backend.LLAMACPP_SERVER:
        config_kwargs["n_gpu_layers"] = n_gpu_layers

    model_cfg = ModelConfig(**config_kwargs)
    iface = Interface(model_cfg)
    logger.info("OuteTTS model loaded: path=%s backend=%s version=%s", model_path, backend.value,
                model_cfg.interface_version.value)
    return iface, model_cfg


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

_inference_lock = threading.Lock()
app_state_presets: dict[str, VoicePreset] = {}  # loaded on startup via lifespan


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Load OuteTTS model and discover speaker presets on startup."""
    try:
        iface, cfg = load_outeTTS_model()
        application.state.interface = iface
        application.state.config = cfg

        # If this is a V3 interface with audio_processor, pre-load it.
        if hasattr(iface, "audio_codec") and iface.audio_codec is not None:
            logger.info("Audio codec initialized on server startup.")
    except Exception as exc:
        logger.error("Failed to load OuteTTS model: %s", exc)
        raise

    # Discover speaker presets
    global app_state_presets
    app_state_presets = discover_presets()
    if app_state_presets:
        logger.info("Discovered %d speaker presets.", len(app_state_presets))
    else:
        logger.warning("No speaker presets found. Voices will be resolved by name/alias only.")

    yield

    # Cleanup (optional — model stays in memory for the server lifetime)


app = FastAPI(
    title="OuteTTS OpenAI-Compatible API",
    description="Text-to-speech generation powered by OuteTTS with multiple backend support.",
    version="0.1.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Helpers for form-data parsing (voice cloning branch)
# ---------------------------------------------------------------------------

def _read_voice_cloning_file(audio_upload: UploadFile | str | None) -> tuple[np.ndarray, int] | None:
    """Read an uploaded audio file and return (array, sample_rate)."""
    if audio_upload is None:
        return None
    # File upload object
    if hasattr(audio_upload, "read"):
        async def _async_read(f):
            raw = await f.read()
            arr, sr = sf.read(io.BytesIO(raw))
            return arr.astype(np.float32), int(sr)

        import asyncio
        return asyncio.get_event_loop().run_until_complete(_async_read(audio_upload))

    # Already a numpy array from prior processing
    if isinstance(audio_upload, tuple) and len(audio_upload) == 2:
        return audio_upload

    logger.warning("Unsupported audio_sample type %s", type(audio_upload))
    return None


# ---------------------------------------------------------------------------
# /v1/audio/speech — text → audio
# ---------------------------------------------------------------------------

def _build_generation_config(
    text: str,
    speaker: dict | str | None,
    speed: float,
    instructions: str | None = None,
) -> "GenerationConfig":  # noqa: F821
    """Build an OuteTTS GenerationConfig from API request fields."""
    from outetts.models.config import GenerationConfig, SamplerConfig
    from outetts.models.info import GenerationType

    gen_config = GenerationConfig(
        text=text,
        speaker=speaker or {},
        generation_type=GenerationType.CHUNKED,
        sampler_config=SamplerConfig(),
        max_length=None,  # use config default
    )

    if instructions:
        gen_config.voice_characteristics = instructions

    return gen_config


def _is_v3(iface) -> bool:
    """Check if the loaded interface is V3 (1.0-era models)."""
    from outetts.models.info import InterfaceVersion
    cfg_iface_ver = None
    try:
        cfg_iface_ver = getattr(iface, "config", None)
        if cfg_iface_ver is not None:
            return cfg_iface_ver.interface_version == InterfaceVersion.V3
    except Exception:
        pass

    # Alternative check: does it have audio_processor?
    return hasattr(iface, "audio_processor") and iface.audio_processor is not None


def _create_speaker_from_ref_audio(
    iface,
    ref_audio_arr: np.ndarray,
    ref_audio_sr: int,
    ref_text: str | None,
) -> dict:
    """Extract speaker features from a reference audio file."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, ref_audio_arr, ref_audio_sr, format="WAV")
        wav_path = tmp.name

    try:
        if _is_v3(iface):
            from outetts.version.v3.utils import create_speaker
            audio_proc = iface.audio_processor
            speaker = create_speaker(audio_processor=audio_proc, audio_path=wav_path)
        else:
            speaker_data = iface.create_speaker(wav_path)

    finally:
        os.unlink(wav_path)

    return speaker_data


@app.post("/v1/audio/speech")
async def create_speech(raw_request: Request) -> Response:
    """Generate audio from text (OpenAI-compatible endpoint)."""
    from outetts.interface import Interface

    iface: Interface = getattr(raw_request.app.state, "interface", None)
    if iface is None:
        raise HTTPException(status_code=503, detail="OuteTTS model not loaded. Check server logs.")

    req_content_type = raw_request.headers.get("content-type", "")
    input_text = ""
    voice_key = "alloy"
    fmt = ResponseFormat.mp3
    speed: float = 1.0
    instructions: str | None = None
    audio_sample_data: tuple[np.ndarray, int] | None = None
    audio_sample_text_str: str | None = None

    if "multipart/form-data" in req_content_type:
        form = await raw_request.form()

        input_text = str(form.get("input", "")) if form.get("input") else ""
        if not input_text.strip():
            raise HTTPException(status_code=422, detail="'input' field is required")
        if len(input_text) > 8192:
            raise HTTPException(status_code=422, detail="'input' exceeds 8192 characters")

        voice_key = str(form.get("voice", "alloy"))
        fmt_str = str(form.get("response_format", "mp3"))
        try:
            fmt = ResponseFormat(fmt_str)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid response_format: {exc}") from exc

        speed = float(form.get("speed", 1.0))
        if not (0.25 <= speed <= 4.0):
            raise HTTPException(status_code=422, detail="'speed' must be between 0.25 and 4.0")

        instr_val = form.get("instructions")
        instructions = str(instr_val) if instr_val is not None else None

        sample_text_val = form.get("audio_sample_text")
        audio_sample_text_str = str(sample_text_val) if sample_text_val is not None else None

        # Reference audio for voice cloning
        audio_file = form.get("audio_sample")
        if audio_file is not None and hasattr(audio_file, "read"):
            audio_bytes = await audio_file.read()
            audio_data_arr, audio_sr = sf.read(io.BytesIO(audio_bytes))
            audio_sample_data = (audio_data_arr.astype(np.float32), int(audio_sr))

    else:
        # JSON body
        try:
            body_dict = await raw_request.json()
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid JSON body: {exc}") from exc

        input_text = str(body_dict.get("input", ""))
        if not input_text.strip():
            raise HTTPException(status_code=422, detail="'input' field is required")
        if len(input_text) > 8192:
            raise HTTPException(status_code=422, detail="'input' exceeds 8192 characters")

        voice_key = str(body_dict.get("voice", "alloy"))
        try:
            fmt = ResponseFormat(str(body_dict.get("response_format", "mp3")))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        speed = float(body_dict.get("speed", 1.0))
        if not (0.25 <= speed <= 4.0):
            raise HTTPException(status_code=422, detail="'speed' must be between 0.25 and 4.0")

        instructions = body_dict.get("instructions")
        audio_sample_text_str = body_dict.get("audio_sample_text")

        # For base64-encoded reference audio (if provided in JSON)
        sample_b64 = body_dict.get("audio_sample_base64")
        fmt_type = body_dict.get("audio_sample_format", "wav")
        if sample_b64:
            import base64
            raw_bytes = base64.b64decode(sample_b64)
            try:
                audio_sample_data = (np.frombuffer(raw_bytes, dtype=np.float32), 24000)
            except Exception as exc:
                raise HTTPException(status_code=422, detail=f"Invalid base64 audio_sample_base64: {exc}") from exc

    # --- Resolve voice ---
    speaker_ref = None
    if audio_sample_data is not None:
        # Voice cloning mode — extract speaker features
        speaker_ref = _create_speaker_from_ref_audio(
            iface,
            ref_audio_arr=audio_sample_data[0],
            ref_audio_sr=audio_sample_data[1],
            ref_text=audio_sample_text_str,
        )
    else:
        # Preset / alias mode
        resolved = resolve_voice(voice_key, app_state_presets)
        if isinstance(resolved, str):
            preset_entry = app_state_presets.get(resolved.lower())
            if preset_entry is not None:
                # It's a file path — load into speaker dict

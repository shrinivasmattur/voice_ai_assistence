import base64
import os
import struct
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
key = os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY")
if not key:
    raise RuntimeError("GEMINI_API_KEY is missing. Add your Gemini API key to the .env file.")

client = genai.Client(api_key=key)
LLM_MODEL = os.getenv("GEMINI_LLM_MODEL", os.getenv("OPENAI_LLM_MODEL", "gemini-3.6-flash"))
TRANSCRIPTION_MODEL = os.getenv("GEMINI_TRANSCRIPTION_MODEL", os.getenv("OPENAI_TRANSCRIPTION_MODEL", "gemini-3.6-flash"))
TTS_MODEL = os.getenv("GEMINI_TTS_MODEL", os.getenv("OPENAI_TTS_MODEL", "gemini-2.5-flash-preview-tts"))
TTS_VOICE = os.getenv("GEMINI_TTS_VOICE", os.getenv("OPENAI_TTS_VOICE", "Kore"))


def _extract_text(response):
    text = getattr(response, "text", None)
    if text:
        return text.strip()

    candidates = getattr(response, "candidates", []) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", []) or []
        chunks = []
        for part in parts:
            part_text = getattr(part, "text", None)
            if part_text:
                chunks.append(part_text)
        if chunks:
            return "\n".join(chunks).strip()
    return ""


def _audio_part_for_file(audio_path: Path):
    mime_by_suffix = {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".mp4": "audio/mp4",
        ".m4a": "audio/mp4",
        ".webm": "audio/webm",
        ".ogg": "audio/ogg",
    }
    mime_type = mime_by_suffix.get(audio_path.suffix.lower(), "audio/webm")
    return types.Part.from_bytes(data=audio_path.read_bytes(), mime_type=mime_type)


def _audio_bytes_from_response(response):
    candidates = getattr(response, "candidates", []) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", []) or []
        for part in parts:
            inline_data = getattr(part, "inline_data", None)
            if inline_data is None:
                continue
            data = getattr(inline_data, "data", None)
            if data is None:
                continue
            if isinstance(data, str):
                return base64.b64decode(data)
            return bytes(data)
    return b""


def write_wav_from_pcm(pcm_bytes: bytes, output_path: Path) -> Path:
    if not pcm_bytes:
        raise RuntimeError("No PCM audio data returned by Gemini TTS.")

    sample_rate = 24000
    channels = 1
    bits_per_sample = 16
    block_align = channels * bits_per_sample // 8
    byte_rate = sample_rate * block_align
    data_size = len(pcm_bytes)
    riff_size = 36 + data_size

    with output_path.open("wb") as f:
        f.write(b"RIFF")
        f.write(struct.pack("<I", riff_size))
        f.write(b"WAVE")
        f.write(b"fmt ")
        f.write(struct.pack("<I", 16))
        f.write(struct.pack("<H", 1))
        f.write(struct.pack("<H", channels))
        f.write(struct.pack("<I", sample_rate))
        f.write(struct.pack("<I", byte_rate))
        f.write(struct.pack("<H", block_align))
        f.write(struct.pack("<H", bits_per_sample))
        f.write(b"data")
        f.write(struct.pack("<I", data_size))
        f.write(pcm_bytes)

    return output_path

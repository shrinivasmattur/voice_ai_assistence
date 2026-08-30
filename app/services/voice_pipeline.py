from pathlib import Path
from uuid import uuid4

from app.services.openai_client import (
    TTS_MODEL,
    TTS_VOICE,
    TRANSCRIPTION_MODEL,
    LLM_MODEL,
    _audio_bytes_from_response,
    _audio_part_for_file,
    _extract_text,
    client,
    write_wav_from_pcm,
)

AUDIO_DIR = Path("data/audio")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

SYSTEM_PROMPT = (
    "You are a helpful AI voice assistant for college students. "
    "Answer clearly and naturally. Keep responses concise enough to be comfortable when spoken aloud. "
    "Avoid unnecessary markdown and tables."
)


def transcribe_audio(audio_path: Path) -> str:
    audio_part = _audio_part_for_file(audio_path)
    response = client.models.generate_content(
        model=TRANSCRIPTION_MODEL,
        contents=[audio_part, "Transcribe the audio accurately and return only the spoken text."],
    )
    return _extract_text(response).strip()


def answer_from_text(user_text: str) -> str:
    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=user_text,
        config={"system_instruction": SYSTEM_PROMPT},
    )
    return _extract_text(response).strip()


def generate_speech(text: str) -> Path:
    output = AUDIO_DIR / f"response_{uuid4().hex}.wav"
    response = client.models.generate_content(
        model=TTS_MODEL,
        contents=text,
        config={
            "response_modalities": ["AUDIO"],
            "speech_config": {
                "voice_config": {
                    "prebuilt_voice_config": {
                        "voice_name": TTS_VOICE,
                    }
                }
            },
        },
    )
    audio_bytes = _audio_bytes_from_response(response)
    if not audio_bytes:
        raise RuntimeError("Gemini TTS did not return audio data.")
    write_wav_from_pcm(audio_bytes, output)
    return output

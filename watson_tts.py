# utils/watson_tts.py
import os
import io
import requests
from dotenv import load_dotenv
from utils.helpers import chunk_text, ensure_env_vars
load_dotenv()

REQUIRED = ["IBM_API_KEY", "IBM_TTS_URL"]
API_KEY = os.getenv("IBM_API_KEY")
TTS_URL = os.getenv("IBM_TTS_URL")

try:
    from pydub import AudioSegment
    PYDUB_AVAILABLE = True
except Exception:
    PYDUB_AVAILABLE = False

def synthesize_and_concat(text: str, voice: str = "en-US_AllisonV3Voice", max_chars_per_chunk: int = 2000):
    """
    Synthesizes text to MP3 in chunks via Watson TTS and concatenates them.
    If pydub is unavailable, returns the first chunk (documented fallback).
    """
    missing = ensure_env_vars(REQUIRED)
    if missing:
        raise EnvironmentError(f"Missing env vars for Watson TTS: {missing}")

    # approximate token->chars: use max_chars_per_chunk directly
    approx_tokens = max(1, int(max_chars_per_chunk / 4))
    chunks = chunk_text(text, max_tokens=approx_tokens)

    audio_parts = []
    for chunk in chunks:
        headers = {"Accept": "audio/mp3", "Content-Type": "application/json"}
        params = {"voice": voice}
        payload = {"text": chunk}
        resp = requests.post(f"{TTS_URL}/v1/synthesize", auth=("apikey", API_KEY), params=params, json=payload, headers=headers, stream=True)
        if resp.status_code != 200:
            raise RuntimeError(f"TTS request failed ({resp.status_code}): {resp.text}")
        audio_parts.append(resp.content)

    if PYDUB_AVAILABLE:
        final = None
        for b in audio_parts:
            seg = AudioSegment.from_file(io.BytesIO(b), format="mp3")
            if final is None:
                final = seg
            else:
                final = final + seg
        out = io.BytesIO()
        final.export(out, format="mp3")
        return out.getvalue()
    else:
        # pydub not installed — return the first chunk but warn in docs and UI
        return audio_parts[0]

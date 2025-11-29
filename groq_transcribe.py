# groq_transcribe.py
import os
import json
from pathlib import Path
import requests

try:
    from groq import Groq
except Exception:
    Groq = None

from config import GROQ_API_KEY


def transcribe_with_groq(audio_path: str, model: str = "whisper-large-v3-turbo") -> str:
    """
    Transcribe a WAV/PCM audio file via Groq.
    - If Groq SDK is installed it uses it.
    - Otherwise it falls back to an HTTP multipart POST to Groq's inferred endpoint.
    NOTE: The HTTP fallback is best-effort; prefer installing the Groq SDK.
    """
    audio_path = str(audio_path)
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    if Groq is not None:
        client = Groq(api_key=GROQ_API_KEY)
        try:
            # SDK usage may vary; this is a reasonable approach—adjust if SDK shape differs.
            resp = client.audio.transcriptions.create(model=model, file=(Path(audio_path).name, open(audio_path, "rb"), "audio/wav"))
            if isinstance(resp, dict):
                return resp.get("text") or resp.get("content") or json.dumps(resp)
            return str(resp)
        except Exception as e:
            raise RuntimeError(f"Groq SDK transcription failed: {e}")

    # Fallback HTTP route
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set in environment")

    url = "https://api.groq.com/v1/audio/transcriptions"
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}
    files = {
        "file": (Path(audio_path).name, open(audio_path, "rb"), "audio/wav"),
        "model": (None, model),
    }
    resp = requests.post(url, headers=headers, files=files, timeout=120)
    if resp.status_code != 200:
        raise RuntimeError(f"Groq HTTP transcription error {resp.status_code}: {resp.text}")
    data = resp.json()
    return data.get("text") or data.get("content") or json.dumps(data)

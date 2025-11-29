# transcribe_compare_auto.py
"""
Transcribe two videos (original + candidate) and compare transcripts.
Prefer Groq transcription when whisper-style model is requested (e.g. whisper-large-v3-turbo).
Otherwise fallback to local openai-whisper (auto-install if missing).
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import json
from pathlib import Path
from typing import Dict, List, Optional

from groq_transcribe import transcribe_with_groq

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except Exception:
    TfidfVectorizer = None
    cosine_similarity = None


def ensure_ffmpeg_available():
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH — please install ffmpeg")


def run_cmd(cmd: List[str]):
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{proc.stderr.decode()}")
    return proc.stdout


def download_youtube_audio(youtube_url: str, out_path: str) -> None:
    if shutil.which("yt-dlp") is None:
        raise RuntimeError("yt-dlp not found on PATH — please install yt-dlp")
    tmp_dir = tempfile.mkdtemp(prefix="yt_dl_")
    cmd = [
        "yt-dlp",
        "--no-warnings",
        "--quiet",
        "-f",
        "bestaudio",
        "-o",
        os.path.join(tmp_dir, "%(id)s.%(ext)s"),
        youtube_url,
    ]
    run_cmd(cmd)
    files = list(Path(tmp_dir).glob("*"))
    if not files:
        raise RuntimeError("yt-dlp did not produce a file")
    src = str(files[0])
    ensure_ffmpeg_available()
    cmd = ["ffmpeg", "-y", "-i", src, "-ar", "16000", "-ac", "1", out_path]
    run_cmd(cmd)


def extract_audio_from_file(video_path: str, out_path: str) -> None:
    ensure_ffmpeg_available()
    cmd = ["ffmpeg", "-y", "-i", video_path, "-ar", "16000", "-ac", "1", out_path]
    run_cmd(cmd)


# ----------------- Local whisper helper (auto-install if missing) -----------------
def _normalize_whisper_model(name: str) -> str:
    if not name:
        return "small"
    n = name.lower()
    if n.startswith("whisper-"):
        if "large" in n:
            return "large"
        if "medium" in n:
            return "medium"
        if "small" in n:
            return "small"
        if "base" in n:
            return "base"
        if "tiny" in n:
            return "tiny"
    return name


def _install_and_import_whisper():
    try:
        import whisper
        return whisper
    except Exception:
        print("Installing openai-whisper (this may take some minutes)...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "openai-whisper"])
        import importlib
        whisper = importlib.import_module("whisper")
        return whisper


def transcribe_with_whisper_local(audio_path: str, model_size: str = "small") -> str:
    model_size_norm = _normalize_whisper_model(model_size)
    whisper = _install_and_import_whisper()
    model = whisper.load_model(model_size_norm)
    result = model.transcribe(audio_path)
    return result.get("text", "").strip()


# ----------------- Comparison utilities -----------------
def split_sentences(text: str) -> List[str]:
    sentences = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    return [s.strip() for s in sentences if s.strip()]


def extract_numbers(text: str) -> List[str]:
    return re.findall(r"\b\d{1,3}(?:[, \d]{0,6})*(?:\.\d+)?\b", text or "")


def sentence_similarity(a: str, b: str) -> float:
    a = a or ""
    b = b or ""
    from difflib import SequenceMatcher
    if TfidfVectorizer is not None and cosine_similarity is not None:
        try:
            vec = TfidfVectorizer(stop_words="english")
            tf = vec.fit_transform([a, b])
            return float(cosine_similarity(tf[0:1], tf[1:2])[0][0])
        except Exception:
            return SequenceMatcher(None, a, b).ratio()
    else:
        return SequenceMatcher(None, a, b).ratio()


def match_sentences(original_sentences: List[str], candidate_sentences: List[str], threshold: float = 0.6):
    unmatched = []
    matches = []
    for c in candidate_sentences:
        best_score = 0.0
        best_orig = None
        for o in original_sentences:
            score = sentence_similarity(o, c)
            if score > best_score:
                best_score = score
                best_orig = o
        if best_score >= threshold:
            matches.append((best_orig, c, best_score))
        else:
            unmatched.append(c)
    return matches, unmatched


def compare_transcripts(original_text: str, candidate_text: str) -> Dict:
    orig_sents = split_sentences(original_text)
    cand_sents = split_sentences(candidate_text)
    matches, unmatched = match_sentences(orig_sents, cand_sents)
    nums_orig = extract_numbers(original_text)
    nums_cand = extract_numbers(candidate_text)
    num_diff = {
        "only_in_original": sorted(set(nums_orig) - set(nums_cand)),
        "only_in_candidate": sorted(set(nums_cand) - set(nums_orig)),
    }
    report = {
        "original_sentence_count": len(orig_sents),
        "candidate_sentence_count": len(cand_sents),
        "matched_sentences": [
            {"original": o, "candidate": c, "score": float(round(s, 4))} for (o, c, s) in matches
        ],
        "unmatched_candidate_sentences": unmatched,
        "number_differences": num_diff,
    }
    indicators = []
    if len(unmatched) > max(2, 0.2 * max(1, len(cand_sents))):
        indicators.append(f"Many candidate sentences ({len(unmatched)}) don't match original")
    if num_diff["only_in_candidate"]:
        indicators.append("Candidate contains numeric claims not present in original")
    if num_diff["only_in_original"]:
        indicators.append("Original contains numeric claims not present in candidate")
    report["indicators"] = indicators
    return report


# ----------------- High level flow -----------------
def transcribe_and_compare(original: str, candidate: str, tmp_dir: Optional[str] = None, whisper_model: str = "whisper-large-v3-turbo") -> Dict:
    tmp = tmp_dir or tempfile.mkdtemp(prefix="transcmp_")
    os.makedirs(tmp, exist_ok=True)

    orig_audio = os.path.join(tmp, "original.wav")
    cand_audio = os.path.join(tmp, "candidate.wav")

    # original (local path or URL)
    if str(original).startswith("http"):
        download_youtube_audio(original, orig_audio)
    else:
        if not os.path.exists(original):
            raise FileNotFoundError(f"Original file not found: {original}")
        extract_audio_from_file(original, orig_audio)

    # candidate (local path or URL)
    if str(candidate).startswith("http"):
        download_youtube_audio(candidate, cand_audio)
    else:
        if not os.path.exists(candidate):
            raise FileNotFoundError(f"Candidate file not found: {candidate}")
        extract_audio_from_file(candidate, cand_audio)

    # choose backend
    if isinstance(whisper_model, str) and whisper_model.lower().startswith("whisper-"):
        # use Groq
        orig_text = transcribe_with_groq(orig_audio, model=whisper_model)
        cand_text = transcribe_with_groq(cand_audio, model=whisper_model)
    else:
        # local whisper (auto-install if necessary)
        orig_text = transcribe_with_whisper_local(orig_audio, model_size=whisper_model)
        cand_text = transcribe_with_whisper_local(cand_audio, model_size=whisper_model)

    comparison = compare_transcripts(orig_text, cand_text)
    out = {"original_transcript": orig_text, "candidate_transcript": cand_text, "comparison": comparison}
    return out


# CLI (optional)
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Transcribe two videos and compare transcripts")
    parser.add_argument("--original", "-a", required=True, help="Path to original video file or YouTube URL")
    parser.add_argument("--candidate", "-b", required=True, help="Path to candidate video file or YouTube URL")
    parser.add_argument("--output", "-o", default="misinfo_report.json", help="Output JSON report")
    parser.add_argument("--whisper-model", default="whisper-large-v3-turbo", help="Whisper model name/size (e.g. whisper-large-v3-turbo or small)")
    args = parser.parse_args()

    result = transcribe_and_compare(args.original, args.candidate, whisper_model=args.whisper_model)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print(f"Comparison complete — report saved to: {args.output}")

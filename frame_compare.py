# frame_compare.py
"""
Frame extraction and simple deepfake indicators.
Requirements:
  pip install opencv-python headless (opencv-python), face_recognition numpy
(If face_recognition installation is hard on Windows, install dlib properly or skip face matching.)

Behavior:
 - Extract frames from local files or download candidate via yt-dlp to temp file
 - Sample frames every N seconds or frames
 - Detect faces, compute embeddings, compare embeddings across videos
 - Compute simple artifact metrics (variance of Laplacian for blurriness)
 - Return a list of matched face pairs, per-frame artifact scores, and a heuristic deepfake_confidence (0-1)
"""

import os
import tempfile
import subprocess
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import cv2
import numpy as np

try:
    import face_recognition
except Exception:
    face_recognition = None  # optional

def run_cmd(cmd):
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode() or "command failed")
    return proc.stdout

def download_video_if_url(url: str, out_dir: str) -> str:
    """Use yt-dlp to download a best quality mp4 into out_dir and return path"""
    if shutil.which("yt-dlp") is None:
        raise RuntimeError("yt-dlp not available on PATH")
    tmp = tempfile.mkdtemp(prefix="yt_dl_")
    out_template = os.path.join(out_dir, "%(id)s.%(ext)s")
    cmd = ["yt-dlp", "-f", "bestvideo+bestaudio/best", "-o", out_template, url]
    run_cmd(cmd)
    files = list(Path(tmp).glob("*"))
    if not files:
        raise RuntimeError("yt-dlp download produced no file")
    return str(files[0])

def _extract_frames_local(video_path: str, sample_rate_sec: float = 2.0, max_frames: int = 40) -> List[Tuple[float, str]]:
    """
    Extract frames to temp files. Returns list of (timestamp_seconds, frame_path).
    Samples approximately every sample_rate_sec up to max_frames.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_frames / fps if fps else 0
    step_frames = max(1, int(round(fps * sample_rate_sec)))

    extracted = []
    tmpdir = tempfile.mkdtemp(prefix="frames_")
    frame_idx = 0
    saved = 0
    while saved < max_frames and frame_idx < total_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break
        timestamp = frame_idx / fps if fps else 0.0
        fname = os.path.join(tmpdir, f"frame_{saved:04d}.jpg")
        cv2.imwrite(fname, frame)
        extracted.append((timestamp, fname))
        saved += 1
        frame_idx += step_frames
    cap.release()
    return extracted

def _face_embeddings_for_frame(frame_path: str) -> List[np.ndarray]:
    """
    Return list of face embeddings (128-d) for faces found in frame.
    Requires face_recognition.
    """
    if face_recognition is None:
        return []
    img = face_recognition.load_image_file(frame_path)
    locs = face_recognition.face_locations(img, model="hog")
    if not locs:
        return []
    encs = face_recognition.face_encodings(img, known_face_locations=locs)
    return encs

def _blur_score(frame_path: str) -> float:
    # variance of Laplacian (lower -> blurrier). We return normalized score 0..1 where 1=sharp
    img = cv2.imread(frame_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    var = cv2.Laplacian(img, cv2.CV_64F).var()
    # normalize using typical ranges (clamp)
    score = max(0.0, min(1.0, (var - 50.0) / 200.0))
    return score

def compare_videos_frames(original_path: str, candidate_path: str, sample_rate_sec: float = 2.0) -> Dict:
    """
    High level: extract frames for both videos, compute embeddings, match them,
    compute artifact metrics, and produce heuristic deepfake confidence.
    Returns dict with:
      - original_frames, candidate_frames (lists of timestamps & paths)
      - face_matches: list of dicts {orig_ts, cand_ts, similarity}
      - artifact_reports: per-frame blur scores
      - deepfake_confidence: float 0-1 (heuristic)
    """
    # prepare local copies if URLs provided
    def ensure_local(path_or_url):
        if str(path_or_url).startswith("http"):
            # download via yt-dlp into temp (simple)
            tmpfile = tempfile.mktemp(suffix=".mp4")
            cmd = ["yt-dlp", "-f", "best", "-o", tmpfile, path_or_url]
            run_cmd(cmd)
            return tmpfile
        return str(path_or_url)

    orig_local = ensure_local(original_path)
    cand_local = ensure_local(candidate_path)

    orig_frames = _extract_frames_local(orig_local, sample_rate_sec=sample_rate_sec)
    cand_frames = _extract_frames_local(cand_local, sample_rate_sec=sample_rate_sec)

    face_matches = []
    artifact_reports = {"original": [], "candidate": []}

    # prepare embeddings for a subset
    orig_embeddings = []
    for ts, fp in orig_frames:
        emb = _face_embeddings_for_frame(fp)
        orig_embeddings.append({"ts": ts, "path": fp, "emb": emb, "blur": _blur_score(fp)})

    cand_embeddings = []
    for ts, fp in cand_frames:
        emb = _face_embeddings_for_frame(fp)
        cand_embeddings.append({"ts": ts, "path": fp, "emb": emb, "blur": _blur_score(fp)})

    # Match embeddings: for every candidate embedding, find closest original embedding
    total_pairs = 0
    matched_count = 0
    sim_scores = []
    for c in cand_embeddings:
        for c_enc in c["emb"]:
            total_pairs += 1
            best = {"score": 0.0, "orig_ts": None, "cand_ts": c["ts"]}
            for o in orig_embeddings:
                for o_enc in o["emb"]:
                    # cosine similarity via dot / norms or use face_recognition.face_distance
                    if hasattr(np, "dot"):
                        # face_recognition provides distance metric; we convert to similarity
                        dist = np.linalg.norm(np.array(c_enc) - np.array(o_enc))
                        # convert distance to similarity (heuristic): sim = max(0, 1 - dist/0.6)
                        sim = max(0.0, 1.0 - (dist / 0.6))
                    else:
                        sim = 0.0
                    if sim > best["score"]:
                        best["score"] = sim
                        best["orig_ts"] = o["ts"]
            if best["orig_ts"] is not None:
                matched_count += 1
                sim_scores.append(best["score"])
                face_matches.append({"orig_ts": best["orig_ts"], "cand_ts": best["cand_ts"], "score": best["score"]})

    # Artifact signals: average blur difference, unmatched candidate faces etc.
    avg_orig_blur = float(np.mean([o["blur"] for o in orig_embeddings]) if orig_embeddings else 0.0)
    avg_cand_blur = float(np.mean([c["blur"] for c in cand_embeddings]) if cand_embeddings else 0.0)

    # Heuristic deepfake score:
    # - many face matches with high similarity -> lower deepfake likelihood
    # - mismatched faces, low sim, or high artifact differences -> higher deepfake likelihood
    if total_pairs == 0:
        deepfake_confidence = 0.5  # inconclusive
    else:
        match_rate = matched_count / total_pairs
        avg_sim = float(np.mean(sim_scores)) if sim_scores else 0.0
        blur_diff = abs(avg_orig_blur - avg_cand_blur)
        # compute heuristic: higher when match_rate low, avg_sim low, blur_diff high
        score = (1.0 - match_rate) * 0.6 + (1.0 - avg_sim) * 0.3 + min(1.0, blur_diff) * 0.1
        deepfake_confidence = float(max(0.0, min(1.0, score)))

    return {
        "original_frames": [{"ts": o[0], "path": o[1]} for o in orig_frames],
        "candidate_frames": [{"ts": c[0], "path": c[1]} for c in cand_frames],
        "face_matches": face_matches,
        "matched_count": matched_count,
        "total_pairs": total_pairs,
        "avg_orig_blur": avg_orig_blur,
        "avg_cand_blur": avg_cand_blur,
        "deepfake_confidence": deepfake_confidence,
        "notes": "This is a heuristic indicator; not definitive proof of deepfake."
    }

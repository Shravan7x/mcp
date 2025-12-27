# main.py
import asyncio
import argparse
import json
from pathlib import Path
from typing import Optional

from detector import DeepfakeDetector
from transcribe_compare_auto import transcribe_and_compare
# async AI analyzer
from ai_analyzer import analyze_misinfo_with_ai

# optional extras (may throw if modules missing - we handle that)
try:
    from yt_utils import extract_video_id_from_url, fetch_video_metadata
except Exception:
    extract_video_id_from_url = None
    fetch_video_metadata = None

try:
    from frame_compare import compare_videos_frames
except Exception:
    compare_videos_frames = None

try:
    from report_generator import build_final_report, generate_human_report
except Exception:
    build_final_report = None
    generate_human_report = None


def ensure_uploads_dir():
    p = Path("./uploads")
    p.mkdir(exist_ok=True)


def find_local_original(video_id: str) -> Optional[str]:
    uploads = Path("./uploads")
    media_exts = ["*.mp4", "*.mkv", "*.mov", "*.webm", "*.avi"]

    if uploads.exists() and uploads.is_dir():
        # prefer files starting with video_id
        if video_id:
            for ext in media_exts:
                for p in uploads.glob(ext):
                    if p.name.startswith(video_id):
                        return str(p)
        # fallback: pick latest media in uploads
        files = []
        for ext in media_exts:
            files.extend(list(uploads.glob(ext)))
        if files:
            latest = max(files, key=lambda p: p.stat().st_mtime)
            return str(latest)

    # project root check for original.*
    root = Path(".")
    for ext in media_exts:
        for p in root.glob(f"original{ext[1:]}"):
            return str(p)

    return None


async def main():
    parser = argparse.ArgumentParser(description="Deepfake Detection System (full audit)")
    parser.add_argument("--video", "-v", required=True, help="YouTube video URL")
    parser.add_argument("--output", "-o", default="report.json", help="Output file for deepfake analysis")
    parser.add_argument("--misinfo", "-m", default="misinfo_report.json", help="Transcript comparison output JSON")
    parser.add_argument("--whisper-model", "-w", default="whisper-large-v3-turbo", help="Whisper model name/size (e.g. whisper-large-v3-turbo or small)")
    parser.add_argument("--ai-analysis", action="store_true", help="Run AI analysis (verdict + summary) after transcript comparison")
    parser.add_argument("--full-audit", action="store_true", help="Run metadata fetch + frame analysis + final report generation")
    parser.add_argument("--sample-rate", type=float, default=2.5, help="Frame sampling rate in seconds for frame analysis")
    args = parser.parse_args()

    ensure_uploads_dir()

    print("\n" + "=" * 60)
    print("DEEPFAKE & MISINFORMATION DETECTION")
    print("=" * 60)

    try:
        detector = DeepfakeDetector()
        report = await detector.analyze(args.video)

        # Save core report
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        # Print summary
        print("\n" + "=" * 60)
        print("ANALYSIS COMPLETE")
        print("=" * 60)
        print(f"\nVideo: {report.get('video_url', args.video)}")
        print(f"Risk Level: {str(report.get('risk_level', 'N/A')).upper()}")
        print(f"Confidence: {report.get('confidence', 0):.0%}")
        print(f"Similar Videos: {report.get('similar_videos_count', 0)}")

        if report.get("indicators"):
            print("\nRed Flags:")
            for indicator in report.get("indicators", []):
                print(f"  - {indicator}")

        print("\nRecommendations:")
        for rec in report.get("recommendations", []):
            print(f"  - {rec}")

        if report.get("top_similar_videos"):
            print("\nTop Similar Videos:")
            for i, video in enumerate(report.get("top_similar_videos", [])[:3], 1):
                print(f"  {i}. {video.get('title')}")
                print(f"     Similarity: {video.get('similarity', 0):.0%} | {video.get('url')}")

        print(f"\n[OK] Full report saved to: {args.output}")

        # ------------------ Automatic transcript comparison ------------------
        top_candidates = report.get("top_similar_videos", [])
        if not top_candidates:
            print("No similar videos found — skipping transcript comparison.")
            return 0

        candidate = top_candidates[0]
        candidate_url = candidate.get("url") or f"https://youtube.com/watch?v={candidate.get('video_id')}"
        print(f"\nUsing top similar video for transcript comparison:\n{candidate_url}")

        # Try to find user-uploaded file
        video_id = report.get("video_id") or ""
        local_original = find_local_original(video_id)

        if local_original:
            print(f"Found local uploaded original: {local_original}")
            original_source = local_original
        else:
            print("No local original found in ./uploads or project root — falling back to the input YouTube URL as original")
            original_source = args.video

        # Run transcript diff (Groq by default if model starts with 'whisper-')
        print("\nTranscribing and comparing transcripts (this may take a bit)...")
        misinfo = transcribe_and_compare(original=original_source, candidate=candidate_url, whisper_model=args.whisper_model)

        # Save transcript comparison
        with open(args.misinfo, "w", encoding="utf-8") as f:
            json.dump(misinfo, f, indent=2, ensure_ascii=False)

        print(f"\n[OK] Misinformation transcript comparison saved to: {args.misinfo}")

        # ------------------ Optional AI analysis step (async call) ------------------
        ai_analysis = {}
        if args.ai_analysis:
            try:
                print("\nRunning AI analysis on the misinfo comparison (verdict + summary)...")
                ai_analysis = await analyze_misinfo_with_ai(misinfo)
                with open("ai_misinfo_analysis.json", "w", encoding="utf-8") as fh:
                    json.dump(ai_analysis, fh, indent=2, ensure_ascii=False)
                print("[OK] AI analysis saved to: ai_misinfo_analysis.json")
                print("Verdict:", ai_analysis.get("verdict"), "| Confidence:", ai_analysis.get("confidence"))
            except Exception as ex:
                print(f"[ERROR] AI analysis failed: {ex}")
                ai_analysis = {"error": str(ex)}

        # ------------------ Full audit: metadata + frame analysis + final report ------------------
        if args.full_audit:
            print("\nStarting full audit: fetching metadata, comparing frames, and building final report...")

            # Candidate metadata
            candidate_meta = {}
            if extract_video_id_from_url and fetch_video_metadata:
                try:
                    cand_vid = extract_video_id_from_url(candidate_url) or candidate.get("video_id")
                    if cand_vid:
                        candidate_meta = fetch_video_metadata(cand_vid)
                        print("[OK] Candidate metadata fetched")
                except Exception as e:
                    print("[ERROR] Candidate metadata fetch failed:", e)
                    candidate_meta = {"error": str(e)}
            else:
                print("[WARN] yt_utils not available; skipping candidate metadata")

            # Original metadata (if original is a YouTube URL)
            original_meta = {}
            if isinstance(original_source, str) and original_source.startswith("http") and extract_video_id_from_url and fetch_video_metadata:
                try:
                    orig_vid = extract_video_id_from_url(original_source) or None
                    if orig_vid:
                        original_meta = fetch_video_metadata(orig_vid)
                        print("[OK] Original metadata fetched")
                except Exception as e:
                    print("[ERROR] Original metadata fetch failed:", e)
                    original_meta = {"error": str(e)}
            else:
                # if local file, there's no YouTube metadata
                original_meta = {}

            # Frame comparison (may be slow)
            frame_analysis = {}
            if compare_videos_frames:
                try:
                    print("\nComparing frames and computing visual indicators (this can be slow)...")
                    frame_analysis = compare_videos_frames(original_source, candidate_url, sample_rate_sec=args.sample_rate)
                    print("[OK] Frame comparison complete. deepfake_confidence:", frame_analysis.get("deepfake_confidence"))
                except Exception as e:
                    print("[ERROR] Frame comparison failed:", e)
                    frame_analysis = {"error": str(e)}
            else:
                print("[WARN] frame_compare not available; skipping visual analysis")
                frame_analysis = {}

            # Build final merged report
            if build_final_report:
                try:
                    final_report = build_final_report(report, misinfo, ai_analysis, candidate_meta, original_meta, frame_analysis)
                    with open("final_report.json", "w", encoding="utf-8") as fh:
                        json.dump(final_report, fh, indent=2, ensure_ascii=False)
                    print("[OK] Final merged report saved to: final_report.json")
                except Exception as e:
                    print("[ERROR] Failed to build/save final report:", e)
                    final_report = {"error": str(e)}
            else:
                print("[WARN] report_generator not available; cannot build final report")
                final_report = {}

            # Generate human-readable report (markdown) via agent (async)
            if generate_human_report and final_report:
                try:
                    print("\nGenerating human-readable report via agent...")
                    human = await generate_human_report(final_report)
                    markdown = human.get("markdown") or str(human.get("raw", ""))
                    with open("final_report.md", "w", encoding="utf-8") as fh:
                        fh.write(markdown)
                    print("[OK] Human-readable report saved to: final_report.md")
                except Exception as e:
                    print("[ERROR] Human report generation failed:", e)
            else:
                print("[WARN] generate_human_report not available or final_report missing; skipping human report")

        print("=" * 60 + "\n")

    except Exception as e:
        print(f"\n[ERROR] {e}\n")
        return 1

    return 0


if __name__ == "__main__":
    asyncio.run(main())

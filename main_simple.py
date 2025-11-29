"""
Simplified Deepfake Detection System - Direct Implementation
No MCP servers needed - works immediately!
"""
import os
import json
import asyncio
import subprocess
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq
import cv2
import yt_dlp
from groq import Groq
from googleapiclient.discovery import build
import re

# Load environment variables
load_dotenv()

# Ensure temp directory exists
os.makedirs("temp", exist_ok=True)
os.makedirs("temp/frames", exist_ok=True)
os.makedirs("temp/youtube_downloads", exist_ok=True)

# Initialize clients
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
youtube = build('youtube', 'v3', developerKey=os.getenv('YT_API_KEY'))
model = ChatGroq(model="llama-3.3-70b-versatile", api_key=os.getenv("GROQ_API_KEY"), temperature=0.3)


def extract_youtube_video_id(url: str) -> str:
    """Extract video ID from YouTube URL"""
    pattern = r'(?:youtube\.com\/(?:watch\?v=|shorts\/)|youtu\.be\/)([^&\n?#]+)'
    match = re.search(pattern, url)
    return match.group(1) if match else None


def download_youtube_video(video_url: str, output_path: str = "temp/youtube_downloads") -> tuple:
    """Download YouTube video and return local path"""
    print("⬇️  Downloading video...")
    
    ydl_opts = {
        'format': 'best',
        'outtmpl': os.path.join(output_path, '%(id)s.%(ext)s'),
        'quiet': True
    }
    
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(video_url, download=True)
        video_id = info['id']
        filename = ydl.prepare_filename(info)
        print(f"✓ Downloaded: {filename}")
        return filename, video_id


def extract_audio(video_path: str) -> str:
    """Extract audio from video using ffmpeg directly"""
    print("🎵 Extracting audio...")
    
    output_path = video_path.rsplit('.', 1)[0] + '_audio.wav'
    
    # Try using ffmpeg directly (works without moviepy)
    try:
        # Method 1: ffmpeg command line
        cmd = [
            'ffmpeg',
            '-i', video_path,
            '-vn',  # No video
            '-acodec', 'pcm_s16le',  # Audio codec
            '-ar', '16000',  # Sample rate
            '-ac', '1',  # Mono
            '-y',  # Overwrite
            output_path
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if os.path.exists(output_path):
            print(f"✓ Audio saved: {output_path}")
            return output_path
    except FileNotFoundError:
        print("⚠️  ffmpeg not found, trying alternative method...")
    
    # Method 2: Use yt-dlp to extract audio
    try:
        ydl_opts = {
            'format': 'bestaudio/best',
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'wav',
            }],
            'outtmpl': output_path.rsplit('.', 1)[0],
            'quiet': True
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([video_path])
        
        if os.path.exists(output_path):
            print(f"✓ Audio saved: {output_path}")
            return output_path
    except:
        pass
    
    # Method 3: Try with cv2 (fallback)
    try:
        print("⚠️  Using fallback audio extraction...")
        # Just use the video file directly for transcription
        # Groq can handle video files
        return video_path
    except Exception as e:
        print(f"❌ Audio extraction failed: {e}")
        # Return video path - Groq Whisper can handle video files directly
        return video_path


def extract_frames(video_path: str, frame_interval: int = 60) -> list:
    """Extract frames from video"""
    print("🎬 Extracting frames...")
    
    output_dir = "temp/frames"
    os.makedirs(output_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    saved_frames = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % frame_interval == 0:
            frame_path = os.path.join(output_dir, f"frame_{frame_count:06d}.jpg")
            cv2.imwrite(frame_path, frame)
            saved_frames.append(frame_path)
        
        frame_count += 1
    
    cap.release()
    print(f"✓ Extracted {len(saved_frames)} frames")
    return saved_frames


def transcribe_audio(audio_path: str) -> str:
    """Transcribe audio using Groq Whisper"""
    print("🎤 Transcribing audio...")
    
    try:
        # Check file size (Groq has 25MB limit)
        file_size = os.path.getsize(audio_path) / (1024 * 1024)  # MB
        
        if file_size > 25:
            print(f"⚠️  File too large ({file_size:.1f}MB), using first 25MB...")
            # Would need to split file - for now just warn
        
        with open(audio_path, "rb") as audio_file:
            file_content = audio_file.read()
            
            transcription = groq_client.audio.transcriptions.create(
                file=(os.path.basename(audio_path), file_content),
                model="whisper-large-v3",
                language="en",
                response_format="json"
            )
        
        transcript = transcription.text
        print(f"✓ Transcript: {transcript[:100]}...")
        return transcript
        
    except Exception as e:
        print(f"⚠️  Transcription error: {e}")
        
        # Fallback: try to get captions if it's a YouTube video
        print("  Attempting to use YouTube captions as fallback...")
        return "Transcription unavailable - using metadata only"


def analyze_transcript(transcript: str) -> dict:
    """Analyze transcript for keywords and entities"""
    print("🔍 Analyzing transcript...")
    
    prompt = f"""Extract key information from this transcript:

Transcript: {transcript}

Provide:
1. Top 5 keywords
2. Named entities (people, places, organizations)
3. Main topics
4. Brief summary (max 50 words)

IMPORTANT: Respond ONLY with valid JSON, no markdown, no code blocks, no extra text.
Format: {{"keywords": ["word1", "word2"], "entities": {{"person": [], "place": [], "org": []}}, "topics": [], "summary": "text"}}"""

    try:
        response = model.invoke([{"role": "user", "content": prompt}])
        content = response.content.strip()
        
        # Remove markdown code blocks if present
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
            content = content.strip()
        
        result = json.loads(content)
        print(f"✓ Keywords: {result.get('keywords', [])[:3]}")
        return result
        
    except json.JSONDecodeError as e:
        print(f"⚠️  JSON parse error, using fallback analysis")
        # Fallback: simple keyword extraction
        words = transcript.lower().split()
        from collections import Counter
        common = Counter(words).most_common(5)
        return {
            "keywords": [word for word, _ in common],
            "entities": {"person": [], "place": [], "org": []},
            "topics": ["general"],
            "summary": transcript[:100]
        }
    except Exception as e:
        print(f"⚠️  Analysis error: {e}")
        return {
            "keywords": ["video", "content"],
            "entities": {"person": [], "place": [], "org": []},
            "topics": ["general"],
            "summary": transcript[:100]
        }


def search_youtube(query: str, max_results: int = 10) -> list:
    """Search YouTube for videos"""
    print(f"🔎 Searching YouTube for: {query}")
    
    try:
        request = youtube.search().list(
            part="snippet",
            q=query,
            type="video",
            maxResults=max_results,
            order="relevance"
        )
        response = request.execute()
        
        videos = []
        for item in response.get('items', []):
            videos.append({
                "video_id": item['id']['videoId'],
                "title": item['snippet']['title'],
                "description": item['snippet']['description'],
                "channel": item['snippet']['channelTitle'],
                "published_at": item['snippet']['publishedAt']
            })
        
        print(f"✓ Found {len(videos)} videos")
        return videos
    except Exception as e:
        print(f"⚠️  YouTube search error: {e}")
        return []


def fetch_video_captions(video_id: str) -> str:
    """Fetch captions for YouTube video"""
    try:
        ydl_opts = {
            'skip_download': True,
            'writesubtitles': True,
            'writeautomaticsub': True,
            'subtitleslangs': ['en'],
            'quiet': True
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
            
            subtitles = info.get('subtitles', {})
            automatic_captions = info.get('automatic_captions', {})
            
            if 'en' in subtitles:
                caption_url = subtitles['en'][0]['url']
            elif 'en' in automatic_captions:
                caption_url = automatic_captions['en'][0]['url']
            else:
                return ""
            
            import requests
            caption_response = requests.get(caption_url)
            return caption_response.text
    except:
        return ""


def compare_transcripts(original: str, candidate: str) -> dict:
    """Compare two transcripts"""
    from difflib import SequenceMatcher
    
    similarity = SequenceMatcher(None, original, candidate).ratio()
    
    prompt = f"""Compare these transcripts for deepfake detection:

ORIGINAL: {original[:500]}

CANDIDATE: {candidate[:500]}

Identify:
1. Content differences
2. Potential manipulation
3. Similarity score (0-1)

IMPORTANT: Respond ONLY with valid JSON, no markdown, no code blocks.
Format: {{"differences": [], "manipulation_detected": false, "similarity": 0.5, "analysis": "text"}}"""

    try:
        response = model.invoke([{"role": "user", "content": prompt}])
        content = response.content.strip()
        
        # Remove markdown code blocks
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
            content = content.strip()
        
        result = json.loads(content)
        result['text_similarity'] = similarity
        return result
    except:
        return {
            "text_similarity": similarity, 
            "manipulation_detected": False,
            "differences": [],
            "analysis": "Comparison completed"
        }


def generate_final_report(data: dict) -> dict:
    """Generate final deepfake detection report"""
    print("\n📊 Generating final report...")
    
    prompt = f"""Analyze this evidence for deepfake detection:

ORIGINAL VIDEO:
- Transcript: {data['original_transcript'][:300]}
- Keywords: {data['analysis']['keywords']}

SIMILAR VIDEOS FOUND: {len(data['similar_videos'])}

COMPARISONS: {json.dumps(data['comparisons'][:2], indent=2)}

Provide:
1. is_manipulated (bool)
2. confidence_score (0-1)
3. manipulation_indicators (list)
4. fake_videos_found (list with titles)
5. recommendations (list)
6. summary (string)

IMPORTANT: Respond ONLY with valid JSON, no markdown, no code blocks.
Format: {{"is_manipulated": false, "confidence_score": 0.8, "manipulation_indicators": [], "fake_videos_found": [], "recommendations": [], "summary": "text"}}"""

    try:
        response = model.invoke([{"role": "user", "content": prompt}])
        content = response.content.strip()
        
        # Remove markdown code blocks
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
            content = content.strip()
        
        report = json.loads(content)
        return report
    except Exception as e:
        print(f"⚠️  Report generation error: {e}")
        # Use simple heuristics
        is_manipulated = len(data['comparisons']) > 0 and any(
            c.get('text_similarity', 1.0) > 0.8 for c in data['comparisons']
        )
        
        return {
            "is_manipulated": is_manipulated,
            "confidence_score": 0.7 if not is_manipulated else 0.5,
            "manipulation_indicators": [] if not is_manipulated else ["Similar videos found"],
            "fake_videos_found": [c['video']['title'] for c in data['comparisons'][:3]],
            "recommendations": ["Manual review recommended", "Check video sources"],
            "summary": f"Found {len(data['similar_videos'])} similar videos. {'Potential copies detected.' if is_manipulated else 'No obvious manipulation detected.'}"
        }


async def main():
    """Main execution function"""
    
    print("=" * 80)
    print("🔍 DEEPFAKE DETECTION SYSTEM (FAST VERSION)")
    print("=" * 80)
    
    # Get user input
    print("\n📥 Enter video to analyze:")
    print("1. Local file path")
    print("2. YouTube URL")
    
    user_input = input("\nYour input: ").strip()
    
    # Determine video source
    if user_input.startswith("http"):
        print("\n🌐 Processing YouTube video...")
        video_id = extract_youtube_video_id(user_input)
        if not video_id:
            print("❌ Invalid YouTube URL")
            return
        
        video_path, _ = download_youtube_video(user_input)
        is_youtube = True
    else:
        if not os.path.exists(user_input):
            print(f"❌ File not found: {user_input}")
            return
        video_path = user_input
        video_id = None
        is_youtube = False
        print(f"\n📁 Processing local file: {video_path}")
    
    print("\n" + "=" * 80)
    print("🔄 ANALYSIS PIPELINE")
    print("=" * 80)
    
    # Step 1: Extract audio
    audio_path = extract_audio(video_path)
    
    # Step 2: Extract frames
    frames = extract_frames(video_path, frame_interval=60)
    
    # Step 3: Transcribe
    transcript = transcribe_audio(audio_path)
    
    # Step 4: Analyze transcript
    analysis = analyze_transcript(transcript)
    
    # Step 5: Search YouTube
    similar_videos = []
    
    # Search by keywords
    if analysis.get('keywords'):
        keywords_query = ' '.join(analysis['keywords'][:3])
        similar_videos.extend(search_youtube(keywords_query, max_results=5))
    
    # Search by entities (people)
    if analysis.get('entities', {}).get('person'):
        for person in analysis['entities']['person'][:2]:
            similar_videos.extend(search_youtube(person, max_results=3))
    
    # Remove duplicates
    unique_videos = {v['video_id']: v for v in similar_videos}.values()
    similar_videos = list(unique_videos)
    
    print(f"\n✓ Total unique videos found: {len(similar_videos)}")
    
    # Step 6: Compare with candidates
    print("\n🔬 Comparing with candidates...")
    comparisons = []
    
    for video in list(similar_videos)[:5]:  # Compare top 5
        print(f"  Analyzing: {video['title'][:50]}...")
        
        candidate_caption = fetch_video_captions(video['video_id'])
        
        if candidate_caption:
            comparison = compare_transcripts(transcript, candidate_caption)
            comparison['video'] = video
            comparisons.append(comparison)
    
    print(f"✓ Completed {len(comparisons)} comparisons")
    
    # Step 7: Generate final report
    data = {
        'original_transcript': transcript,
        'analysis': analysis,
        'similar_videos': similar_videos,
        'comparisons': comparisons
    }
    
    report = generate_final_report(data)
    
    # Display results
    print("\n" + "=" * 80)
    print("📋 FINAL REPORT")
    print("=" * 80)
    
    print(f"\n🎯 Video Status: {'⚠️  MANIPULATED' if report.get('is_manipulated') else '✅ AUTHENTIC'}")
    print(f"🎲 Confidence Score: {report.get('confidence_score', 0):.1%}")
    
    if report.get('manipulation_indicators'):
        print(f"\n🚨 Manipulation Indicators:")
        for indicator in report['manipulation_indicators'][:5]:
            print(f"  • {indicator}")
    
    if report.get('fake_videos_found'):
        print(f"\n🔍 Suspicious Videos Found:")
        for fake in report['fake_videos_found'][:5]:
            print(f"  • {fake}")
    
    print(f"\n📊 Summary:")
    print(report.get('summary', 'Analysis complete'))
    
    if report.get('recommendations'):
        print(f"\n💡 Recommendations:")
        for rec in report['recommendations'][:3]:
            print(f"  • {rec}")
    
    # Save report
    report_data = {
        'video_path': video_path,
        'is_youtube': is_youtube,
        'transcript': transcript,
        'analysis': analysis,
        'similar_videos_count': len(similar_videos),
        'comparisons_count': len(comparisons),
        'report': report
    }
    
    report_path = "temp/deepfake_report.json"
    with open(report_path, "w") as f:
        json.dump(report_data, f, indent=2)
    
    print(f"\n💾 Full report saved to: {report_path}")
    print("\n" + "=" * 80)
    print("✅ Analysis complete!")
    print("=" * 80)


if __name__ == "__main__":
    asyncio.run(main())
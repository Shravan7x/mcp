# yt_utils.py
"""
Helpers to fetch YouTube metadata for a given video ID or URL.
Requires: google-api-python-client
"""

import re
from typing import Dict, Optional
from urllib.parse import urlparse, parse_qs
from googleapiclient.discovery import build
from config import YT_API_KEY


def extract_video_id_from_url(url: str) -> Optional[str]:
    # handles common YouTube url forms
    if not url:
        return None
    # shorts
    m = re.search(r"(?:shorts/)([0-9A-Za-z_-]{11})", url)
    if m:
        return m.group(1)
    # watch?v=
    parsed = urlparse(url)
    if parsed.hostname and "youtube" in parsed.hostname:
        qs = parse_qs(parsed.query)
        if "v" in qs:
            return qs["v"][0]
    # fallback pattern
    m2 = re.search(r"([0-9A-Za-z_-]{11})$", url)
    if m2:
        return m2.group(1)
    return None


def fetch_video_metadata(video_id: str) -> Dict:
    """
    Uses YouTube Data API v3 to fetch video metadata and channel info.
    Returns a dict with many useful fields (may be missing if API key not configured).
    """
    if not YT_API_KEY:
        raise RuntimeError("YT_API_KEY not configured in config.py or environment")

    yt = build("youtube", "v3", developerKey=YT_API_KEY)
    # get video snippet, statistics, contentDetails
    resp = yt.videos().list(part="snippet,statistics,contentDetails", id=video_id).execute()
    items = resp.get("items", [])
    if not items:
        return {}

    item = items[0]
    snippet = item.get("snippet", {})
    stats = item.get("statistics", {})
    content = item.get("contentDetails", {})

    # channel info
    channel_id = snippet.get("channelId")
    channel_info = {}
    if channel_id:
        try:
            c = yt.channels().list(part="snippet,statistics", id=channel_id).execute()
            if c.get("items"):
                ci = c["items"][0]
                channel_info = {
                    "id": channel_id,
                    "title": ci.get("snippet", {}).get("title"),
                    "description": ci.get("snippet", {}).get("description"),
                    "subscriberCount": ci.get("statistics", {}).get("subscriberCount")
                }
        except Exception:
            channel_info = {}

    metadata = {
        "video_id": video_id,
        "title": snippet.get("title"),
        "description": snippet.get("description"),
        "publishedAt": snippet.get("publishedAt"),
        "channel": snippet.get("channelTitle"),
        "channel_id": channel_id,
        "categoryId": snippet.get("categoryId"),
        "tags": snippet.get("tags", []),
        "thumbnails": snippet.get("thumbnails", {}),
        "duration": content.get("duration"),
        "viewCount": int(stats.get("viewCount", 0)) if stats.get("viewCount") else None,
        "likeCount": int(stats.get("likeCount", 0)) if stats.get("likeCount") else None,
        "commentCount": int(stats.get("commentCount", 0)) if stats.get("commentCount") else None,
        "dislikeCount": None,  # deprecated
        "channel_info": channel_info,
        "raw": item
    }
    return metadata

# config.py
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()  # reads .env in project root if present

GROQ_API_KEY = os.getenv("GROQ_API_KEY") or ""
YT_API_KEY = os.getenv("YT_API_KEY") or ""

TEMP_DIR = Path("./temp")
TEMP_DIR.mkdir(exist_ok=True)

# detector.py
import re
from datetime import datetime
from typing import List

# Core imports
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from groq import Groq
from googleapiclient.discovery import build
import ffmpeg
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from difflib import SequenceMatcher

from config import GROQ_API_KEY, YT_API_KEY
from state import AgentState


class DeepfakeDetector:
    """Main detection system."""

    def __init__(self):
        self.groq = Groq(api_key=GROQ_API_KEY)
        self.llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=GROQ_API_KEY,
            temperature=0,
        )
        self.youtube = build("youtube", "v3", developerKey=YT_API_KEY)
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.workflow = self._build_workflow()

    def _build_workflow(self):
        """Build the analysis workflow."""
        workflow = StateGraph(AgentState)

        workflow.add_node("extract_video_id", self.extract_video_id_node)
        workflow.add_node("get_metadata", self.get_metadata_node)
        workflow.add_node("search_similar", self.search_similar_node)
        workflow.add_node("compare", self.compare_node)
        workflow.add_node("analyze", self.analyze_node)
        workflow.add_node("report", self.report_node)

        workflow.set_entry_point("extract_video_id")
        workflow.add_edge("extract_video_id", "get_metadata")
        workflow.add_edge("get_metadata", "search_similar")
        workflow.add_edge("search_similar", "compare")
        workflow.add_edge("compare", "analyze")
        workflow.add_edge("analyze", "report")
        workflow.add_edge("report", END)

        return workflow.compile()

    # ---------- Helper methods ----------

    def extract_video_id(self, url: str) -> str | None:
        """Extract YouTube video ID from URL."""
        patterns = [
            r"(?:shorts/)([0-9A-Za-z_-]{11})",
            r"(?:v=|\/)([0-9A-Za-z_-]{11})",
            r"(?:embed\/)([0-9A-Za-z_-]{11})",
            r"^([0-9A-Za-z_-]{11})$",
        ]
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1)
        return None

    def calculate_similarity(self, text1: str, text2: str) -> float:
        """Calculate text similarity."""
        try:
            tfidf = self.vectorizer.fit_transform([text1, text2])
            return float(cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0])
        except Exception:
            return SequenceMatcher(None, text1.lower(), text2.lower()).ratio()

    def extract_numbers(self, text: str) -> List[str]:
        """Extract numbers from text."""
        return re.findall(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b", text)

    def _generate_recommendations(self, risk_level: str) -> list[str]:
        """Generate recommendations based on risk level."""
        if risk_level == "high":
            return [
                "High risk detected - verify content with original sources",
                "Check for numerical discrepancies",
                "Report suspicious videos if confirmed fake",
            ]
        elif risk_level == "medium":
            return [
                "Multiple similar videos found",
                "Cross-reference with trusted sources",
                "Review video carefully for authenticity",
            ]
        else:
            return [
                "No significant red flags detected",
                "Video appears to be original or properly attributed",
            ]

    # ---------- Workflow node methods ----------

    def extract_video_id_node(self, state: AgentState) -> AgentState:
        """Extract video ID from URL."""
        print("\n[1/6] Extracting video ID...")
        video_id = self.extract_video_id(state["video_url"])
        state["video_id"] = video_id
        state["messages"] = [HumanMessage(content=f"Analyzing: {state['video_url']}")]
        print(f"[OK] Video ID: {video_id}")
        return state

    def get_metadata_node(self, state: AgentState) -> AgentState:
        """Get video metadata and transcript."""
        print("\n[2/6] Fetching video metadata...")

        try:
            # Get video details
            request = self.youtube.videos().list(
                part="snippet,contentDetails",
                id=state["video_id"],
            )
            response = request.execute()

            if response["items"]:
                snippet = response["items"][0]["snippet"]
                title = snippet["title"]
                description = snippet["description"]

                # For now, use title + description as "transcript"
                state["transcript"] = f"{title}. {description}"

                print(f"[OK] Title: {title[:50]}...")
                print(f"[OK] Description length: {len(description)} chars")
            else:
                print("[WARN] Video not found")
                state["transcript"] = ""

        except Exception as e:
            print(f"[ERROR] Metadata fetch failed: {str(e)}")
            state["transcript"] = ""

        return state

    def search_similar_node(self, state: AgentState) -> AgentState:
        """Search for similar videos."""
        print("\n[3/6] Searching for similar videos...")

        # Extract keywords from transcript
        words = re.findall(r"\b[a-z]{3,}\b", state["transcript"].lower())
        keywords = " ".join(sorted(set(words), key=words.count, reverse=True)[:5])

        print(f"[OK] Search keywords: {keywords}")

        try:
            request = self.youtube.search().list(
                q=keywords,
                part="snippet",
                maxResults=10,
                type="video",
            )
            response = request.execute()

            results = []
            for item in response.get("items", []):
                results.append(
                    {
                        "video_id": item["id"]["videoId"],
                        "title": item["snippet"]["title"],
                        "description": item["snippet"]["description"],
                        "channel": item["snippet"]["channelTitle"],
                    }
                )

            state["youtube_results"] = results
            print(f"[OK] Found {len(results)} videos")

        except Exception as e:
            print(f"[ERROR] Search failed: {str(e)}")
            state["youtube_results"] = []

        return state

    def compare_node(self, state: AgentState) -> AgentState:
        """Compare with similar videos."""
        print("\n[4/6] Comparing transcripts...")

        original_transcript = state["transcript"]
        matches = []

        for video in state["youtube_results"][:5]:
            # Skip if it's the same video
            if video["video_id"] == state["video_id"]:
                continue

            # Compare title and description
            combined = f"{video['title']}. {video['description']}"
            similarity = self.calculate_similarity(original_transcript, combined)

            if similarity > 0.3:
                matches.append(
                    {
                        "video": video,
                        "similarity": similarity,
                    }
                )

        state["comparison_results"] = {
            "matches": sorted(matches, key=lambda x: x["similarity"], reverse=True),
            "total_compared": len(state["youtube_results"]),
        }

        print(f"[OK] Found {len(matches)} similar videos")
        return state

    def analyze_node(self, state: AgentState) -> AgentState:
        """Analyze for misinformation."""
        print("\n[5/6] Analyzing for misinformation...")

        matches = state["comparison_results"]["matches"]
        transcript = state["transcript"]

        # Extract numbers
        numbers_original = self.extract_numbers(transcript)

        analysis = {
            "risk_level": "low",
            "confidence": 0.5,
            "indicators": [],
            "numbers_found": numbers_original,
        }

        if matches:
            high_similarity = sum(1 for m in matches if m["similarity"] > 0.7)

            if high_similarity > 2:
                analysis["risk_level"] = "medium"
                analysis["confidence"] = 0.7
                analysis["indicators"].append(
                    f"Found {high_similarity} highly similar videos"
                )

            # Check for numerical discrepancies
            for match in matches[:3]:
                numbers_match = self.extract_numbers(match["video"]["description"])
                if numbers_original and numbers_match:
                    if set(numbers_original) != set(numbers_match):
                        analysis["risk_level"] = "high"
                        analysis["confidence"] = 0.8
                        analysis["indicators"].append(
                            "Numerical discrepancies detected"
                        )
                        break

        # Use LLM for deeper analysis if needed
        if matches:
            prompt = f"""Analyze this video for potential misinformation:

Original: {transcript[:300]}

Top similar video found: {matches[0]['video']['title']}
Description: {matches[0]['video']['description'][:200]}

Provide a brief risk assessment (1-2 sentences)."""

            try:
                response = self.llm.invoke([HumanMessage(content=prompt)])
                analysis["llm_assessment"] = response.content
            except Exception:
                analysis["llm_assessment"] = "LLM analysis unavailable"

        state["analysis"] = analysis
        print(f"[OK] Risk level: {analysis['risk_level'].upper()}")

        return state

    def report_node(self, state: AgentState) -> AgentState:
        """Generate final report."""
        print("\n[6/6] Generating report...")

        matches = state["comparison_results"]["matches"]
        analysis = state["analysis"]

        report = {
            "timestamp": datetime.now().isoformat(),
            "video_url": state["video_url"],
            "video_id": state["video_id"],
            "risk_level": analysis["risk_level"],
            "confidence": analysis["confidence"],
            "indicators": analysis["indicators"],
            "similar_videos_count": len(matches),
            "top_similar_videos": [
                {
                    "title": m["video"]["title"],
                    "channel": m["video"]["channel"],
                    "similarity": round(m["similarity"], 2),
                    "url": f"https://youtube.com/watch?v={m['video']['video_id']}",
                }
                for m in matches[:5]
            ],
            "llm_assessment": analysis.get("llm_assessment", "N/A"),
            "recommendations": self._generate_recommendations(
                analysis["risk_level"]
            ),
        }

        state["final_report"] = report
        print("[OK] Report generated")

        return state

    # ---------- Public API ----------

    async def analyze(self, video_url: str) -> dict:
        """Run complete analysis."""
        initial_state: AgentState = {
            "messages": [],
            "video_url": video_url,
            "video_id": "",
            "transcript": "",
            "youtube_results": [],
            "comparison_results": {},
            "analysis": {},
            "final_report": {},
        }

        final_state = await self.workflow.ainvoke(initial_state)
        return final_state["final_report"]

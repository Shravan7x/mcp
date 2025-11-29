# state.py
from typing import TypedDict, Sequence
from langchain_core.messages import BaseMessage


class AgentState(TypedDict):
    """State for the workflow used by the detector."""
    messages: Sequence[BaseMessage]
    video_url: str
    video_id: str
    transcript: str
    youtube_results: list
    comparison_results: dict
    analysis: dict
    final_report: dict

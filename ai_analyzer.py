# ai_analyzer.py
"""
AI-powered analysis of misinfo transcript comparison.

Usage:
    from ai_analyzer import analyze_misinfo_with_ai, analyze_misinfo_with_ai_sync
    analysis = await analyze_misinfo_with_ai(misinfo_dict)   # async
    analysis = analyze_misinfo_with_ai_sync(misinfo_dict)    # sync wrapper

Behavior:
 - Attempts to create an MCP-powered agent if MultiServerMCPClient is available and configured.
 - Otherwise falls back to a direct ChatGroq call.
 - Returns a structured dict with verdict, confidence, summary, impact, recommendations and raw agent output.
"""

import re
import os
import json
import asyncio
from typing import Dict, Any, Optional

# try to import MCP / agent pieces (optional)
try:
    from langchain_mcp_adapters.client import MultiServerMCPClient
    from langgraph.prebuilt import create_react_agent
    MCP_AVAILABLE = True
except Exception:
    MCP_AVAILABLE = False

# ChatGroq fallback
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

from config import GROQ_API_KEY


# -------------------- Robust JSON extraction helper --------------------
def _extract_json_from_text(text: str) -> Optional[str]:
    """
    Try to extract a single JSON object from `text`, handling common agent outputs:
      - strips leading/trailing markdown fences (``` or ```json)
      - finds the first '{' and the matching closing '}' using bracket counting
      - performs small cleanup (remove trailing commas) before a final parse attempt

    Returns the JSON substring if found and parseable (or parseable after minor cleanup),
    otherwise returns None.
    """
    if not text:
        return None

    # 1) Strip common markdown fences and leading/trailing whitespace
    t = re.sub(r"^\s*```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    t = re.sub(r"\s*```\s*$", "", t, flags=re.IGNORECASE)
    t = t.strip()

    # 2) If the agent wrapped the JSON inside a python-style "content='...'" or similar, try to remove that wrapper
    # (remove leading "content=" and trailing metadata after closing backticks)
    # This is permissive — it won't remove legitimate braces.
    m = re.search(r"content\s*=\s*['\"]?(.*)$", t, flags=re.IGNORECASE | re.DOTALL)
    if m:
        # take the remainder (which may still include fences)
        t = m.group(1).strip()
        # strip fences again
        t = re.sub(r"^\s*```(?:json)?\s*", "", t, flags=re.IGNORECASE)
        t = re.sub(r"\s*```\s*$", "", t, flags=re.IGNORECASE)
        t = t.strip()

    # 3) Find the first JSON object by locating the first '{' and matching braces
    start = t.find("{")
    if start == -1:
        return None

    stack = []
    end = None
    for i in range(start, len(t)):
        ch = t[i]
        if ch == "{":
            stack.append("{")
        elif ch == "}":
            if stack:
                stack.pop()
            if not stack:
                end = i
                break

    if end is None:
        return None

    candidate = t[start : end + 1]

    # 4) Try parsing directly; if fails, try tiny cleanup (remove trailing commas)
    try:
        json.loads(candidate)
        return candidate
    except Exception:
        cleaned = re.sub(r",\s*}", "}", candidate)
        cleaned = re.sub(r",\s*\]", "]", cleaned)
        try:
            json.loads(cleaned)
            return cleaned
        except Exception:
            return None


# -------------------- Prompt builder --------------------
def _build_prompt(misinfo: Dict[str, Any]) -> str:
    """
    Build a prompt instructing the AI to return a JSON object with specific fields.
    """
    orig = (misinfo.get("original_transcript", "") or "")[:4500]
    cand = (misinfo.get("candidate_transcript", "") or "")[:4500]
    comp = misinfo.get("comparison", {}) or {}
    matched = comp.get("matched_sentences", [])[:6]
    unmatched = comp.get("unmatched_candidate_sentences", [])[:6]
    num_diff = comp.get("number_differences", {}) or {}

    prompt = f"""
You are an expert misinformation analyst. You will read the provided transcripts and the sentence-level comparison, then:

1) Decide whether the candidate video is likely: REAL (accurate/original), FAKE (contains manipulated or false claims), or INCONCLUSIVE.
2) Provide an explanation (4-5 sentences) supporting the verdict.
3) Summarize the specific misinformation claims (concise bullet list), using evidence (which sentences differ, numeric discrepancies).
4) Assess the likely impact (who is affected, severity: low/medium/high) in 4-5 sentences.
5) Provide 4 recommended actions (e.g., verify sources, flag video, notify platform, publish correction).

IMPORTANT: Output **must be valid JSON only** with the following fields:
  verdict (string), confidence (number 0-1), explanation (string),
  misinformation (list of strings), evidence (list of strings),
  impact (string), recommendations (list of strings), summary (string).

--- ORIGINAL TRANSCRIPT (truncated) ---
{orig}

--- CANDIDATE TRANSCRIPT (truncated) ---
{cand}

--- MATCHED SENTENCES (sample) ---
{json.dumps(matched, indent=2)}

--- UNMATCHED CANDIDATES (sample) ---
{json.dumps(unmatched, indent=2)}

--- NUMBER DIFFERENCES ---
{json.dumps(num_diff, indent=2)}

Produce only the JSON object described above. Do not include prose or markdown fences.
"""
    return prompt


# -------------------- Optional MCP agent creation --------------------
async def _create_mcp_agent() -> Optional[Any]:
    """
    Create an MCP agent if possible; otherwise return None.
    """
    if not MCP_AVAILABLE:
        return None

    try:
        client = MultiServerMCPClient({})
        tools = await client.get_tools()
        model = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY)
        agent = create_react_agent(model, tools)
        return agent
    except Exception:
        return None


# -------------------- Main analyze functions --------------------
def analyze_misinfo_with_ai_sync(misinfo: Dict[str, Any], timeout_seconds: int = 60) -> Dict[str, Any]:
    """
    Synchronous wrapper for convenience. Will call the async analyzer.
    NOTE: Do not call this from inside an already-running event loop.
    """
    return asyncio.run(analyze_misinfo_with_ai(misinfo, timeout_seconds=timeout_seconds))


async def analyze_misinfo_with_ai(misinfo: Dict[str, Any], timeout_seconds: int = 60) -> Dict[str, Any]:
    """
    Analyze `misinfo` (from transcribe_and_compare) with AI and return structured analysis.
    """
    prompt = _build_prompt(misinfo)

    # Try MCP agent first
    agent = await _create_mcp_agent()
    agent_response_text = ""
    used_backend = None

    if agent is not None:
        used_backend = "mcp_agent"
        try:
            result = await agent.ainvoke({"messages": [{"role": "user", "content": prompt}]})
            msgs = result.get("messages") if isinstance(result, dict) else None
            if msgs:
                last = msgs[-1]
                agent_response_text = getattr(last, "content", None) or (last.get("content") if isinstance(last, dict) else str(last))
            else:
                agent_response_text = str(result)
        except Exception as e:
            agent_response_text = f"ERROR from MCP agent: {e}"
    else:
        # Fallback to direct ChatGroq call
        used_backend = "chatgroq_direct"
        try:
            model = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY, temperature=0)
            response = model.invoke([HumanMessage(content=prompt)])
            agent_response_text = getattr(response, "content", None) or str(response)
        except Exception as e:
            agent_response_text = f"ERROR from ChatGroq: {e}"

    analysis: Dict[str, Any] = {
        "backend": used_backend,
        "raw_response": agent_response_text,
    }

    # Try to extract JSON robustly
    json_candidate = _extract_json_from_text(agent_response_text or "")
    if json_candidate:
        try:
            parsed = json.loads(json_candidate)
            analysis.update({
                "verdict": parsed.get("verdict"),
                "confidence": parsed.get("confidence"),
                "explanation": parsed.get("explanation"),
                "misinformation": parsed.get("misinformation", []),
                "evidence": parsed.get("evidence", []),
                "impact": parsed.get("impact", ""),
                "recommendations": parsed.get("recommendations", []),
                "summary": parsed.get("summary", ""),
            })
            return analysis
        except Exception as e:
            analysis["parse_error"] = str(e)

    # Fallback structured result when parsing fails
    analysis.update({
        "verdict": "inconclusive",
        "confidence": 0.5,
        "explanation": "Could not parse structured JSON from the agent; see raw_response",
        "misinformation": [],
        "evidence": [],
        "impact": "",
        "recommendations": [],
        "summary": agent_response_text,
    })

    return analysis

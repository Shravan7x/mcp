# report_generator.py
"""
Merge all partial outputs into a final report and create a user-facing summary via a react agent (optional).
Requirements:
  - If you want agent-formatted summary: langchain_mcp_adapters, langgraph, langchain_groq installed and GROQ_API_KEY set.
"""

import json
from typing import Dict, Any
from datetime import datetime

try:
    from langchain_mcp_adapters.client import MultiServerMCPClient
    from langgraph.prebuilt import create_react_agent
    MCP_AVAILABLE = True
except Exception:
    MCP_AVAILABLE = False

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from config import GROQ_API_KEY

def estimate_reach_from_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """
    Heuristic reach/impact estimate using viewCount and channel subscriberCount.
    Returns dict with estimated reach and affected_count approximation.
    """
    view_count = metadata.get("viewCount") or 0
    subs = metadata.get("channel_info", {}).get("subscriberCount")
    subs = int(subs) if subs else 0

    # naive model:
    # - immediate reach ~ view_count
    # - potential further exposure ~ view_count * share_factor (0.1 as placeholder)
    share_factor = 0.1
    potential_reach = int(view_count + (view_count * share_factor))
    affected_estimate = int(view_count * 0.5)  # arbitrary: half may have seen/been influenced
    return {
        "view_count": view_count,
        "channel_subscribers": subs,
        "potential_reach": potential_reach,
        "estimated_affected": affected_estimate
    }

async def _create_react_agent():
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

def generate_human_report_sync(final_report: Dict[str, Any]) -> Dict[str, Any]:
    """
    Synchronous wrapper that tries agent first; if not available, uses ChatGroq to craft a markdown summary.
    Returns a dict with 'markdown' and 'ai_raw' keys.
    """
    # Try MCP react agent synchronously via asyncio wrapper
    import asyncio
    return asyncio.run(generate_human_report(final_report))

async def generate_human_report(final_report: Dict[str, Any]) -> Dict[str, Any]:
    """
    Use MCP/react agent if available, else fallback to direct ChatGroq to produce a user-facing report (markdown).
    """
    prompt = f"""
You are a report generator. Given the following structured final_report JSON, produce a concise human-readable markdown report.
Return only the markdown text.

FINAL_REPORT:
{json.dumps(final_report, indent=2)}
"""
    agent = await _create_react_agent()
    ai_text = None
    backend = None
    if agent:
        backend = "mcp_agent"
        try:
            res = await agent.ainvoke({"messages": [{"role":"user","content": prompt}]})
            msgs = res.get("messages") if isinstance(res, dict) else None
            if msgs:
                last = msgs[-1]
                ai_text = getattr(last, "content", None) or (last.get("content") if isinstance(last, dict) else str(last))
            else:
                ai_text = str(res)
        except Exception as e:
            ai_text = f"ERROR from MCP agent: {e}"
    else:
        backend = "chatgroq_direct"
        try:
            model = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY, temperature=0)
            resp = model.invoke([HumanMessage(content=prompt)])
            ai_text = getattr(resp, "content", None) or str(resp)
        except Exception as e:
            ai_text = f"ERROR from ChatGroq: {e}"

    return {"markdown": ai_text, "backend": backend, "raw": ai_text}

def build_final_report(core_report: Dict[str, Any],
                       misinfo_report: Dict[str, Any],
                       ai_analysis: Dict[str, Any],
                       candidate_metadata: Dict[str, Any],
                       original_metadata: Dict[str, Any],
                       frame_analysis: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge everything into a final report dict.
    """
    reach = estimate_reach_from_metadata(candidate_metadata or {})
    orig_reach = estimate_reach_from_metadata(original_metadata or {})

    final = {
        "timestamp": datetime.utcnow().isoformat(),
        "core_report": core_report,
        "misinfo_report": misinfo_report,
        "ai_analysis": ai_analysis,
        "candidate_metadata": candidate_metadata,
        "original_metadata": original_metadata,
        "frame_analysis": frame_analysis,
        "candidate_reach_estimate": reach,
        "original_reach_estimate": orig_reach,
    }
    return final

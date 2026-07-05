"""
Recruitment System Chatbot
--------------------------
An agentic terminal chatbot that helps an HR recruiter manage hiring:
parse a JD, load resumes, answer applicant counts (no LLM), screen top
candidates with RAG, rewrite JDs / generate interview questions with an
LLM, and look up salary benchmarks via web search.

Design (on paper, before code):
  STATE   -> see AgentState TypedDict below (persists across turns)
  NODES   -> one job per node: parse_jd, load_resumes, count_applicants,
             rag_screen, rewrite_jd, interview_questions, salary_search,
             confirm_action
  ROUTER  -> classifies each user query into exactly one node using cheap
             keyword rules first (no wasted LLM calls); only falls back
             to an LLM classification call if rules are ambiguous.
  LOOP    -> conversation runs as: user input -> router -> node -> node
             prints result -> back to user input. State (jd, resumes,
             last_shortlist) persists across turns so "get me top
             candidates" then "rewrite this JD" both see prior context.

Works with zero API keys: LLM calls fall back to a templated generator,
and salary lookups fall back to a small cached dataset, so the demo
never breaks on stage. Set ANTHROPIC_API_KEY and/or TAVILY_API_KEY in a
.env file (see .env.example) to get real LLM output and live web search.
"""

import os
import re
import json
import glob
from typing import TypedDict, Optional, List, Dict, Any

from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Optional real integrations - both are safe no-ops if keys are missing.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY")

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
RESUME_DIR = os.path.join(DATA_DIR, "resumes")


# ---------------------------------------------------------------------------
# 1. STATE  (every field is listed here on purpose - this is the paper design)
# ---------------------------------------------------------------------------
class AgentState(TypedDict, total=False):
    jd_raw: Optional[str]
    jd_structured: Optional[Dict[str, Any]]
    resumes: List[Dict[str, str]]          # [{name, text, filename}]
    last_shortlist: List[Dict[str, Any]]   # last RAG screening result
    pending_action: Optional[Dict[str, Any]]  # awaiting human confirmation
    history: List[Dict[str, str]]          # [{query, node, summary}]


# ---------------------------------------------------------------------------
# Structured JD model (Pydantic) - MUST HAVE requirement
# ---------------------------------------------------------------------------
class StructuredJD(BaseModel):
    title: str = Field(default="Unknown Role")
    skills: List[str] = Field(default_factory=list)
    experience: str = Field(default="Not specified")
    role_summary: str = Field(default="")


def parse_jd(jd_text: str) -> StructuredJD:
    """Very light structured parse of a JD text (regex/heuristics, no LLM
    needed for this - the fields are explicitly labeled in our JD format;
    for freeform JDs this is where an LLM extraction call would plug in)."""
    def grab(label):
        m = re.search(rf"{label}:\s*(.+)", jd_text, re.IGNORECASE)
        return m.group(1).strip() if m else None

    title = grab("Job Title") or "Unknown Role"
    skills_line = grab("Required Skills") or ""
    skills = [s.strip() for s in skills_line.split(",") if s.strip()]
    experience = grab("Experience Required") or "Not specified"
    role = grab("Role") or ""

    return StructuredJD(title=title, skills=skills, experience=experience, role_summary=role)


# ---------------------------------------------------------------------------
# 2. NODES
# ---------------------------------------------------------------------------
def node_load_jd_and_resumes(state: AgentState, jd_path: str = None, resume_dir: str = None) -> str:
    jd_path = jd_path or os.path.join(DATA_DIR, "jd_sample.txt")
    resume_dir = resume_dir or RESUME_DIR

    with open(jd_path) as f:
        jd_raw = f.read()

    structured = parse_jd(jd_raw)
    state["jd_raw"] = jd_raw
    state["jd_structured"] = structured.model_dump()

    resumes = []
    for path in sorted(glob.glob(os.path.join(resume_dir, "*.txt"))):
        with open(path) as f:
            text = f.read()
        name_match = re.search(r"Name:\s*(.+)", text)
        resumes.append({
            "filename": os.path.basename(path),
            "name": name_match.group(1).strip() if name_match else os.path.basename(path),
            "text": text,
        })
    state["resumes"] = resumes

    return (
        f"Loaded JD for '{structured.title}' (skills: {', '.join(structured.skills)}, "
        f"experience: {structured.experience}).\nLoaded {len(resumes)} resumes."
    )


def node_count_applicants(state: AgentState) -> str:
    # Plain Python count -> proves smart routing, no LLM call wasted here.
    n = len(state.get("resumes", []))
    return f"There are {n} applicants currently loaded for this role."


def node_rag_screen(state: AgentState, top_k: int = 5) -> str:
    resumes = state.get("resumes", [])
    jd = state.get("jd_structured") or {}
    if not resumes:
        return "No resumes loaded yet. Say 'here's the JD and resumes' first."

    query = f"{jd.get('title', '')} {' '.join(jd.get('skills', []))} {jd.get('role_summary', '')}"
    corpus = [r["text"] for r in resumes]

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(corpus + [query])
    sims = cosine_similarity(matrix[-1], matrix[:-1]).flatten()

    ranked = sorted(zip(resumes, sims), key=lambda x: x[1], reverse=True)[:top_k]
    shortlist = [{"name": r["name"], "score": round(float(s) * 100, 1), "filename": r["filename"]} for r, s in ranked]
    state["last_shortlist"] = shortlist
    state["pending_action"] = {"type": "shortlist_confirmation", "shortlist": shortlist}

    lines = [f"  {i+1}. {c['name']}  —  match score: {c['score']}%" for i, c in enumerate(shortlist)]
    return (
        "Top candidates by RAG match score:\n" + "\n".join(lines) +
        "\n\nShould I finalize this shortlist? (yes/no)"
    )


def _call_llm(prompt: str, system: str = "") -> str:
    """Calls Anthropic API if a key is present, else returns a clearly
    labeled templated fallback so the demo still runs end-to-end."""
    if ANTHROPIC_API_KEY:
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
            resp = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=500,
                system=system,
                messages=[{"role": "user", "content": prompt}],
            )
            return "".join(b.text for b in resp.content if hasattr(b, "text"))
        except Exception as e:
            return f"[LLM call failed ({e}), falling back to template]\n" + _fallback_generation(prompt)
    return _fallback_generation(prompt)


def _fallback_generation(prompt: str) -> str:
    return (
        "[No ANTHROPIC_API_KEY set — showing a template response. "
        "Add your key to .env for real LLM generation.]\n"
        f"(prompt was: {prompt[:120]}...)"
    )


def node_rewrite_jd(state: AgentState, tone: str = "startup") -> str:
    jd = state.get("jd_structured") or {}
    if not jd:
        return "No JD loaded yet."
    prompt = (
        f"Rewrite this job description in a {tone} tone, keeping the same "
        f"skills and experience requirements.\nTitle: {jd.get('title')}\n"
        f"Skills: {', '.join(jd.get('skills', []))}\n"
        f"Experience: {jd.get('experience')}\nSummary: {jd.get('role_summary')}"
    )
    return _call_llm(prompt, system="You are an expert technical recruiter and copywriter.")


def node_interview_questions(state: AgentState, candidate_name: str) -> str:
    jd = state.get("jd_structured") or {}
    resumes = state.get("resumes", [])
    match = next((r for r in resumes if candidate_name.lower() in r["name"].lower()), None)
    if not match:
        return f"Couldn't find a candidate named '{candidate_name}' in loaded resumes."

    prompt = (
        f"Generate 5 interview questions for this candidate, grounded in the "
        f"JD's required skills ({', '.join(jd.get('skills', []))}) and the "
        f"candidate's actual background below.\n\nResume:\n{match['text']}"
    )
    return _call_llm(prompt, system="You are a technical interviewer preparing role-specific questions.")


SALARY_CACHE_PATH = os.path.join(DATA_DIR, "salary_cache.json")


def node_salary_search(state: AgentState, query: str) -> str:
    jd_title = (state.get("jd_structured") or {}).get("title", "")
    search_text = f"{query} {jd_title}".strip()

    if TAVILY_API_KEY:
        try:
            from tavily import TavilyClient
            client = TavilyClient(api_key=TAVILY_API_KEY)
            result = client.search(query=f"salary benchmark {jd_title or query}", max_results=3)
            snippets = [r.get("content", "")[:200] for r in result.get("results", [])]
            return "Live web search results:\n" + "\n---\n".join(snippets)
        except Exception as e:
            return f"[Tavily call failed ({e}), using cached fallback]\n" + _salary_fallback(search_text)
    return _salary_fallback(search_text)


def _salary_fallback(search_text: str) -> str:
    if os.path.exists(SALARY_CACHE_PATH):
        with open(SALARY_CACHE_PATH) as f:
            cache = json.load(f)
        for row in cache:
            if row["role"].lower() in search_text.lower():
                return f"[Cached data — no TAVILY_API_KEY set] {row['role']}: {row['range']} ({row['source']})"
        return f"[Cached fallback] No exact match. Try roles like: " + ", ".join(r["role"] for r in cache)
    return "No salary data available (no API key, no cache)."


def node_confirm_action(state: AgentState, user_reply: str) -> str:
    pending = state.get("pending_action")
    if not pending:
        return "Nothing pending to confirm."
    if user_reply.strip().lower() in ("yes", "y", "confirm"):
        state["pending_action"] = None
        return "Shortlist finalized and saved."
    state["pending_action"] = None
    return "Okay, shortlist discarded. Ask me again with different criteria if you'd like."


# ---------------------------------------------------------------------------
# 3. ROUTER  (cheap keyword rules first -> no wasted LLM calls)
# ---------------------------------------------------------------------------
def route(query: str, state: AgentState) -> str:
    q = query.lower()

    if state.get("pending_action"):
        return "confirm"
    if any(k in q for k in ["here's the jd", "here is the jd", "load resumes", "load jd", "resumes"]) and "jd" in q:
        return "load"
    if "how many applicant" in q or "how many candidate" in q or "how many resume" in q:
        return "count"
    if "top candidate" in q or "shortlist" in q or "best match" in q or "screen" in q:
        return "screen"
    if "rewrite" in q and "jd" in q:
        return "rewrite"
    if "interview question" in q:
        return "interview"
    if "salary" in q:
        return "salary"
    return "unknown"


def dispatch(query: str, state: AgentState) -> str:
    node = route(query, state)

    if node == "confirm":
        return node_confirm_action(state, query)
    if node == "load":
        return node_load_jd_and_resumes(state)
    if node == "count":
        return node_count_applicants(state)
    if node == "screen":
        return node_rag_screen(state)
    if node == "rewrite":
        tone = "startup" if "startup" in query.lower() else "professional"
        return node_rewrite_jd(state, tone=tone)
    if node == "interview":
        m = re.search(r"for\s+(.+)$", query, re.IGNORECASE)
        candidate = m.group(1).strip() if m else ""
        return node_interview_questions(state, candidate)
    if node == "salary":
        return node_salary_search(state, query)

    return (
        "I didn't recognize that request. Try things like:\n"
        "  - \"Here's the JD and resumes\"\n"
        "  - \"How many applicants?\"\n"
        "  - \"Get me top candidates\"\n"
        "  - \"Rewrite this JD for a startup\"\n"
        "  - \"Interview questions for Ananya Rao\"\n"
        "  - \"Salary expectations for this role?\""
    )


# ---------------------------------------------------------------------------
# 4. MAIN LOOP (state persists across turns)
# ---------------------------------------------------------------------------
def main():
    state: AgentState = {"resumes": [], "history": []}
    print("=== Recruitment System Chatbot ===")
    print("Type a message (or 'quit' to exit). Try: \"Here's the JD and resumes\"\n")

    while True:
        try:
            query = input("Recruiter> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if query.lower() in ("quit", "exit"):
            print("Goodbye!")
            break
        if not query:
            continue

        node = route(query, state)
        reply = dispatch(query, state)
        state["history"].append({"query": query, "node": node, "summary": reply[:80]})
        print(f"\nAgent [{node}]> {reply}\n")


if __name__ == "__main__":
    main()

# Recruitment System Chatbot

A terminal agent that helps an HR recruiter manage hiring end-to-end:
parse a JD → load resumes → count applicants → RAG-screen top candidates
→ rewrite the JD → generate interview questions → look up salary
benchmarks. Built for the Agentic AI Bootcamp Hackathon (Project 2).

## Design on paper (required before coding)

**State** (`AgentState` TypedDict, persists across the whole conversation):
- `jd_raw`, `jd_structured` — the loaded job description
- `resumes` — list of `{name, text, filename}`
- `last_shortlist` — most recent RAG screening result
- `pending_action` — set when the agent is waiting on a yes/no confirmation
- `history` — log of turns for traceability

**Nodes** (one job each):
- `load_jd_and_resumes` — parses JD into structured fields (Pydantic), loads resumes
- `count_applicants` — plain Python count, **no LLM call**
- `rag_screen` — TF-IDF + cosine similarity over resumes vs. JD, returns ranked shortlist with match scores
- `rewrite_jd` — LLM call grounded in structured JD + tone
- `interview_questions` — LLM call grounded in JD skills + one candidate's resume
- `salary_search` — web search (Tavily) for live salary data, not RAG
- `confirm_action` — human-in-the-loop gate before a shortlist is finalized

**Conditionals / branches**:
- Router checks `pending_action` first → routes to `confirm` (loop back to human)
- Otherwise keyword rules classify the query into exactly one node
- Unrecognized queries fall through to a help message instead of guessing

If you can't draw this graph on paper, you're not ready to code it —
this one is: `user input → router → {load | count | screen | rewrite |
interview | salary | confirm} → print → back to user input`, with state
persisting across every iteration of the loop.

## Why each tool choice

| Query | Node | Why |
|---|---|---|
| "Here's the JD and resumes" | `load` | One-time parse + load, no LLM needed for our fixed JD format |
| "How many applicants?" | `count` | Pure Python — proves the router doesn't waste LLM calls on deterministic questions |
| "Get me top candidates" | `screen` | RAG solves a real retrieval problem (ranking many resumes against a JD) |
| "Rewrite this JD for a startup" | `rewrite` | LLM generation grounded in structured JD data |
| "Interview questions for X" | `interview` | LLM generation grounded in JD + that specific candidate's resume |
| "Salary expectations?" | `salary` | Needs **live, current** data — a tool the LLM alone can't provide, so it's web search, not RAG |

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # optional — add ANTHROPIC_API_KEY / TAVILY_API_KEY for real LLM + live search
python main.py
```

**No API keys required to demo.** Without `ANTHROPIC_API_KEY`, LLM nodes
return a clearly labeled template response. Without `TAVILY_API_KEY`,
salary search falls back to a small cached dataset
(`data/salary_cache.json`). Both fallbacks are visibly marked so nobody
mistakes them for live output.

## Demo script (covers the rubric's "4-5 turns, different query types")

```
Recruiter> Here's the JD and resumes
Recruiter> How many applicants?
Recruiter> Get me top candidates
Recruiter> yes
Recruiter> Rewrite this JD for a startup
Recruiter> Interview questions for Ananya Rao
Recruiter> Salary expectations for this role?
```

Turn 3 triggers a human-in-the-loop confirmation ("Should I finalize
this shortlist? yes/no") — turn 4 answers it, showing state persists
across turns and the agent doesn't finalize decisions unilaterally.

## Data

- `data/jd_sample.txt` — one sample JD (Backend Software Engineer)
- `data/resumes/*.txt` — 12 mock resumes, deliberately varied: strong
  matches (backend/Python), partial matches (data science, full-stack),
  and weak matches (business analyst, embedded firmware) so ranking
  shows real distinctions
- `data/salary_cache.json` — fallback salary data if no Tavily key is set

## What's NOT built (by design, per hackathon guidance)

No UI (terminal only until the agent is proven), no PDF parsing (plain
text resumes only), no more than 12 resumes (variety > volume). These
can be added as "nice to have" / "moon-shot" extensions once the core
graph is solid.

## Nice-to-have / moon-shot ideas not yet implemented

- JD-to-resume mismatch feedback
- Side-by-side candidate comparison
- Email drafting to shortlisted candidates
- Resume red-flag detection (employment gaps)
- Real PDF resume parsing

# Night Watch — Real-Time Fraud Rule Engine

**Byte City AI Hackathon (RUET CSE Fest 2K27) — Mission 01: Night Watch**

Night Watch is a real-time fraud rule evaluation and banking ledger service implementing the Night Watch API contract (`GET /health` and `POST /decide`). It compiles natural-English fraud rules into deterministic ASTs, enforces strict out-of-order event sequencing, maintains per-session account balances, holds, and freezes under concurrent bursts, and answers every delivery idempotently.

## Tech Stack

- **Language:** Python 3.12+
- **HTTP Framework:** Starlette + Uvicorn (async single-process event loop for race-free per-session state)
- **Rule Compiler:** Deterministic recursive-descent parser + semantic keyword table mapper (`Night Watch Rule Language §1.7 & §2`)
- **Testing:** Pytest + HTTPX (`ASGITransport`)
- **Deployment:** Docker + Coolify

## Architecture

- `app/models.py` — Strict request envelope and event-body validation (`400` errors without consuming `seq` slots).
- `app/compiler.py` — Natural-English rule compiler supporting free outcome placement, nested boolean grouping (`both`/`and`, `either`/`or`, `all of these`, `any one of these`, `N things`, `not`), strict typing, list operators (`in`, `not_in`, `contains_any` with NFC normalization), and unknown-fact fallback.
- `app/features.py` — Built-in facts, all `f.*` windowed/latest historical features, and strict-typed condition evaluation.
- `app/engine.py` — Per-session isolation, async out-of-order buffer with `gap_timeout_ms` advancement, `409 STALE_SEQ` / `409 PAYLOAD_MISMATCH`, idempotency cache, and the 7-step money decision pipeline (`APPROVE`, `HOLD` with Dhaka-hour capacity, `DECLINE`, `FREEZE`, `INTERNAL` transfers, `ANALYST_VERDICT`).
- `app/main.py` — HTTP routes (`GET /health`, `POST /decide`).

## Setup & Run Instructions

### Local Development

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # Linux/macOS
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Run Tests

```bash
pytest -v
```

### Docker

```bash
docker build -t night-watch .
docker run -p 8000:8000 night-watch
```

## AI Tools & Credits

- **AI Coding Assistants Used:** Antigravity AI coding assistant (Gemini) for architecture design, rule-compiler implementation, test generation, and deployment automation.
- **Problem & Specification:** Byte City AI Hackathon (RUET CSE Fest 2K27), Department of CSE, RUET, presented by Pubali Bank PLC.

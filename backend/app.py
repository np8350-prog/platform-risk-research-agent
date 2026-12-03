"""
API layer so the UI can trigger the agent, persist its reports, and
reload them later.

Endpoints:
  POST /api/report          run the agent and return the result    (x-api-key)
  GET  /api/reports         list locally saved reports (local dev)  (x-api-key)
  GET  /api/reports/{id}    fetch one locally saved report          (x-api-key)
  GET  /api/health          liveness check                          (open)

Auth: every endpoint except /api/health needs an x-api-key header equal to
PLATFORM_RISK_API_KEY. On Railway a missing PLATFORM_RISK_API_KEY refuses
those calls (503, fails closed). On a local machine with it unset, calls are
allowed with a warning, so ui/index.html and the test scripts keep working.

CORS: browsers may call this only from the origins in CORS_ALLOWED_ORIGINS
(default: the Groundwork Vercel domain) or a *-nelly15.vercel.app alias;
locally also file:// pages and localhost. Groundwork calls this from its
server, where CORS does not apply; the API key is the real protection.

Groundwork (the production caller) stores its own copy of every report in
Vercel Blob with 12-month retention and never reads reports/. So by
default nothing is written here. Set SAVE_LOCAL_REPORTS=true on a local
machine to keep the old behaviour for the standalone ui/index.html
(Past Reports and PDF export); files older than 12 months are deleted on
startup and on every save. It is ignored on Railway.

LangSmith/LangChain tracing is off unless ENABLE_LANGSMITH_TRACING=true is
set on a local machine. On Railway it is always off, whatever else is set.

Run with:
    uvicorn backend.app:app --reload --port 8000

Then open ui/index.html in a browser (it calls this on localhost:8000).
"""

import json
import logging
import os
import re
import secrets
import time
import uuid
from datetime import datetime

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("platform_risk.api")

ON_RAILWAY = bool(os.getenv("RAILWAY_ENVIRONMENT") or os.getenv("RAILWAY_PROJECT_ID"))

# Must run before LangGraph/LangChain are imported: they read these at import.
if ON_RAILWAY or os.getenv("ENABLE_LANGSMITH_TRACING") != "true":
    for _key in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING"):
        os.environ[_key] = "false"

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agent.graph import build_graph
from agent.state import PLATFORM_RISK_DIMENSIONS

app = FastAPI(title="Platform Risk Research Agent API")

DEFAULT_CORS_ORIGINS = ["https://groundwork-teal-omega.vercel.app"]
# Vercel's per-deployment and branch aliases for the Groundwork project.
CORS_ORIGIN_REGEX = r"https://[a-z0-9-]+-nelly15\.vercel\.app"
# Local only: ui/index.html opened from disk sends Origin "null".
LOCAL_CORS_ORIGIN_REGEX = r"http://(localhost|127\.0\.0\.1)(:\d+)?"


def _cors_origins() -> list[str]:
    raw = os.getenv("CORS_ALLOWED_ORIGINS", "")
    origins = [o.strip().rstrip("/") for o in raw.split(",") if o.strip()] or list(DEFAULT_CORS_ORIGINS)
    if not ON_RAILWAY:
        origins.append("null")
    return origins


app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_origin_regex=CORS_ORIGIN_REGEX if ON_RAILWAY else f"{CORS_ORIGIN_REGEX}|{LOCAL_CORS_ORIGIN_REGEX}",
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "x-api-key"],
)


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """x-api-key must equal PLATFORM_RISK_API_KEY. Fails closed on Railway
    when the key isn't configured; open (with a warning) on a local machine."""
    expected = os.getenv("PLATFORM_RISK_API_KEY", "")
    if not expected:
        if ON_RAILWAY:
            logger.error("PLATFORM_RISK_API_KEY is not set on Railway; refusing the request")
            raise HTTPException(status_code=503, detail="Platform Risk service is not configured.")
        logger.warning("PLATFORM_RISK_API_KEY is not set; allowing the request (local only)")
        return
    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Missing or invalid API key.")

_graph = build_graph()

REPORTS_DIR = "reports"
SAVE_LOCAL_REPORTS = not ON_RAILWAY and os.getenv("SAVE_LOCAL_REPORTS") == "true"
RETENTION_SECONDS = 365 * 24 * 60 * 60  # 12 months


def _purge_old_reports() -> None:
    """Deletes saved report files older than 12 months. Only .json files:
    the sample PDFs in reports/ are not user data."""
    if not os.path.isdir(REPORTS_DIR):
        return
    cutoff = time.time() - RETENTION_SECONDS
    for fname in os.listdir(REPORTS_DIR):
        path = os.path.join(REPORTS_DIR, fname)
        if fname.endswith(".json") and os.path.getmtime(path) < cutoff:
            try:
                os.remove(path)
            except OSError as e:
                logger.warning("Could not delete expired report %s: %s", fname, e)


_purge_old_reports()


class ReportRequest(BaseModel):
    vendor_name: str
    use_case: str
    buyer_context: str


def _save_report(vendor_name: str, use_case: str, buyer_context: str, payload: dict) -> str:
    """Writes the full API response to reports/{id}.json, keyed by the
    report's own id (already generated in synthesis_node), so a saved
    file's filename always matches the id the UI links to."""
    os.makedirs(REPORTS_DIR, exist_ok=True)
    report_id = payload["report"]["id"]

    record = {
        "id": report_id,
        "vendor_name": vendor_name,
        "use_case": use_case,
        "buyer_context": buyer_context,
        "saved_at": datetime.utcnow().isoformat(),
        **payload,
    }

    path = os.path.join(REPORTS_DIR, f"{report_id}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)

    return report_id


@app.post("/api/report", dependencies=[Depends(require_api_key)])
def create_report(req: ReportRequest):
    if not req.vendor_name.strip():
        raise HTTPException(status_code=400, detail="vendor_name is required")

    vendor_name = req.vendor_name.strip()
    use_case = req.use_case.strip()
    buyer_context = req.buyer_context.strip()

    initial_state = {
        "vendor_name": vendor_name,
        "use_case": use_case,
        "buyer_context": buyer_context,
        "research_notes": [],
        "tool_calls_made": [],
        "degraded_reasons": [],
        "dimension_fallbacks": 0,
    }

    try:
        result = _graph.invoke(initial_state)
    except Exception:
        # A failure here means something upstream broke in a way none of
        # the node-level fallbacks caught. Log the real exception; the
        # caller (and the person behind it) gets a plain message.
        logger.exception("Agent run failed for vendor '%s'", vendor_name)
        raise HTTPException(status_code=500, detail="Platform Risk agent run failed. Try again later.")

    if result.get("dimension_fallbacks", 0) >= len(PLATFORM_RISK_DIMENSIONS) or not result.get("report"):
        # Every dimension's model call failed. A report built from six
        # fallbacks would read as a confident "High risk", so send none.
        logger.error("No dimension could be scored for vendor '%s'; returning 503", vendor_name)
        raise HTTPException(
            status_code=503,
            detail="Platform Risk could not score any dimension, so no report was produced. Try again later.",
        )

    payload = {
        "report": result.get("report"),
        "used_cached_watchlist": result.get("used_cached_watchlist", False),
        "tool_calls_made": result.get("tool_calls_made", []),
    }

    if not SAVE_LOCAL_REPORTS:
        payload["saved"] = False
        return payload

    try:
        _purge_old_reports()
        report_id = _save_report(vendor_name, use_case, buyer_context, payload)
        payload["saved"] = True
        payload["report"]["id"] = report_id
    except OSError as e:
        # Saving is a nice-to-have, not the point of the run — if the disk
        # write fails, the person still gets their report back, just a
        # warning that it wasn't persisted.
        logger.warning("Failed to save report to %s/: %s", REPORTS_DIR, e)
        payload["saved"] = False

    return payload


@app.get("/api/reports", dependencies=[Depends(require_api_key)])
def list_reports():
    """Metadata only — id, vendor, verdict, timestamp — so the UI can
    render a picklist without loading every report's full body."""
    if not os.path.isdir(REPORTS_DIR):
        return []

    summaries = []
    for fname in os.listdir(REPORTS_DIR):
        if not fname.endswith(".json"):
            continue
        try:
            with open(os.path.join(REPORTS_DIR, fname), "r", encoding="utf-8") as f:
                record = json.load(f)
            summaries.append({
                "id": record["id"],
                "vendor_name": record.get("vendor_name", "Unknown"),
                "use_case": record.get("use_case", ""),
                "verdict": record["report"]["verdict"],
                "verdict_tone": record["report"]["verdict_tone"],
                "used_cached_watchlist": record.get("used_cached_watchlist", False),
                "saved_at": record.get("saved_at", ""),
                "has_alternatives": bool(record["report"].get("alternatives")),
            })
        except (json.JSONDecodeError, KeyError, OSError) as e:
            logger.warning("Skipping unreadable report file %s: %s", fname, e)
            continue

    summaries.sort(key=lambda r: r["saved_at"], reverse=True)
    return summaries


@app.get("/api/reports/{report_id}", dependencies=[Depends(require_api_key)])
def get_report(report_id: str):
    # Report ids are UUIDs; refuse anything else so the id can't reach
    # outside reports/.
    if not re.fullmatch(r"[0-9a-fA-F-]{36}", report_id):
        raise HTTPException(status_code=404, detail="Report not found")
    path = os.path.join(REPORTS_DIR, f"{report_id}.json")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Report not found")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/health")
def health():
    return {"status": "ok"}

# API Reference

## Endpoints

All endpoints are served by `backend/app.py`. Locally:
`uvicorn backend.app:app --port 8000`. On Railway the start command comes
from `railway.json`: `uvicorn backend.app:app --host 0.0.0.0 --port $PORT`.

**Auth.** Every endpoint except `GET /api/health` needs an `x-api-key`
header equal to the service's `PLATFORM_RISK_API_KEY`. A missing or wrong
key returns `401`. On Railway, if `PLATFORM_RISK_API_KEY` isn't set, those
endpoints return `503` (fail closed). Locally with it unset, calls are
allowed and a warning is logged.

**CORS.** Browsers may call the API only from `CORS_ALLOWED_ORIGINS`
(default `https://groundwork-teal-omega.vercel.app`) or a
`*-nelly15.vercel.app` alias; locally also `file://` pages and localhost.

### `POST /api/report`

Runs the full agent graph and returns a completed report. Saves it to
`reports/{id}.json` only when `SAVE_LOCAL_REPORTS=true` on a local machine.

**Request body:**
```json
{
  "vendor_name": "Retool",
  "use_case": "internal fraud dispute tooling",
  "buyer_context": "fintech company handling customer PII"
}
```
All three fields are required; an empty `vendor_name` returns `400`.

**Response body:**
```json
{
  "report": { ...see PlatformRiskReport shape below... },
  "used_cached_watchlist": true,
  "tool_calls_made": ["watchlist_check: 'retool' hit, loaded 6 cached dimensions"],
  "saved": true
}
```

**Errors:**

| Status | When | `detail` |
|---|---|---|
| `400` | empty `vendor_name` | `vendor_name is required` |
| `401` | missing or wrong `x-api-key` | `Missing or invalid API key.` |
| `503` | all six dimensions fell back (every model call failed); no report is produced | `Platform Risk could not score any dimension, so no report was produced. Try again later.` |
| `503` | on Railway, `PLATFORM_RISK_API_KEY` not set | `Platform Risk service is not configured.` |
| `500` | a failure no node caught | `Platform Risk agent run failed. Try again later.` |

The real exception is always logged on the service; `detail` stays plain.

A run that completes but lost something along the way (framework grounding,
incident evidence, some dimensions, the closing sections) still returns
`200`, with `report.degraded: true` and the reasons in
`report.degraded_reasons`.

### `GET /api/reports`

Lists every saved report, newest first. Returns metadata only, not the
full report body, so the list loads without fetching every report's
content.

```json
[
  {
    "id": "...",
    "vendor_name": "Retool",
    "use_case": "internal fraud dispute tooling",
    "verdict": "Elevated risk",
    "verdict_tone": "warn",
    "used_cached_watchlist": true,
    "saved_at": "2026-08-12T10:00:00",
    "has_alternatives": true
  }
]
```

### `GET /api/reports/{id}`

Returns one saved report in full, the exact same shape `POST /api/report`
returns, plus `vendor_name`, `use_case`, and `buyer_context` at the top
level. Returns `404` if the id doesn't exist.

### `GET /api/health`

Returns `{"status": "ok"}`. Use this to confirm the backend is actually
running before debugging anything else.


## The Report Shape (`PlatformRiskReport`)

Defined in `agent/state.py`. Every field below is present on every
completed report; list fields default to empty rather than being absent.

| Field | Type | Notes |
|---|---|---|
| `id` | string | |
| `created_at` | string | ISO timestamp |
| `subject` | string | e.g. `"Retool: internal fraud dispute tooling"` |
| `summary` | string | One-line summary of the scan |
| `verdict` | string | `"Low risk"` through `"Critical risk"` |
| `verdict_tone` | `"clear" \| "moderate" \| "warn" \| "risk"` | Drives UI color |
| `evidence_review` | object | See below |
| `reality_check` | object | See below |
| `disqualifiers` | array | Empty unless a hard buyer requirement is unmet |
| `patterns` | array of 6 | The six scored dimensions, fixed order |
| `red_flags` | array | Specific findings worth flagging |
| `fix_first` | object | `what`, `with_whom`, `question` |
| `incident_matches` | array | Real precedents from the AI Incident Database, see below |
| `alternatives` | array | Empty unless the verdict warranted a recommendation |
| `degraded` | boolean | True when a step failed or came back empty |
| `degraded_reasons` | array of strings | Plain-language reasons, empty when not degraded |

### `incident_matches[i]` (`IncidentMatch`)

```json
{
  "incident_id": "37",
  "url": "https://incidentdatabase.ai/cite/37",
  "title": "Amazon’s Experimental Hiring Tool Allegedly Displayed Gender Bias in Candidate Rankings",
  "text": "...title, sector, harm domain, risk domain, harm level...",
  "sector": "...",
  "harm_domain": "...",
  "year": "2016",
  "similarity_score": 0.71,
  "confidence": "limited evidence"
}
```
`confidence` comes from the similarity score, not a model: 0.80 or more is
`"strong evidence"`, 0.65 or more `"limited evidence"`, below that
`"inferred"`.

### `patterns[i]` (`PatternResult`)

```json
{
  "name": "Compliance Posture",
  "score": "Pass",
  "score_value": 2,
  "reason": "...",
  "confidence": "strong evidence"
}
```
`score_value` is `0` for Fail, `1` for Risk, `2` for Pass. `confidence` is
one of `strong evidence`, `limited evidence`, `inferred`, `no signal
found`. The six dimensions always appear in this fixed order: Data
Handling Posture, Vendor Stability, Incident History, Community Signal,
Compliance Posture, Integration Risk.

### `evidence_review`

```json
{
  "provided": true,
  "repetition": "...",
  "resolution_pattern": "...",
  "volume": "...",
  "contradiction": "..."
}
```
The four detail fields are `null` if `provided` is `false` (not enough
evidence volume to assess these patterns).

### `reality_check`

```json
{
  "performed": true,
  "findings": [
    {"source": "Trust Center", "finding": "...", "url": "https://..."}
  ],
  "contradicts_stated_framing": "...",
  "note": "..."
}
```
A finding's `url` is `null` unless that exact URL was found in the actual
research notes, it is never invented.

### `disqualifiers[i]`

```json
{
  "condition": "Buyer requires a vendor unlikely to be acquired again, but this vendor has been acquired multiple times.",
  "cost": "Risk of disruption to operations, support quality, and roadmap continuity."
}
```

### `red_flags[i]`

```json
{
  "quote": "Short, specific finding",
  "explanation": "Why it matters for this buyer"
}
```

### `alternatives[i]` (`VendorAlternative`)

```json
{
  "vendor_name": "zylo",
  "verdict": "Elevated risk",
  "verdict_tone": "warn",
  "patterns": [ ...same 6-dimension shape as above... ],
  "comparison": [
    {"dimension": "Vendor Stability", "change": "better", "original_score": "Fail", "alt_score": "Pass"}
  ],
  "why_suggested": "...",
  "stale": true,
  "data_last_updated": "2026-08-11"
}
```
`stale` is true when the cached watchlist research behind this alternative
is older than 30 days (or undated); `data_last_updated` is that date.
`comparison` has one entry per dimension, `change` is `"better"`,
`"worse"`, or `"same"` relative to the rejected vendor, computed
deterministically from the two score values, not written by a model.

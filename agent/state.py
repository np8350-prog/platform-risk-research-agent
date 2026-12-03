"""
Pydantic models defining the Platform Risk report shape.

This schema is intentionally modeled on Groundwork's own diagnostic report
format (verdict, disqualifiers, 6 scored dimensions, red flags, fix-first).
Every Groundwork diagnostic returns this same shape. Matching it here means
this agent's output could slot into Groundwork later with no rework.
"""

from typing import Literal, Optional
from pydantic import BaseModel, Field
from typing import TypedDict, Annotated
import operator


class GraphState(TypedDict):
    # ---- Input, set once at the start ----
    vendor_name: str
    use_case: str            # what the buyer wants to use this platform for
    buyer_context: str        # e.g. "fintech company handling customer PII"

    # ---- Accumulated during the ReAct loop ----
    # operator.add means each node APPENDS to this list instead of
    # overwriting it, so research findings pile up across tool calls.
    research_notes: Annotated[list[str], operator.add]
    tool_calls_made: Annotated[list[str], operator.add]

    # ---- Set once retrieval (RAG) has run ----
    framework_context: str    # relevant excerpts from your book / ControlGap
    incident_matches: list[dict]  # real precedents from the AI Incident Database

    # ---- Honesty about a weakened run ----
    # Each node appends a plain-language reason when a step it depends on
    # failed or came back empty (e.g. embeddings down, so no framework
    # grounding). Copied onto the report as degraded / degraded_reasons.
    degraded_reasons: Annotated[list[str], operator.add]
    # How many of the six dimensions fell back because the model call
    # failed or returned unparseable output. An honest "no signal found"
    # answer from the model does not count. Six means nothing was scored:
    # the graph stops and the API returns 503 instead of a report.
    dimension_fallbacks: int

    # ---- Set by watchlist_check_node, read by the graph's routing edge ----
    # True only on a fresh watchlist hit. Lets the graph skip straight to
    # synthesis instead of running the live ReAct tool loop.
    used_cached_watchlist: bool

    # ---- Set once the agent decides it has enough signal ----
    ready_to_report: bool

    # ---- Final output, set by the last node ----
    report: dict   # will hold a PlatformRiskReport, dumped to dict


VerdictTone = Literal["clear", "moderate", "warn", "risk"]
PatternScore = Literal["Pass", "Risk", "Fail"]


class EvidenceReview(BaseModel):
    provided: bool
    repetition: Optional[str] = None
    resolution_pattern: Optional[str] = None
    volume: Optional[str] = None
    contradiction: Optional[str] = None


class RealityCheckFinding(BaseModel):
    source: str
    finding: str
    url: Optional[str] = None


class RealityCheck(BaseModel):
    performed: bool
    findings: list[RealityCheckFinding] = Field(default_factory=list)
    contradicts_stated_framing: Optional[str] = None
    note: Optional[str] = None


class Disqualifier(BaseModel):
    condition: str
    cost: str


class PatternResult(BaseModel):
    name: str
    score: PatternScore
    score_value: Literal[0, 1, 2]
    reason: str
    # This is the humility layer: how confident is this specific finding?
    confidence: Literal["strong evidence", "limited evidence", "inferred", "no signal found"]


class RedFlag(BaseModel):
    quote: str
    explanation: str


class IncidentMatch(BaseModel):
    """One real precedent from the AI Incident Database, matched by
    semantic similarity to this vendor/use case. confidence here is
    computed deterministically from the similarity score, never guessed
    by an LLM, this is separate from the Incident History dimension's
    own LLM-judged confidence."""
    incident_id: Optional[str] = None
    url: Optional[str] = None   # https://incidentdatabase.ai/cite/<incident_id>
    title: Optional[str] = None
    text: str
    sector: str
    harm_domain: str
    year: str
    similarity_score: float
    confidence: Literal["strong evidence", "limited evidence", "inferred"]

class FixFirst(BaseModel):
    what: str
    with_whom: str
    question: str


class PatternDiff(BaseModel):
    """One dimension's comparison between an alternative and the original
    rejected vendor. Computed deterministically from the two score_values,
    never guessed by an LLM, so it's always accurate even if the written
    explanation text ever drifts."""
    dimension: str
    change: Literal["better", "worse", "same"]
    original_score: PatternScore
    alt_score: PatternScore


class VendorAlternative(BaseModel):
    """A watchlist vendor proposed as a substitute when the evaluated vendor
    scores poorly. Scored on the same six dimensions against the same buyer
    context, so the comparison is apples-to-apples, not just a name drop."""
    vendor_name: str
    verdict: str
    verdict_tone: VerdictTone
    patterns: list[PatternResult]
    comparison: list[PatternDiff] = Field(default_factory=list)
    why_suggested: str
    # Alternatives are scored from cached watchlist research. stale is True
    # when that research is older than the watchlist staleness limit (or
    # undated), so the buyer knows the comparison rests on old data.
    stale: bool = False
    data_last_updated: Optional[str] = None


class PlatformRiskReport(BaseModel):
    """The full report a completed graph run produces."""
    id: str
    created_at: str
    subject: str          # e.g. "Zapier AI Actions, customer support automation"
    summary: str
    verdict: str           # "Low risk" | "Moderate risk" | "High risk"
    verdict_tone: VerdictTone
    evidence_review: EvidenceReview
    reality_check: RealityCheck
    disqualifiers: list[Disqualifier] = Field(default_factory=list)
    patterns: list[PatternResult]   # exactly 6, same rule as Groundwork
    red_flags: list[RedFlag] = Field(default_factory=list)
    fix_first: FixFirst
    # Real precedents from the AI Incident Database, matched to this
    # vendor/use case. Separate from patterns; this is evidence attached
    # to the report, not a 7th scored dimension.
    incident_matches: list[IncidentMatch] = Field(default_factory=list)
    # Only populated when the verdict is bad enough to warrant alternatives
    # (Elevated risk or worse, or any disqualifier present). Empty list for
    # a clean report; nothing else about the report format changes.
    alternatives: list[VendorAlternative] = Field(default_factory=list)
    # True when the run completed but something it relies on failed or came
    # back empty (framework grounding, incident evidence, some dimensions,
    # the closing sections). degraded_reasons says what, in plain language.
    degraded: bool = False
    degraded_reasons: list[str] = Field(default_factory=list)


# The six dimensions this agent scores, in the fixed order they must
# always appear in a report's `patterns` list.
PLATFORM_RISK_DIMENSIONS = [
    "Data Handling Posture",
    "Vendor Stability",
    "Incident History",
    "Community Signal",
    "Compliance Posture",
    "Integration Risk",
]
"""
Runs the whole graph once against a real vendor (live APIs, small cost) and
prints what matters for checking a run: verdict, fallbacks, degraded
reasons, incident matches, the Incident History dimension and alternatives.
"""

import logging

from agent.graph import build_graph

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

graph = build_graph()

result = graph.invoke({
    "vendor_name": "Eightfold AI",
    "use_case": "AI-powered candidate screening and hiring recommendations",
    "buyer_context": "mid-size company hiring for corporate roles",
    "research_notes": [],
    "tool_calls_made": [],
    "framework_context": "",
    "incident_matches": [],
    "degraded_reasons": [],
    "dimension_fallbacks": 0,
    "used_cached_watchlist": False,
    "ready_to_report": False,
    "report": {},
})

report = result["report"]

print("\n=== RUN ===")
print(f"Used cached watchlist: {result.get('used_cached_watchlist', False)}")
print(f"Dimension fallbacks: {result.get('dimension_fallbacks', 0)} of 6")
print(f"Framework context: {len(result.get('framework_context', ''))} chars")
if not report:
    print("No report: every dimension fell back. The API would answer 503.")
    raise SystemExit(1)

print(f"Verdict: {report['verdict']} ({report['verdict_tone']})")
print(f"Degraded: {report['degraded']}")
for reason in report["degraded_reasons"]:
    print(f"  - {reason}")

print("\n=== DIMENSIONS ===")
for p in report["patterns"]:
    print(f"- {p['name']}: {p['score']} ({p['confidence']})")

print("\n=== INCIDENT MATCHES ON REPORT ===")
for m in report.get("incident_matches", []):
    print(f"- [{m['incident_id']}] {m['title']}")
    print(f"  {m['url']}")
    print(f"  sector: {m['sector']}, year: {m['year']}, "
          f"similarity: {m['similarity_score']}, confidence: {m['confidence']}\n")

print("=== INCIDENT HISTORY DIMENSION ===")
for p in report["patterns"]:
    if p["name"] == "Incident History":
        print(f"Score: {p['score']}")
        print(f"Confidence: {p['confidence']}")
        print(f"Reason: {p['reason']}")

print("\n=== FIX FIRST ===")
print(report["fix_first"]["what"])

print("\n=== ALTERNATIVES ===")
if not report["alternatives"]:
    print("(none: verdict not bad enough, or none could be scored)")
for alt in report["alternatives"]:
    age = f"stale, data from {alt['data_last_updated']}" if alt["stale"] else f"data from {alt['data_last_updated']}"
    print(f"- {alt['vendor_name']}: {alt['verdict']} ({age})")

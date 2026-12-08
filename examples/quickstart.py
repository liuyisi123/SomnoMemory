"""Run from the repository root after installing the package."""
from somnomemory import Engine, Query, TargetPacket, validate_citations
from somnomemory.demo import example_record

engine = Engine(example_record(), posting_width=16)
broad = Query("apnea", (0, 480), k=5)
target = Query("apnea", (80, 320), states=("N2",), modalities=("respiration", "spo2"))

engine.query(broad, executor="reuse")
result = engine.query(target, executor="reuse")
reference = engine.query(target, executor="scan")
assert [r["score"] for r in result["evidence"]] == [r["score"] for r in reference["evidence"]]

packet = TargetPacket.from_result(result, citation_budget=3)
answer = {"citations": [r["evidence_id"] for r in packet.evidence[:3]]}
assert validate_citations(answer, packet) == []
print(result)
print("Target-scoped generation context", packet.context())

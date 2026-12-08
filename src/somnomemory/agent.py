"""Target-scoped packets and validation for a caller-provided language agent."""
from copy import deepcopy
from dataclasses import dataclass


@dataclass(frozen=True)
class TargetPacket:
    status: str
    evidence: tuple[dict, ...]
    citation_budget: int = 3

    @classmethod
    def from_result(cls, result, citation_budget=3):
        if not isinstance(citation_budget, int) or citation_budget < 1:
            raise ValueError("citation_budget must be a positive integer")
        return cls(result["status"], tuple(deepcopy(result["evidence"])), citation_budget)

    def context(self):
        return {"status": self.status, "citation_budget": self.citation_budget,
                "evidence": deepcopy(list(self.evidence))}


def validate_citations(answer: dict, packet: TargetPacket) -> list[str]:
    """Return violations of citation count, target membership, and copied fields.

    Reference-event or clinical correctness requires separate annotations.
    """
    citations = answer.get("citations", [])
    if not isinstance(citations, list) or any(not isinstance(x, str) for x in citations):
        return ["citations must be a list of evidence IDs"]
    errors = []
    if len(citations) > packet.citation_budget or len(set(citations)) != len(citations):
        errors.append("citation budget exceeded or duplicate IDs")
    rows = {r["evidence_id"]: r for r in packet.evidence}
    if any(cid not in rows for cid in citations):
        errors.append("citation outside the target packet")
    claims = answer.get("claims", [])
    if not isinstance(claims, list):
        return errors + ["claims must be a list"]
    for claim in claims:
        if not isinstance(claim, dict):
            errors.append("claim must be an object")
            continue
        cid = claim.get("evidence_id")
        row = rows.get(cid)
        if row is None or cid not in citations:
            errors.append("claim is not linked to a cited target ID")
        elif any(claim.get(key) != row[key] for key in ("event", "state", "start_s", "end_s")):
            errors.append("claim fields differ from the target evidence")
    return errors

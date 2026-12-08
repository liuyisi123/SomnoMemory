"""Regression checks for the packaged research kernels and their public interface."""
import unittest
import numpy as np

from somnomemory import Engine, Query, Record, TargetPacket, validate_citations, CostProfile, LifecycleRouter


class ExecutionTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(12)
        self.record = Record(rng.normal(size=(96, 3)), np.arange(96) % 6,
                             np.ones((96, 2), bool), ("respiration", "spo2"))
        self.engine = Engine(self.record, posting_width=8)

    def compare(self, query, compare_ids=True):
        reference = self.engine.query(query, "scan")
        for route in ("postings", "reuse"):
            result = self.engine.query(query, route)
            self.assertEqual([x["score"] for x in reference["evidence"]],
                             [x["score"] for x in result["evidence"]])
            if compare_ids:
                self.assertEqual([x["evidence_id"] for x in reference["evidence"]],
                                 [x["evidence_id"] for x in result["evidence"]])

    def test_windows_state_sets_and_budgets(self):
        for interval in ((0, 96), (3, 57), (39, 43), (17, 91)):
            for states in ((), ("N2",), ("N1", "N2", "N3"), ("REM", "UNKNOWN")):
                for k in (1, 5, 8, 12):
                    self.compare(Query("apnea", interval, states, ("spo2",), k))

    def test_observation_fallback_and_empty(self):
        observed = self.record.observed.copy()
        observed[20:40] = False
        self.engine.replace_record(Record(self.record.scores, self.record.states, observed,
                                          self.record.modalities, version=1))
        q = Query("hypopnea", (10, 50), modalities=("spo2",))
        self.compare(q)
        self.assertEqual(self.engine.query(q)["executor"], "masked_scan")
        self.assertEqual(self.engine.query(Query("apnea", (20, 40), modalities=("spo2",)))["status"],
                         "no_candidates")
        self.assertEqual(self.engine.query(Query("apnea", (0, 10), modalities=("ecg",)))["status"],
                         "unsupported")

    def test_overlap_refinement_and_snapshot_replacement(self):
        self.engine.query(Query("apnea", (0, 70)), "reuse")
        q = Query("apnea", (30, 90), ("N2",))
        self.assertEqual(self.engine.query(q, "reuse")["executor"], "partial")
        self.compare(q)
        changed = Record(-self.record.scores, self.record.states[::-1], self.record.observed,
                         self.record.modalities, version=2)
        self.engine.replace_record(changed)
        self.compare(q)
        self.assertEqual(self.engine.query(q)["version"], 2)

    def test_tied_scores_and_short_windows(self):
        self.engine.replace_record(Record(np.ones((96, 3)), self.record.states,
                                          self.record.observed, self.record.modalities))
        self.compare(Query("arousal", (3, 7), k=5), compare_ids=False)
        self.compare(Query("arousal", (3, 90), k=5), compare_ids=False)

    def test_snapshot_versions_advance(self):
        before = self.engine.query(Query("apnea", (0, 96)))
        self.engine.replace_record(self.record)
        after = self.engine.query(Query("apnea", (0, 96)))
        self.assertEqual(after["version"], before["version"] + 1)
        self.assertTrue(set(x["evidence_id"] for x in before["evidence"]).isdisjoint(
            x["evidence_id"] for x in after["evidence"]))

    def test_handoff_rejects_history_and_field_changes(self):
        result = self.engine.query(Query("apnea", (0, 96)))
        packet = TargetPacket.from_result(result)
        row = dict(packet.evidence[0])
        self.assertEqual(validate_citations({"citations": [row["evidence_id"]], "claims": [row]}, packet), [])
        row["state"] = "invalid"
        self.assertTrue(validate_citations({"citations": [row["evidence_id"]], "claims": [row]}, packet))
        self.assertTrue(validate_citations({"citations": ["earlier-turn:apnea:99"]}, packet))

    def test_lifecycle_router(self):
        router = LifecycleRouter({"scan": CostProfile(0, 1, 1), "index": CostProfile(5, 1, 0.1)})
        self.assertEqual(router.choose(1), "scan")
        self.assertEqual(router.choose(16), "index")


if __name__ == "__main__":
    unittest.main()

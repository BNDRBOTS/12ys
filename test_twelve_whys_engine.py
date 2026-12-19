
import unittest
from twelve_whys_engine import TwelveWhysEngine, ModelCaller


class TwelveWhysTests(unittest.TestCase):
    def test_reaches_12_with_distinct_chain(self):
        causes = [f"Distinct upstream cause number {i} with mechanism {i}" for i in range(1, 13)]
        it = iter(causes)
        engine = TwelveWhysEngine(lambda prompt: next(it), max_depth=12)
        r = engine.run("System outage")
        self.assertEqual(r.depth, 12)
        self.assertEqual(r.stopped_reason, "max_depth_reached")
        self.assertFalse(r.degraded)

    def test_fallback_after_primary_failure(self):
        def primary(_):
            raise RuntimeError("primary unavailable")

        it = iter([
            "Fallback cause alpha due to upstream dependency",
            "INSUFFICIENT EVIDENCE",
        ])
        fallback = ModelCaller("backup", lambda _: next(it))
        engine = TwelveWhysEngine(primary, [fallback], retries_per_caller=2)
        r = engine.run("System outage")
        self.assertEqual(r.depth, 1)
        self.assertTrue(r.degraded)
        self.assertEqual(r.steps[0].caller_name, "backup")
        self.assertEqual(r.stopped_reason, "insufficient_evidence")
        self.assertGreaterEqual(len(r.errors), 2)

    def test_repition_is_repaired(self):
        outputs = iter([
            "System outage",  # invalid: repeats current
            "A shared dependency failed without redundancy",  # repair
            "INSUFFICIENT EVIDENCE",
        ])
        engine = TwelveWhysEngine(lambda _: next(outputs))
        r = engine.run("System outage")
        self.assertEqual(r.depth, 1)
        self.assertTrue(r.steps[0].repaired)
        self.assertEqual(r.steps[0].answer, "A shared dependency failed without redundancy")

    def test_loop_to_prior_answer_stops_after_failed_repair(self):
        outputs = iter([
            "Dependency A lost power unexpectedly",
            "Dependency B had no redundant supply",
            "Dependency A lost power unexpectedly",  # repeats prior answer
            "Dependency B had no redundant supply",  # repair also repeats prior
        ])
        engine = TwelveWhysEngine(lambda _: next(outputs), max_depth=12)
        r = engine.run("Service failed")
        self.assertEqual(r.depth, 2)
        self.assertTrue(r.stopped_reason.startswith("invalid_step_after_repair:"))

    def test_total_failure_returns_partial_not_fabrication(self):
        calls = {"n": 0}
        def flaky(_):
            calls["n"] += 1
            if calls["n"] == 1:
                return "A real first cause exists in the dependency chain"
            raise TimeoutError("dead")
        engine = TwelveWhysEngine(flaky, retries_per_caller=2)
        r = engine.run("Failure")
        self.assertEqual(r.depth, 1)
        self.assertEqual(r.stopped_reason, "all_callers_failed")

    def test_stops_on_insufficient_evidence_without_counting_step(self):
        engine = TwelveWhysEngine(lambda _: "INSUFFICIENT EVIDENCE")
        r = engine.run("Ambiguous issue")
        self.assertEqual(r.depth, 0)
        self.assertEqual(r.stopped_reason, "insufficient_evidence")

    def test_non_string_output_is_treated_as_caller_failure(self):
        engine = TwelveWhysEngine(lambda _: {"bad": "shape"}, retries_per_caller=1)
        r = engine.run("Problem")
        self.assertEqual(r.depth, 0)
        self.assertEqual(r.stopped_reason, "all_callers_failed")
        self.assertTrue(any("non-string" in e for e in r.errors))

    def test_depth_is_bounded(self):
        engine = TwelveWhysEngine(lambda p: "cause")
        with self.assertRaises(ValueError):
            TwelveWhysEngine(lambda p: "cause", max_depth=13)

    def test_empty_problem_rejected(self):
        engine = TwelveWhysEngine(lambda p: "cause")
        with self.assertRaises(ValueError):
            engine.run("   ")


if __name__ == "__main__":
    unittest.main(verbosity=2)

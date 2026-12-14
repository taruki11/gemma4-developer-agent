import unittest

from gemma4_agent_kit.eval_gate import (
    TaskOutcome,
    evaluate_policy_update,
    exact_mcnemar_two_sided,
)


class EvalGateTests(unittest.TestCase):
    def test_exact_mcnemar_known_values(self) -> None:
        self.assertEqual(exact_mcnemar_two_sided(0, 0), 1.0)
        self.assertAlmostEqual(exact_mcnemar_two_sided(4, 0), 0.125)
        self.assertAlmostEqual(exact_mcnemar_two_sided(6, 0), 0.03125)

    def test_wording_only_edit_gain_returns_hold(self) -> None:
        base = [TaskOutcome(f"t{i}", resolved=(i < 2), edits_attempted=10, edits_accepted=1) for i in range(5)]
        cand = [TaskOutcome(f"t{i}", resolved=(i < 2), edits_attempted=10, edits_accepted=5) for i in range(5)]
        dec = evaluate_policy_update(base, cand)
        self.assertEqual(dec.verdict, "HOLD_INSUFFICIENT_EVIDENCE")
        self.assertEqual(dec.net_delta, 0)
        self.assertGreater(dec.candidate.edit_landing_rate, dec.baseline.edit_landing_rate)

    def test_regression_triggers_rollback(self) -> None:
        base = [TaskOutcome("t1", True, 5, 2), TaskOutcome("t2", True, 5, 2)]
        cand = [TaskOutcome("t1", True, 5, 3), TaskOutcome("t2", False, 5, 3)]
        dec = evaluate_policy_update(base, cand)
        self.assertEqual(dec.verdict, "ROLLBACK")
        self.assertEqual(dec.lost, 1)

    def test_clean_gain_without_losses_is_accepted(self) -> None:
        base = [TaskOutcome("t1", True, 5, 1), TaskOutcome("t2", False, 5, 1)]
        cand = [TaskOutcome("t1", True, 5, 2), TaskOutcome("t2", True, 5, 2)]
        dec = evaluate_policy_update(base, cand)
        self.assertEqual(dec.verdict, "ACCEPT")
        self.assertEqual(dec.gained, 1)
        self.assertEqual(dec.lost, 0)

    def test_mismatched_task_ids_raise(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_policy_update([TaskOutcome("a", True, 1, 1)], [TaskOutcome("b", True, 1, 1)])


if __name__ == "__main__":
    unittest.main()

import unittest

from gemma4_agent_kit.feedback import EditTracker, diagnose_edit_rejection


class FeedbackTests(unittest.TestCase):
    def test_valid_unique_edit_returns_none(self) -> None:
        src = "def f(x):\n    return x + 1\n"
        res = diagnose_edit_rejection(
            path="a.py",
            file_text=src,
            old_text="return x + 1",
            new_text="return x + 2",
        )
        self.assertIsNone(res)

    def test_identical_edit_is_flagged_and_counted(self) -> None:
        src = "x = 1\n"
        tracker = EditTracker()
        r1 = diagnose_edit_rejection(
            path="a.py", file_text=src, old_text="x = 1", new_text="x = 1", tracker=tracker
        )
        r2 = diagnose_edit_rejection(
            path="a.py", file_text=src, old_text="x = 1", new_text="x = 1", tracker=tracker
        )
        self.assertIsNotNone(r1)
        self.assertIsNotNone(r2)
        self.assertEqual(r1.code, "identical_target_replacement")
        self.assertEqual(r2.repeated_count, 2)

    def test_escaping_suspect_and_no_file_leak(self) -> None:
        secret_line = "SECRET_SENTINEL_TOKEN_999"
        src = f"def g():\n    # {secret_line}\n    return 1\n"
        tracker = EditTracker()
        r1 = diagnose_edit_rejection(
            path="mod.py",
            file_text=src,
            old_text="def g():\\n    return 1",
            new_text="def g():\n    return 2",
            tracker=tracker,
        )
        self.assertIsNotNone(r1)
        self.assertTrue(r1.escaping_suspect)
        self.assertEqual(r1.verbatim_match_count, 0)
        self.assertNotIn(secret_line, r1.message)

    def test_ambiguous_match_reports_occurrence_count(self) -> None:
        src = "val = 0\nval = 0\n"
        res = diagnose_edit_rejection(
            path="dup.py", file_text=src, old_text="val = 0", new_text="val = 1"
        )
        self.assertIsNotNone(res)
        self.assertEqual(res.code, "ambiguous_match")
        self.assertEqual(res.verbatim_match_count, 2)


if __name__ == "__main__":
    unittest.main()

import json
import subprocess
import sys
import unittest

from gemma4_agent_kit.demo import run_demo


class DemoTests(unittest.TestCase):
    def test_run_demo_returns_expected_sections(self) -> None:
        out = run_demo()
        self.assertEqual(out["regression_gate"]["wording_only_update"]["verdict"], "HOLD_INSUFFICIENT_EVIDENCE")
        self.assertEqual(out["regression_gate"]["regressing_update"]["verdict"], "ROLLBACK")
        self.assertFalse(out["tool_parser"]["gemma_delimiters_normalized"][0]["degraded"])
        self.assertTrue(out["tool_parser"]["truncated_payload_degraded"][0]["degraded"])

    def test_cli_emits_valid_json(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "gemma4_agent_kit.demo"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertIn("edit_feedback", payload)


if __name__ == "__main__":
    unittest.main()

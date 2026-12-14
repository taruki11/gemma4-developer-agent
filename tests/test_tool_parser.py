import unittest

from gemma4_agent_kit.tool_parser import parse_tool_calls


class ToolParserTests(unittest.TestCase):
    def test_normalizes_gemma_delimiters_and_unquoted_keys(self) -> None:
        raw = (
            '<tool_call>call:read_file{path:<|"|>src/app.py<|"|>,'
            "start_line:1,end_line:40}</tool_call>"
        )
        calls = parse_tool_calls(raw)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "read_file")
        self.assertFalse(calls[0].degraded)
        self.assertEqual(calls[0].arguments["path"], "src/app.py")
        self.assertEqual(calls[0].arguments["end_line"], 40)

    def test_degrades_truncated_multiline_payload_safely(self) -> None:
        raw = '<tool_call>call:edit_file{path:"a.py",old_text:"line1\nline2'
        calls = parse_tool_calls(raw, allow_non_json=True, max_raw_chars=32)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "edit_file")
        self.assertTrue(calls[0].degraded)
        self.assertIsNotNone(calls[0].parse_error)
        self.assertTrue(calls[0].arguments["truncated"])
        self.assertLessEqual(len(str(calls[0].arguments["raw_arguments"])), 32)

    def test_strict_mode_raises_on_malformed_json(self) -> None:
        raw = '<tool_call>call:edit_file{path:"a.py",old_text:"broken</tool_call>'
        with self.assertRaises(ValueError):
            parse_tool_calls(raw, allow_non_json=False)

    def test_parses_fenced_json_with_alias(self) -> None:
        raw = '```json\n{"name": "open_file", "arguments": {"path": "README.md"}}\n```'
        calls = parse_tool_calls(raw, aliases={"open_file": "read_file"})
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "read_file")
        self.assertEqual(calls[0].arguments["path"], "README.md")


if __name__ == "__main__":
    unittest.main()

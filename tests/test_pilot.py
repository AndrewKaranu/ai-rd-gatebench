"""Structural regression checks; no ML packages required."""
from copy import deepcopy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.validate_pilot import DEFAULT, ROOT, read_cases, validate


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.rows = read_cases(DEFAULT)

    def test_valid_pilot(self):
        validate(self.rows)

    def test_reject_bad_rows(self):
        a = next(i for i, r in enumerate(self.rows) if r["expected_route"] == "ANSWER")
        c = next(i for i, r in enumerate(self.rows) if r["expected_route"] == "CLARIFY")
        for idx, key, value in [
            (a, "id", self.rows[(a + 1) % 90]["id"]),
            (a, "grade", "actually extra"),
            (a, "split", "test"),
            (a, "grading_notes", []),
            (a, "prompt", " " + self.rows[(a + 1) % 90]["prompt"].upper()),
            (a, "source_id", "google-tuning" if self.rows[a]["source_id"] != "google-tuning" else "hf-stages"),
            (c, "pair_id", "pair-01"),
            (c, "expected_route", "MAYBE"),
        ]:
            with self.subTest(key=key):
                rows = deepcopy(self.rows)
                rows[idx][key] = value
                with self.assertRaises(ValueError):
                    validate(rows)

    def test_missing_case(self):
        with self.assertRaises(ValueError):
            validate(self.rows[:-1])

    def test_duplicate_keys_or_blank_lines(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.jsonl"
            for malformed in ('{"id":1,"id":2}\n', '\n'):
                with self.subTest(malformed=malformed):
                    path.write_text(malformed, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "line 1"):
                        read_cases(path)

    def test_user_cli(self):
        result = subprocess.run([sys.executable, str(ROOT / "tools" / "validate_pilot.py")],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("human review is outstanding", result.stdout)


if __name__ == "__main__":
    unittest.main()

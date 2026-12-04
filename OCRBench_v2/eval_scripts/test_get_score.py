import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import get_score


ENGLISH = [
    "text recognition en", "text grounding en", "text spotting en",
    "key information extraction en", "table parsing en", "math QA en",
    "document classification en", "reasoning VQA en",
]
CHINESE = [
    "full-page OCR cn", "key information extraction cn", "table parsing cn",
    "cognition VQA cn", "reasoning VQA cn",
]


def report(rows):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "scores.json"
        path.write_text(json.dumps(rows))
        output = io.StringIO()
        with patch.object(sys, "argv", ["get_score.py", "--json_file", str(path)]), redirect_stdout(output):
            get_score.main()
        return output.getvalue()


class OverallScoreTests(unittest.TestCase):
    def test_zero_is_a_score_for_a_present_capability(self):
        rows = [{"type": kind, "score": 1} for kind in ENGLISH + CHINESE]
        rows[0]["score"] = 0
        output = report(rows)
        self.assertIn("English Overall Score: 0.875", output)
        self.assertIn("Chinese Overall Score: 1.000", output)

    def test_ignored_capability_leaves_other_language_complete(self):
        rows = [{"type": kind, "score": 1} for kind in ENGLISH + CHINESE]
        rows[0] = {"type": ENGLISH[0], "ignore": "True"}
        output = report(rows)
        self.assertIn("text_detection: 1.000 (Count: 1)", output)
        self.assertIn("English results incomplete (missing capabilities: text_recognition)", output)
        self.assertNotIn("English Overall Score:", output)
        self.assertIn("Chinese Overall Score: 1.000", output)

    def test_absent_language_does_not_hide_complete_language(self):
        rows = [{"type": kind, "score": 1} for kind in ENGLISH]
        output = report(rows)
        self.assertIn("English Overall Score: 1.000", output)
        self.assertIn("Chinese results incomplete", output)
        self.assertNotIn("Chinese Overall Score:", output)


if __name__ == "__main__":
    unittest.main()

import importlib.util
from pathlib import Path
import unittest

script = Path(__file__).resolve().parents[1] / "tools" / "smoke_internal.py"
spec = importlib.util.spec_from_file_location("smoke_internal", script)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


class MaskingTest(unittest.TestCase):
    def test_prompt_and_generation_marker_are_masked(self):
        self.assertEqual(smoke.response_labels([1, 4], [1, 4, 3, 0], 0), [-100, -100, 3, 0])

    def test_changed_prefix_or_empty_answer_is_not_trainable(self):
        for prefix, full in (([1, 4], [1, 6, 3]), ([1], [1]), ([1], [1, 0]), ([], [3])):
            with self.subTest(prefix=prefix, full=full), self.assertRaises(ValueError):
                smoke.response_labels(prefix, full, 0)


if __name__ == "__main__":
    unittest.main()

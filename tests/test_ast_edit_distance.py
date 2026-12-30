"""CPU regression tests for the proposer AST metric."""

import contextlib
import difflib
import io
import json
import unittest
from unittest.mock import patch

from absolute_zero_reasoner.rewards import code_reward


def reference_distance(left, right):
    def serialize(code):
        tree = code_reward.parse_to_ast(code_reward.format_python_code(code))
        return json.dumps(code_reward.ast_to_dict(tree), sort_keys=True, indent=2)

    return 1.0 - difflib.SequenceMatcher(None, serialize(left), serialize(right)).ratio()


class AstDistanceTest(unittest.TestCase):
    def test_matches_original_metric(self):
        snippets = [
            "def f(x): return x + 1",
            "def f(x):\n    return 1 + x",
            "def f(x): return 'café' if x else '茶'",
            "def f(x):\n" + "    x += 1\n" * 12 + "    return x",
        ]
        compare = code_reward.cached_ast_edit_distance()
        for left in snippets:
            for right in snippets:
                with self.subTest(left=left, right=right):
                    expected = reference_distance(left, right)
                    self.assertEqual(compare(left, right), expected)
                    self.assertEqual(code_reward.ast_edit_distance(left, right), expected)

    def test_cache_lifetime_and_repeated_references(self):
        left, right = "def f(x): return x", "def f(x): return -x"
        with patch.object(
            code_reward, "format_python_code", wraps=code_reward.format_python_code
        ) as render:
            first = code_reward.cached_ast_edit_distance()
            first(left, right)
            first(right, left)
            first(left, left)
            self.assertEqual(render.call_count, 2)

            second = code_reward.cached_ast_edit_distance()
            second(left, right)
            self.assertEqual(render.call_count, 4)

    def test_parse_errors_keep_existing_score(self):
        compare = code_reward.cached_ast_edit_distance()
        with contextlib.redirect_stdout(io.StringIO()), patch.object(
            code_reward, "parse_to_ast", side_effect=SyntaxError("invalid")
        ):
            self.assertEqual(compare("a", "b"), 0.0)
        self.assertEqual(compare("a", "b"), reference_distance("a", "b"))

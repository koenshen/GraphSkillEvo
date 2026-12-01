import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from graphskillevo.early_stop import DevHistory
from graphskillevo.evaluation import SkillEvaluator, compute_score


class ValidationScreenTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.items = [{"id": str(i)} for i in range(12)]
        self.history = DevHistory()
        self.history.observe([{"id": str(i), "hard": int(i >= 4)} for i in range(12)])
        self.adapter = Mock()
        self.evaluator = SkillEvaluator(self.adapter, None, self.directory.name, seed=42)
        self.evaluator._build_eval_env = Mock(return_value=(self.items, 12, self.items))

    def evaluate(self, cutoff, child="child"):
        return self.evaluator.evaluate_screened(child, history=self.history, cutoff_count=cutoff,
                                               out_dir=self.directory.name, batch_size=4)

    def test_cutoff_tie_and_partial_observations(self):
        self.adapter.rollout.side_effect = lambda items, *args, **kw: [
            {"id": item["id"], "hard": 0, "soft": 0.0} for item in reversed(items)
        ]
        result = self.evaluate(8)
        self.assertEqual(self.adapter.rollout.call_count, 1)
        self.assertEqual([r["id"] for r in result.rows], ["0", "1", "2", "3"])
        self.assertEqual((result.n_observed, result.upper_count), (4, 8))
        self.assertFalse(result.complete)
        self.assertIsNone(result.hard)
        self.assertIsNone(result.soft)
        self.history.observe(result.rows)
        self.assertEqual(self.history.counts["4"], (1, 1))
        with (Path(self.directory.name) / "results.jsonl").open() as stream:
            self.assertEqual(list(map(json.loads, stream)), result.rows)

    def test_complete_scores_use_native_metric(self):
        self.history.observe([{"id": "10", "hard": 0}])
        self.adapter.rollout.side_effect = lambda items, *args, **kw: [
            {"id": it["id"], "hard": int(it["id"]) % 2, "soft": (int(it["id"]) % 4) / 7}
            for it in reversed(items)
        ]
        result = self.evaluate(4)
        self.assertTrue(result.complete)
        by_id = {r["id"]: r for r in result.rows}
        expected = compute_score([by_id[it["id"]] for it in self.items])
        self.assertEqual((result.hard, result.soft), expected)
        self.assertEqual(result.to_record()["n"], 12)
        with self.assertRaisesRegex(ValueError, "inputs have changed"):
            self.evaluate(4, child="different")

    def test_missing_duplicate_or_invalid_answers_fail(self):
        first = [{"id": str(i), "hard": 0, "soft": 0.5} for i in range(4)]
        for rows in (first[:-1], [*first[:3], first[0]],
                     [*first[:3], dict(first[3], hard=0.5)],
                     [*first[:3], dict(first[3], soft=float("nan"))]):
            with self.subTest(rows=rows):
                self.adapter.rollout.return_value = rows
                with self.assertRaises(ValueError):
                    self.evaluate(8)

    def test_changed_dev_panel_fails_before_model_calls(self):
        self.items[-1] = {"id": "unrelated"}
        with self.assertRaisesRegex(ValueError, "IDs changed"):
            self.evaluate(8)
        self.adapter.rollout.assert_not_called()

    def test_replay_unobserved_order_ties_follow_original_order(self):
        hist = DevHistory()
        hist.observe([{"id": "1", "hard": 1}, {"id": "2", "hard": 0}])
        keys = [row["id"] for row in hist.order(self.items[:4])]
        self.assertEqual(keys, ["0", "2", "3", "1"])

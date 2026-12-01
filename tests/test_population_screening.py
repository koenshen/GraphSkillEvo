"""Integration coverage for original population selection vs. the two early stops."""

from collections import defaultdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from graphskillevo.config import EvolutionConfig
from graphskillevo.trainer import EvolutionarySkillTrainer
from graphskillevo.types import SkillIndividual


# The first candidate scores below its own parent (11) but beats the fourth
# parent (8). The second candidate can only tie the new cutoff (9).
SEEDS = {"parent-A": 11, "parent-B": 10, "parent-C": 9, "parent-D": 8}
CHILDREN = {"competitive": 10, "tie": 9, "champion": 12, "loser": 0}


class FixedAnswers:
    def __init__(self):
        self.dev_calls = defaultdict(list)

    def setup(self, cfg):
        pass

    def get_dataloader(self):
        return None

    def build_eval_env(self, **kwargs):
        return [{"id": str(i)} for i in range(12)]

    def build_train_env(self, **kwargs):
        return [{"id": "train-1"}, {"id": "train-2"}]

    def rollout(self, items, skill, out_dir, **kwargs):
        training = items[0]["id"].startswith("train")
        if not training:
            self.dev_calls[skill].extend(row["id"] for row in items)
        score = {**SEEDS, **CHILDREN}[skill]
        rows = []
        for item in items:
            hard = 1 if training else int(int(item["id"]) >= 12 - score)
            soft = 0.9 if skill == "tie" and not hard else hard
            rows.append(dict(id=item["id"], hard=hard, soft=soft, agent_ok=True))
        # Native rollout persists its per-ID answers. Return them in a
        # different order to exercise async completion and stable tie breaks.
        path = Path(out_dir) / "results.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(x) + "\n" for x in rows))
        return list(reversed(rows))


def offspring(operators, parents, weights, generation):
    # Reuse a partially rejected skill in generation 1, and both a previously
    # evaluated parent and the rejected skill in every later generation.
    edits = ["competitive", "tie", "champion", "tie"] if generation == 1 else [
        "parent-D", "tie", "loser", "loser"
    ]
    return [
        SkillIndividual(id=f"{generation}:{index}", content=name, origin="mutation",
                        parent_ids=["parent-A"], generation=generation)
        for index, name in enumerate(edits)
    ], []


class PopulationScreeningTests(unittest.TestCase):
    def run_search(self, path, *, screen=False, rho=None):
        cfg = {"env": "searchqa", "out_root": str(path), "seed": 42}
        options = EvolutionConfig(population_size=4, generations=5, train_eval_num=2,
                                  reflection_failure_k=0, selection_early_stop=screen,
                                  train_early_stop=rho is not None,
                                  train_early_stop_rho=rho if rho is not None else 0.75)
        adapter = FixedAnswers()
        trainer = EvolutionarySkillTrainer(cfg, options, adapter, operators=object())
        initial = [SkillIndividual(id=name, content=name, origin="seed") for name in SEEDS]
        with patch("graphskillevo.trainer.configure_models"), \
             patch.object(trainer, "_initialize_population", return_value=initial), \
             patch.object(trainer, "_generate_offspring", side_effect=offspring), \
             patch("builtins.print"):
            summary = trainer.train()
        history = json.loads((path / "history.json").read_text())
        self.assertEqual(summary["best"]["id"], "1:2")
        self.assertEqual((path / "best_skill.md").read_text(), "champion")
        return history, adapter.dev_calls

    def test_full_and_screened_survivors_have_identical_ids_and_exact_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            full, native_calls = self.run_search(root / "full")
            mild, screened_calls = self.run_search(root / "mild", screen=True)
            self.assertEqual((len(full), len(mild)), (5, 5))
            for a, b in zip(full, mild):
                self.assertEqual([(x["id"], x["val_hard"], x["val_soft"]) for x in a["next_population"]],
                                 [(x["id"], x["val_hard"], x["val_soft"]) for x in b["next_population"]])
            self.assertEqual([x["id"] for x in mild[0]["next_population"]],
                             ["1:2", "parent-A", "parent-B", "1:0"])
            for name in SEEDS:  # Initial cutoff and full-cache reuse across generations.
                self.assertEqual(len(screened_calls[name]), 12)
            self.assertEqual(len(native_calls["tie"]), 12)
            self.assertEqual(screened_calls["tie"], ["0", "1", "2", "3"])
            self.assertEqual(len(screened_calls["loser"]), 4)
            self.assertEqual(len(screened_calls["competitive"]), 12)

    def test_both_training_thresholds_keep_the_champion(self):
        with tempfile.TemporaryDirectory() as directory:
            for rho, stop in [(0.5, 3), (0.75, 4)]:
                with self.subTest(rho=rho):
                    history, _ = self.run_search(Path(directory) / str(rho), screen=True, rho=rho)
                    self.assertEqual(len(history), stop)
                    self.assertEqual(history[-1]["generation"], stop)

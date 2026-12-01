import math
import unittest

from graphskillevo.generation_stop import GenerationStopState, observe_generation


class GenerationStopTests(unittest.TestCase):
    def run_five(self, rho):
        # The incoming champion pair-flips five more wins over 17
        # disagreements in generation 1. A fresh losing child in generation 2
        # drains accumulated evidence, and the subsequent generations are flat.
        original = {str(i): int(i < 10) for i in range(21)}
        improved = original.copy()
        for i in range(4, 21):
            improved[str(i)] = 1 - original[str(i)]
        state = GenerationStopState()
        history = []
        for g in range(1, 6):
            if g == 1:
                champion, children = original, [("best", improved), ("unchanged", original)]
            else:
                champion = improved
                children = [("partial", {"0": 0})]
            history.append(observe_generation(state, generation=g, total_generations=5,
                           rho=rho, champion_scores=champion, candidates=children))
        self.assertAlmostEqual(history[0]["max_z"], 5 / math.sqrt(17))
        self.assertEqual([x["flat_generations"] for x in history], [0, 1, 2, 3, 4])
        return history

    def test_earliest_stop_at_generation_boundary(self):
        for rho, expected in ((0.5, 3), (0.75, 4)):
            with self.subTest(rho=rho):
                rows = self.run_five(rho)
                self.assertEqual(next(x["generation"] for x in rows if x["stop"]), expected)
                self.assertFalse(rows[-1]["stop"])

    def test_use_only_observations_and_cache_hit_is_neutral(self):
        row = observe_generation(GenerationStopState(), generation=1, total_generations=5,
                                 rho=0.5, champion_scores={"x": 1, "y": 0, "z": 0},
                                 candidates=[("partial", {"x": 0}), ("cache", None)])
        self.assertEqual(row["candidates"][0], {"id": "partial", "cached": False,
                                                "n": 1, "d": -1, "u": 1, "z": -1.0})
        self.assertEqual(row["candidates"][1]["n"], 0)
        self.assertEqual(row["max_z"], 0.0)
        self.assertEqual(row["flat_generations"], 1)

    def test_cutoff_does_not_force_a_stop_after_recent_progress(self):
        state = GenerationStopState()
        for g in range(1, 4):
            row = observe_generation(state, generation=g, total_generations=5, rho=0.5,
                                     champion_scores={"a": 0, "b": 0},
                                     candidates=[("improving", {"a": 1, "b": 1})])
        self.assertGreater(row["cusum"], 0.0)
        self.assertFalse(row["stop"])


if __name__ == "__main__":
    unittest.main()

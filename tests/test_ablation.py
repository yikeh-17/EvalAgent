import statistics
import unittest
from argparse import Namespace
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.experiments import retrieval_ablation as study
from scripts.pipeline.run_evalagent_pipeline import create_run_directory


class RetrievalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.history = study.kag.read_json(study.REPORTS / "history.json")
        cls.rows, cls.query, _ = study.load_inputs(Namespace(pilot=True, zvec_run=None))

    def test_replay_all_reports(self):
        for name in ("pilot", "full", "zvec"):
            with self.subTest(name=name):
                rows, query, paths = study.load_inputs(Namespace(
                    pilot=name == "pilot", zvec_run=None,
                    scores=study.REPORTS / ("zvec_scores.json" if name == "zvec" else "e5_scores.json")))
                expected = study.kag.read_json(study.REPORTS / f"{name}.json")
                actual = study.compare(list(reversed(rows)), self.history, query)
                inputs = [study.REPORTS / "history.json", *paths]
                self.assertEqual(expected.pop("inputs_sha256"), {p.name: study.digest(p) for p in inputs})
                self.assertEqual(actual, expected)
                counts = actual["random"]["hit_counts"]
                self.assertEqual(len(counts), 100)
                self.assertAlmostEqual(actual["random"]["sample_std"], statistics.stdev(counts) / 100)
                for key in ["embedding_only", "embedding_diverse", "without_kag", "full"]:
                    selected = set(actual[key]["sample_ids"])
                    self.assertEqual(len(selected), 100)
                    hits = sum(self.history["rows"][i][1] for i in selected)
                    self.assertEqual(actual[key]["rate"], hits / 100)

    def test_similarity_tie_does_not_use_labels_or_fusion(self):
        rows = [dict(r, R_i=0, F_i=100, V_i=1) for r in self.rows[:3]]
        first = min(r["sample_id"] for r in rows)
        actual = study.compare(rows, self.history, self.query, k=1, seeds=2)
        self.assertEqual(actual["embedding_only"]["sample_ids"], [first])

    def test_invalid_inputs_fail_closed(self):
        row = self.rows[0]
        for bad in [row, dict(row, sample_id="absent"), dict(self.rows[1], R_i=float("nan")),
                    dict(self.rows[1], query_text="other"), dict(self.rows[1], embedding_model="other")]:
            with self.assertRaises(ValueError):
                study.compare([row, bad], self.history, self.query, k=1)
        with self.assertRaises(ValueError):
            study.compare(self.rows, self.history, self.query, seeds=1)
        with self.assertRaises(ValueError):
            study.compare(self.rows[:2], self.history, self.query, k=3)
        with self.assertRaises(ValueError):
            study.compare([dict(r, question="same") for r in self.rows[:2]], self.history, self.query, k=2)

    def test_zero_is_a_valid_score(self):
        row = {"R_i": 0, "V_i": 0, "relevance_score": 1, "evaluation_value": 1}
        scored, = study.kag.score_candidates([row], {}, {}, {}, study.MODEL)
        self.assertEqual((scored["R_i"], scored["V_i"]), (0, 0))
        self.assertAlmostEqual(scored["F_i"], 0.15 * scored["K_i"], places=5)

    def test_null_ids_do_not_join(self):
        fusion = import_module("scripts.reranking.06_fuse_relevance_value")
        maps = fusion.build_value_maps([{"source_id": None, "pilot_id": None}, {"id": 0}])
        self.assertEqual(fusion.find_value_row({"source_id": None, "pilot_id": None}, *maps)[1], "unmatched")
        self.assertEqual(fusion.find_value_row({"id": 0}, *maps)[1], "id")

    def test_run_directory_is_scoped(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "runs"
            for invalid in ["", ".", "..", "../outside", "/absolute", "nested/id"]:
                with self.assertRaises(ValueError):
                    create_run_directory(root, invalid, False)
            self.assertTrue((create_run_directory(root, "demo", False) / "benchmark").is_dir())


if __name__ == "__main__":
    unittest.main()

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.experiments import held_out as study
from scripts.experiments.discovery_data import OUT, groups_for, split
from scripts.pipeline import run_adaptive as cli
from scripts.pipeline.adaptive import Memory, run_agent
from scripts.pipeline.weight_policy import PRESETS, resolve_weights


class DiscoveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool, cls.labels, cls.profile = study.load()
        cls.groups = {sid: c.group for sid, c in cls.pool.items()}
        cls.test, cls.train = split(cls.groups, 0)
        cls.expected = json.loads((OUT / "results.json").read_text())

    def test_replay_published_study(self):
        self.assertEqual(json.loads(json.dumps(study.study(), allow_nan=False)), self.expected)

    def test_group_links_are_transitive(self):
        rows = {k: dict(question=q, original_id=s, dataset_name="a")
                for k, q, s in [("a", "First?", 0), ("b", "B", 0), ("c", "C", 2),
                                ("d", " C? ", 3), ("e", "Other", 4)]}
        groups = groups_for(rows, dict(a="1", b="2", c="2", d="3", e="4"))
        self.assertEqual(groups, dict(a="a", b="a", c="a", d="a", e="e"))

    def test_no_source_image_or_question_crosses_folds(self):
        rows, _ = study.read_pool()
        images = json.loads((OUT / "images.json").read_text())
        for seed in range(10):
            a, b = split(self.groups, seed)
            self.assertEqual(set(a + b), set(rows))
            for key in (self.groups.get, images.get, lambda i: rows[i].get("original_id"),
                        lambda i: cli.diversity.normalize_text(rows[i]["question"])):
                self.assertFalse((set(map(key, a)) & set(map(key, b))) - {None})

    def test_unrevealed_judgments_cannot_affect_selection(self):
        expected = self.expected["folds"][0]
        for revealed in (0, 20, 30, 40):
            locked = set(expected["orders"]["adaptive"][:revealed])
            changed = {i: [1 - b for b in bits] if i in self.test and i not in locked else bits
                       for i, bits in self.labels.items()}
            run = study.one_fold(self.pool, changed, self.profile, 0, 0, self.train, self.test)
            self.assertEqual(run["validation_errors_at_50"], expected["validation_errors_at_50"])
            for name, order in expected["orders"].items():
                k = max(20, revealed + 10) if name == "adaptive" else 100
                self.assertEqual(run["orders"][name][:k], order[:k])
            if not revealed:
                self.assertNotEqual(run["orders"]["adaptive"][20:50], expected["orders"]["adaptive"][20:50])

    def test_budget_convergence_and_locked_batches(self):
        training = [self.pool[i] for i in self.train]
        test = [self.pool[i] for i in self.test]
        batches = []

        def correct(ids):
            self.assertIsInstance(ids, tuple)
            batches.append(ids)
            return dict.fromkeys(ids, 0)

        run = run_agent(test, study.fit(training, self.labels), PRESETS["diagnosis"], correct, budget=33)
        self.assertEqual([len(b) for b in batches], [20, 10, 3])
        self.assertEqual(len({self.groups[i] for b in batches for i in b}), 33)
        self.assertEqual(run["stop"], "budget")
        run = run_agent(test, study.fit(training, self.labels), PRESETS["diagnosis"], correct, patience=2)
        self.assertEqual((run["tested"], run["stop"]), (30, "no_new_errors"))
        for invalid in (lambda ids: {}, lambda ids: dict.fromkeys(ids, 2)):
            with self.assertRaises(ValueError):
                run_agent(test, study.fit(training, self.labels), PRESETS["fixed"], invalid)
        with self.assertRaises(ValueError):
            run_agent(test, study.fit(training, self.labels), PRESETS["fixed"], correct, budget=200)

    def test_training_and_replay_guards(self):
        training = [self.pool[i] for i in self.train]
        with self.assertRaises(ValueError):
            Memory(training, self.labels)
        with self.assertRaises(ValueError):
            study.fit(training, self.labels).estimate(training[0])
        evaluate = study.replay(self.labels, self.test)
        evaluate(self.test[:2])
        for ids in (self.train[:1], self.test[:1], [self.test[2]] * 2):
            with self.assertRaises(ValueError):
                evaluate(ids)

    def test_weight_policy(self):
        for text, policy in [("Diagnose weaknesses", "diagnosis"), ("Explore unseen tasks", "exploration"),
                             ("general assessment", "general"), ("历史弱点诊断", "diagnosis"),
                             ("未知能力探索", "exploration")]:
            name, weights = resolve_weights("auto", text)
            self.assertEqual(name, policy)
            for actual, expected in zip(weights, PRESETS[policy]):
                self.assertAlmostEqual(actual, expected)
        self.assertEqual(resolve_weights("fixed", "", (1, 2, 1)), ("custom", (0.25, 0.5, 0.25)))
        for args in [(0, 0, 0), (0, -1, 2), (1, float("nan"), 0), (float("inf"), 1, 0)]:
            with self.assertRaises(ValueError):
                resolve_weights("fixed", "", args)

    def test_offline_cli(self):
        with TemporaryDirectory() as root, redirect_stdout(io.StringIO()), patch.object(cli, "invoke") as invoke:
            directory = Path(root) / "run"
            cli.main(["--output-dir", str(directory)])
            invoke.assert_not_called()
            trace = json.loads((directory / "trace.json").read_text())
            self.assertEqual(trace["rounds"], self.expected["folds"][0]["trace"]["rounds"][:4])
            self.assertIn("29 errors in 50", (directory / "report.md").read_text())
            with self.assertRaises(FileExistsError):
                cli.main(["--output-dir", str(directory)])

    def test_live_contract_with_synthetic_judgments(self):
        ids = tuple(self.test[:2])
        judged = [dict(model_key=cli.MODEL, sample_id=sid, is_valid=1, is_correct=j)
                  for j, sid in enumerate(ids)]

        def simulate(script, *args):
            self.assertIn("--disable-prediction-cache", args)
            rows = cli.diversity.read_jsonl(args[args.index("--benchmark") + 1])
            self.assertEqual(tuple(r["sample_id"] for r in rows), ids)
            output = args[args.index("--output-root") + 1] / cli.MODEL / "judging"
            output.mkdir(parents=True)
            (output / f"{cli.MODEL}_llm_judged.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in results))

        for results in [judged, judged[:1], judged * 2, [judged[0], dict(judged[1], is_valid=0)],
                        [judged[0], dict(judged[1], model_key="wrong")]]:
            with TemporaryDirectory() as root, patch.object(cli, "invoke", side_effect=simulate):
                evaluate = cli.live_evaluator(Path(root), self.test)
                if results == judged:
                    self.assertEqual(evaluate(ids), {ids[0]: 1, ids[1]: 0})
                    with self.assertRaises(ValueError):
                        evaluate(ids)
                else:
                    with self.assertRaises(ValueError):
                        evaluate(ids)

    def test_new_request_routes_before_first_batch(self):
        with (TemporaryDirectory() as root, redirect_stdout(io.StringIO()),
              patch.dict("os.environ", {"DASHSCOPE_API_KEY": "mock"}),
              patch.object(cli, "retrieve", return_value=self.pool) as retrieve,
              patch.object(cli, "historical_labels", side_effect=lambda ids: {i: self.labels[i] for i in ids}) as fit,
              patch.object(cli, "live_evaluator", return_value=study.replay(self.labels, self.test)),
              patch.object(cli, "load", side_effect=AssertionError("Live mode accessed replay outcomes"))):
            directory = Path(root) / "new"
            requirement = "Explore unseen capabilities"
            cli.main(["--output-dir", str(directory), "--live", "--requirement", requirement, "--budget", "23"])
            retrieve.assert_called_once_with(requirement, directory.resolve())
            fit.assert_called_once_with(self.train)
            trace = json.loads((directory / "trace.json").read_text())
            self.assertEqual((trace["policy"], trace["tested"]), ("exploration", 23))
            first = [item["id"] for item in trace["rounds"][0]["selections"]]
            self.assertEqual(first, self.expected["folds"][0]["orders"]["exploration"][:20])

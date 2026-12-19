import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.exp2.experiment import Experiment, GROUPS, LINES, fixture, worker, select_parents


@unittest.skipUnless(sys.platform == "linux", "requires Linux seccomp")
class TestOperators(unittest.TestCase):
    def test_fixtures(self):
        for line in LINES:
            self.assertLess(worker(line, fixture(line, 0))["same_edges"], 1)
            self.assertEqual(worker(line, fixture(line, 1))["same_edges"], 1)
            self.assertIn("error", worker(line, fixture(line, 2)))

    def test_forbidden(self):
        for body in ("import os", "return open('data/optimal.json')", "return rng.__class__"):
            self.assertIn("error", worker("mutate", "def mutate(tour,rng): " + body))

    def test_unchanged_baseline(self):
        params = dict(instance="eil51", seed=20, generations=30)
        reference = worker(None, None, **params)
        for line in LINES:
            row = worker(line, fixture(line, 0), **params)
            self.assertEqual(row["best"], reference["best"])


class TestExperiment(unittest.TestCase):
    def test_parents(self):
        pool = [dict(number=i, digest=d, score=1) for i, d in enumerate("aab")]
        self.assertEqual(select_parents(pool, 1), [pool[2]])
        self.assertEqual(select_parents(pool, 2), [pool[0], pool[2]])
        self.assertEqual(select_parents([], 0), [])

    @patch("experiments.exp2.experiment.worker")
    def test_budget_feedback_and_resume(self, mock):
        def fake(line, source, *args, **kw):
            if not kw:
                return dict(digest=str(len(source)))
            if source and kw["seed"] == 40:
                return dict(error="timeout")
            return dict(gap=10, seconds=1)
        mock.side_effect = fake
        with TemporaryDirectory() as folder:
            root = Path(folder)
            exp = Experiment(root, None)
            exp.execute(["crossover"], 1, True)
            self.assertFalse((root / "runs/test").exists())
            requests = [json.loads(p.read_text()) for p in root.glob("crossover/1/*/??.json")]
            self.assertEqual(len(requests), 28)
            self.assertEqual(sum(bool(r["parents"]) for r in requests), 12)
            exp.execute(["crossover"], 1, False)
            summary = json.loads((root / "summary.json").read_text())["crossover/1"]
            for g in GROUPS:
                self.assertEqual(summary["fallbacks"][g], 1)
                self.assertEqual(summary["mean_gap"][g], 10)

    def test_quick_parallel_and_resume(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from threading import Barrier
        from types import SimpleNamespace
        from unittest.mock import Mock
        from experiments.exp2.experiment import fixture

        barrier = Barrier(2)
        client = Mock()

        def reply(**kwargs):
            self.assertEqual(kwargs["max_tokens"], 32768)
            index = barrier.wait(timeout=5)
            message = SimpleNamespace(content=fixture("crossover", index))
            choice = SimpleNamespace(message=message, finish_reason="stop")
            return SimpleNamespace(choices=[choice], usage=None, model="offline")

        create = client.chat.completions.create
        create.side_effect = reply
        log = StringIO()
        with TemporaryDirectory() as folder, redirect_stdout(log):
            root = Path(folder)
            exp = Experiment(root, client, quick=True, jobs=2)
            self.assertEqual(exp.api_jobs, 2500)
            exp.execute(["crossover"], 1, True)
            exp.execute(["crossover"], 1, True)
            self.assertEqual(create.call_count, 6)
            self.assertIn("总进度 6/6", log.getvalue())
            self.assertIn("缓存", log.getvalue())
            self.assertFalse((root / "runs/test").exists())
            for group in GROUPS:
                quality = json.loads((root / "crossover/1" / group / "quality.json").read_text())
                self.assertEqual([r["n"] for r in quality["rounds"]], [2, 4])
                self.assertEqual(quality["legal_rate"], 1)

    def test_sparse_checkpoints(self):
        from ga.core import Action, run
        from ga.tsp import TSP, baseline
        problem = TSP.from_tsplib(Path("data/eil51.tsp"))
        def steps(sparse):
            return [s for s in run(problem, baseline, lambda _: Action(.9, .2),
                                   interval=13, generations=51, checkpoints_only=sparse)
                    if s.state.generation % 13 == 0 or not s.state.remaining]
        self.assertEqual(steps(False), steps(True))

    @patch("experiments.exp2.experiment.worker")
    def test_parallel_formal(self, mock):
        from contextlib import redirect_stdout
        from io import StringIO
        def fake(line, source, *args, **kw):
            if not kw:
                return dict(digest=line + str(len(source)))
            return dict(gap=10, seconds=1)
        mock.side_effect = fake
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            root = Path(folder)
            exp = Experiment(root, None, jobs=2, api_jobs=3)
            exp.execute(LINES, 3, False)
            self.assertEqual(exp.completed, 168)
            self.assertEqual(len(json.loads((root / "summary.json").read_text())), 6)
            for path in root.glob("*/*/Evolved/??.json"):
                self.assertTrue(json.loads(path.read_text())["parents"])

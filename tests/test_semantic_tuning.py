"""Offline threshold tuning tests: no model download, live gateway, or database."""
import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import semantic_tuning as tuning


def scored_pair(index, same, similarity, category="sample"):
    pair = tuning.Pair(f"left {index}", f"right {index}", same, category)
    return tuning.Score(pair, similarity)


def write_pairs(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


class TestOfflineTuning(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.protected = self.root / "test.jsonl"
        write_pairs(self.protected, [
            {"a": "held out one", "b": "held out two", "label": 1},
            {"a": "held out three", "b": "held out four", "label": 0},
        ])
        self.guard = patch.object(tuning, "HELD_OUT", self.protected)
        self.guard.start()
        self.addCleanup(self.guard.stop)
        self.scored = [scored_pair(1, True, .96), scored_pair(2, False, .92)]

    def metadata(self, scores=None, mode="development"):
        return dict(model="hashing", revision="fixture", dimension="512",
                    normalization="ws-v1", source_mode=mode,
                    fingerprint=tuning.fingerprint([s.pair for s in (scores or self.scored)]))

    def test_label_aliases_and_invalid(self):
        for v in [True, 1, "same", "duplicate", "paraphrase", "1"]:
            self.assertTrue(tuning.parse_label(v))
        for v in [False, 0, "different", "0", "not_duplicate"]:
            self.assertFalse(tuning.parse_label(v))
        for v in [None, "", 2, "maybe"]:
            with self.assertRaises(tuning.DataError):
                tuning.parse_label(v)

    def test_supported_input_formats(self):
        rows = [{"a": s.pair.a, "b": s.pair.b, "label": int(s.pair.same)} for s in self.scored]
        for name, body in [
            ("pairs.jsonl", "\n".join(map(json.dumps, rows))),
            ("pairs.json", json.dumps({"pairs": rows})),
            ("pairs.csv", "a,b,label\nleft 1,right 1,1\nleft 2,right 2,0\n"),
        ]:
            with self.subTest(name=name):
                path = self.root / name
                path.write_text(body, encoding="utf-8")
                pairs, dropped = tuning.load_pairs(path)
                self.assertEqual([p.same for p in pairs], [True, False])
                self.assertEqual(dropped, 0)

    def test_duplicate_and_conflicting_pairs(self):
        a, b = [s.pair for s in self.scored]
        reversed_a = tuning.Pair(a.b.upper(), "  " + a.a, True)
        self.assertEqual(tuning.unique_pairs([a,b,reversed_a]), [a,b])
        with self.assertRaises(tuning.DataError):
            tuning.unique_pairs([a,b,tuning.Pair(a.b,a.a,False)])

    def test_reject_single_class_and_self_pair(self):
        with self.assertRaises(tuning.DataError):
            tuning.unique_pairs([self.scored[0].pair])
        with self.assertRaises(tuning.DataError):
            tuning.record_pair({"a":"hi", "b":" HI ", "label":1})

    def test_wilson_sample_size(self):
        self.assertEqual(tuning.min_negatives_for(), 268)
        self.assertGreater(tuning.wilson(0,267)[1], .01)
        self.assertLessEqual(tuning.wilson(0,268)[1], .01)

    def test_metrics_inclusive_threshold_and_undefined_precision(self):
        m = tuning.metrics(self.scored, .92)
        self.assertEqual((m["tp"],m["fp"],m["tn"],m["fn"]), (1,1,0,0))
        self.assertEqual(m["precision"], .5)
        self.assertIsNone(tuning.metrics(self.scored,1)["precision"])

    def test_weak_evidence_keeps_default(self):
        r = tuning.recommend(self.scored)
        self.assertEqual(r["verdict"], "weak_evidence")
        self.assertEqual(r["candidate"], .94)
        self.assertEqual(r["selected"], .95)

    def test_well_supported_synthetic_development_candidate(self):
        # Statistical plumbing only: this is not real model evidence.
        scores = [scored_pair(i, True, .96) for i in range(100)]
        scores += [scored_pair(i+100, False, .85) for i in range(270)]
        r = tuning.recommend(scores)
        self.assertEqual(r["verdict"], "development_candidate")
        self.assertEqual(r["selected"], .90)
        self.assertEqual(r["metrics"]["precision"],1)

    def test_unsafe_near_one_and_strict_exclusion(self):
        r = tuning.recommend([scored_pair(1,True,.99),scored_pair(2,False,.99)])
        self.assertEqual(r["verdict"],"unsafe")
        self.assertIsNone(r["selected"])
        r = tuning.recommend(self.scored,margin=0)
        self.assertGreater(r["candidate"], .92)

    def test_cosine_and_invalid_scores(self):
        self.assertAlmostEqual(tuning.cosine([1e300,0],[1e-300,0]),1)
        self.assertAlmostEqual(tuning.cosine([1,0],[0,1]),0)
        self.assertAlmostEqual(tuning.cosine([1,0],[-1,0]),-1)
        for value in [math.nan, math.inf, -math.inf, 1.01, -1.01, True]:
            with self.assertRaises(tuning.DataError):
                tuning.valid_similarity(value)
        for a,b in [([1,2],[1]), ([0,0],[1,0]), ([math.nan,1],[1,0])]:
            with self.assertRaises(tuning.DataError):
                tuning.cosine(a,b)

    def test_guard_renamed_or_modified_holdout(self):
        scores = [scored_pair(1, True,.96), tuning.Score(
            tuning.Pair(" HELD   OUT ONE ", "new prompt",False), .91)]
        with self.assertRaises(tuning.DataError):
            tuning.make_report(scores,self.metadata(scores))
        fixed = tuning.make_report(scores,self.metadata(scores),fixed=.95)
        self.assertIsNone(fixed["recommendation"])
        self.assertEqual(len(fixed["thresholds"]),1)
        self.assertNotIn("closest_wrong",fixed)

    def test_missing_holdout_fails_closed(self):
        self.protected.unlink()
        with self.assertRaises(tuning.DataError):
            tuning.make_report(self.scored,self.metadata())

    def test_csv_roundtrip_and_bad_values(self):
        path = self.root / "scores.csv"
        tuning.write_scores(path,self.scored,self.metadata())
        self.assertEqual(tuning.load_scores(path),(self.scored,self.metadata()))
        path.write_text(path.read_text().replace("0.95999999999999996","nan"),encoding="utf-8")
        with self.assertRaises(tuning.DataError):
            tuning.load_scores(path)

    def test_fixed_replay_cannot_tune(self):
        path = self.root / "scores.csv"
        tuning.write_scores(path,self.scored,self.metadata(mode="fixed"))
        scored, meta = tuning.load_scores(path)
        with self.assertRaises(tuning.DataError):
            tuning.make_report(scored,meta)

    def test_check_and_replay_exit_codes(self):
        path = self.root / "scores.csv"
        tuning.write_scores(path,self.scored,self.metadata())
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(tuning.main(["--scores-in",str(path),"--check",".92"]),3)
            self.assertEqual(tuning.main(["--scores-in",str(path),"--check",".95"]),0)
            self.assertEqual(tuning.main(["--scores-in",str(path),"--held-out"]),1)
            self.assertEqual(tuning.main(["--scores-in",str(path),"--scores-out",str(path)]),1)


class TestEmbeddingIntegration(unittest.IsolatedAsyncioTestCase):
    async def test_gateway_preprocessing_and_hashing(self):
        from app.embeddings import create_embedder
        embedder = create_embedder("hashing")
        result = await tuning.score_pairs(embedder, [
            tuning.Pair("Cache  data", "Cache data",True),
            tuning.Pair("Cache data","Mountain valley",False),
        ])
        self.assertAlmostEqual(result[0].similarity,1.0)
        self.assertAlmostEqual(result[1].similarity,0.0)

    async def test_bad_embedding_shapes_fail_without_partial_results(self):
        import numpy as np
        class BadEmbedder:
            dim = 2
            async def embed(self, texts):
                return np.array([1.,0.])
        with self.assertRaises(tuning.EmbeddingError):
            await tuning.score_pairs(BadEmbedder(),[tuning.Pair("a","b",True)])

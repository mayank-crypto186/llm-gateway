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
        # Pin the synthetic fixture before any test mutates its on-disk content.
        canonical, _ = tuning.load_pairs(self.protected)
        digest = patch.object(tuning, "CANONICAL_TEST_SHA256",
                              tuning.normalized_pair_fingerprint(canonical))
        digest.start()
        self.addCleanup(digest.stop)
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


    def test_held_out_rejects_dev_and_renamed_dev_before_embedding(self):
        rows = [{"a": s.pair.a, "b": s.pair.b, "label": int(s.pair.same)}
                for s in self.scored]
        for name in ("dev.jsonl", "renamed-test.jsonl"):
            with self.subTest(name=name):
                path = self.root / name
                write_pairs(path, rows)
                output = self.root / "rejected.json"
                errors = io.StringIO()
                with (contextlib.redirect_stdout(io.StringIO()),
                      contextlib.redirect_stderr(errors),
                      patch.object(tuning, "score_pairs") as embed):
                    code = tuning.main([str(path), "--model", "hashing", "--held-out",
                                        "--threshold", ".95", "--json", str(output)])
                self.assertEqual(code, 1)
                self.assertIn("complete canonical data/test.jsonl", errors.getvalue())
                embed.assert_not_called()
                self.assertFalse(output.exists())

    def test_held_out_rejects_dev_csv_even_with_fixed_provenance(self):
        path = self.root / "scores.csv"
        for mode in ("development", "fixed"):
            with self.subTest(mode=mode):
                tuning.write_scores(path, self.scored, self.metadata(mode=mode))
                errors = io.StringIO()
                with contextlib.redirect_stderr(errors):
                    code = tuning.main(["--scores-in", str(path), "--held-out", "--check", ".95"])
                self.assertEqual(code, 1)
                self.assertIn("complete canonical data/test.jsonl", errors.getvalue())

    def test_held_out_identity_accepts_normalized_reordered_copy(self):
        canonical, _ = tuning.load_pairs(self.protected)
        copied = [tuning.Pair("  " + p.b.upper() + " ", p.a.replace(" ", "  "),
                              p.same, p.category) for p in reversed(canonical)]
        self.assertEqual(tuning.guard_held_out(copied),
                         tuning.normalized_pair_fingerprint(canonical))

    def test_held_out_rejects_label_change_and_incomplete_set(self):
        canonical, _ = tuning.load_pairs(self.protected)
        flipped = [tuning.Pair(p.a, p.b, not p.same, p.category) for p in canonical]
        recategorized = [tuning.Pair(p.a, p.b, p.same, "changed") for p in canonical]
        for pairs in (flipped, canonical[:1], canonical + canonical[:1], recategorized):
            with self.subTest(pairs=pairs), self.assertRaisesRegex(tuning.DataError, "complete canonical"):
                tuning.guard_held_out(pairs)

    def test_held_out_rejects_truncated_evaluation_before_embedding(self):
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors), patch.object(tuning, "score_pairs") as embed:
            code = tuning.main([str(self.protected), "--model", "hashing", "--held-out",
                                "--threshold", ".95", "--max-chars", "1"])
        self.assertEqual(code, 1)
        self.assertIn("cannot exclude overlong pairs", errors.getvalue())
        embed.assert_not_called()

    def test_held_out_replay_missing_canonical_fails_closed(self):
        path = self.root / "scores.csv"
        canonical, _ = tuning.load_pairs(self.protected)
        scores = [tuning.Score(p, .96 if p.same else .1) for p in canonical]
        tuning.write_scores(path, scores, self.metadata(scores, mode="fixed"))
        self.protected.unlink()
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(tuning.main(["--scores-in", str(path), "--held-out", "--threshold", ".95"]), 1)

    def test_held_out_verified_replay_for_canonical_pairs(self):
        path = self.root / "scores.csv"
        canonical, _ = tuning.load_pairs(self.protected)
        scores = [tuning.Score(p, .96 if p.same else .1) for p in canonical]
        tuning.write_scores(path, scores, self.metadata(scores, mode="fixed"))
        output = self.root / "report.json"
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            code = tuning.main(["--scores-in", str(path), "--held-out",
                                "--threshold", ".95", "--json", str(output)])
        self.assertEqual(code, 0)
        report = json.loads(output.read_text(encoding="utf-8"))
        self.assertIs(report["held_out_verified"], True)
        self.assertEqual(report["held_out_normalized_fingerprint"],
                         tuning.normalized_pair_fingerprint(canonical))
        self.assertEqual(len(report["thresholds"]), 1)
        self.assertIsNone(report["recommendation"])
        self.assertIn("Held-out identity: verified", stdout.getvalue())

    def test_held_out_rejects_duplicate_raw_input(self):
        path = self.root / "duplicate.jsonl"
        original = self.protected.read_text(encoding="utf-8")
        path.write_text(original + original.splitlines()[0] + "\n", encoding="utf-8")
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            code = tuning.main([str(path), "--model", "hashing", "--held-out", "--threshold", ".95"])
        self.assertEqual(code, 1)
        self.assertIn("duplicate pairs", errors.getvalue())

    def test_held_out_rejects_development_provenance_even_for_canonical_pairs(self):
        path = self.root / "scores.csv"
        canonical, _ = tuning.load_pairs(self.protected)
        scores = [tuning.Score(p, .96 if p.same else .1) for p in canonical]
        tuning.write_scores(path, scores, self.metadata(scores, mode="development"))
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            code = tuning.main(["--scores-in", str(path), "--held-out", "--threshold", ".95"])
        self.assertEqual(code, 1)
        self.assertIn("must originate from fixed-threshold evaluation", errors.getvalue())

    def test_mutated_canonical_path_cannot_redefine_holdout(self):
        rows = [
            {"a": "replacement one", "b": "replacement two", "label": 1},
            {"a": "replacement three", "b": "replacement four", "label": 0},
        ]
        write_pairs(self.protected, rows)
        mutated, _ = tuning.load_pairs(self.protected)
        with self.assertRaisesRegex(tuning.DataError, "fingerprint mismatch"):
            tuning.guard_held_out(mutated)
        with self.assertRaisesRegex(tuning.DataError, "fingerprint mismatch"):
            tuning.guard_development([s.pair for s in self.scored])
        # The CLI must reject even if the input is the modified canonical file itself.
        output = self.root / "report.json"
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors), patch.object(tuning, "score_pairs") as embed:
            code = tuning.main([str(self.protected), "--model", "hashing",
                                "--held-out", "--threshold", ".95", "--json", str(output)])
        self.assertEqual(code, 1)
        self.assertIn("fingerprint mismatch", errors.getvalue())
        embed.assert_not_called()
        self.assertFalse(output.exists())

    def test_mutated_canonical_rejects_replay_of_original_and_replacement(self):
        canonical, _ = tuning.load_pairs(self.protected)
        rows = [
            {"a": p.a, "b": p.b, "label": int(p.same), "category": "changed"}
            for p in canonical
        ]
        write_pairs(self.protected, rows)
        mutated, _ = tuning.load_pairs(self.protected)
        for pairs in (canonical, mutated):
            with self.subTest(pairs=pairs):
                scores = [tuning.Score(p, .96 if p.same else .1) for p in pairs]
                path = self.root / "scores.csv"
                tuning.write_scores(path, scores, self.metadata(scores, mode="fixed"))
                errors = io.StringIO()
                with contextlib.redirect_stderr(errors):
                    code = tuning.main(["--scores-in", str(path), "--held-out", "--threshold", ".95"])
                self.assertEqual(code, 1)
                self.assertIn("fingerprint mismatch", errors.getvalue())

    def test_canonical_format_only_change_preserves_identity(self):
        canonical, _ = tuning.load_pairs(self.protected)
        write_pairs(self.protected, [
            {"a": p.b.upper(), "b": "  " + p.a + "  ", "label": int(p.same), "category": p.category}
            for p in reversed(canonical)
        ])
        self.assertEqual(tuning.guard_held_out(canonical), tuning.CANONICAL_TEST_SHA256)

    def test_fixed_dev_report_is_not_verified_holdout(self):
        report = tuning.make_report(self.scored, self.metadata(), fixed=.95)
        self.assertNotIn("held_out_verified", report)

class TestReviewedHoldout(unittest.TestCase):
    def test_repository_holdout_matches_pinned_digest(self):
        # No monkeypatch: this detects drift in the actual reviewed dataset.
        canonical, duplicates = tuning.load_pairs(tuning.HELD_OUT)
        self.assertEqual(len(canonical), 44)
        self.assertEqual(duplicates, 0)
        self.assertEqual(tuning.normalized_pair_fingerprint(canonical),
                         tuning.CANONICAL_TEST_SHA256)
        self.assertEqual(tuning.guard_held_out(canonical), tuning.CANONICAL_TEST_SHA256)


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

    async def test_held_out_raw_evaluation_accepts_canonical_content(self):
        # Synthetic holdout, never the repository's real test set.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            canonical = root / "test.jsonl"
            renamed = root / "renamed.jsonl"
            rows = [
                {"a": "Cache response data", "b": "Store cached response data", "label": 1},
                {"a": "Cache response data", "b": "Mountain valley", "label": 0},
            ]
            write_pairs(canonical, rows)
            write_pairs(renamed, list(reversed(rows)))
            pairs, _ = tuning.load_pairs(canonical)
            digest = tuning.normalized_pair_fingerprint(pairs)
            with (patch.object(tuning, "HELD_OUT", canonical),
                  patch.object(tuning, "CANONICAL_TEST_SHA256", digest)):
                for path in (canonical, renamed):
                    with self.subTest(path=path.name), contextlib.redirect_stdout(io.StringIO()):
                        output = root / "report.json"
                        args = tuning.parse_args([str(path), "--model", "hashing", "--held-out",
                                                  "--threshold", ".95", "--json", str(output)])
                        self.assertEqual(await tuning.run(args), 0)
                        report = json.loads(output.read_text(encoding="utf-8"))
                        self.assertTrue(report["held_out_verified"])
                        self.assertEqual(len(report["thresholds"]), 1)

    async def test_bad_embedding_shapes_fail_without_partial_results(self):
        import numpy as np
        class BadEmbedder:
            dim = 2
            async def embed(self, texts):
                return np.array([1.,0.])
        with self.assertRaises(tuning.EmbeddingError):
            await tuning.score_pairs(BadEmbedder(),[tuning.Pair("a","b",True)])

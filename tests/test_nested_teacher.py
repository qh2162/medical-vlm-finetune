"""Synthetic CPU tests for nested_teacher (no real cohort, no retrain).

Core property under test -- held-out-outcome perturbation invariance:
changing held-out patients' outcomes, times, or features must not
change any teacher target for training patients in that outer fold.
This is exactly the property the published mismatched-fold target
violates (~80% held-out outcome exposure per training label).

Run:  python3 -m pytest tests/test_nested_teacher.py -v
"""
from __future__ import annotations

import unittest
import warnings
from datetime import UTC, datetime

import numpy as np

from finetune.nested_teacher import (
    LeakageError,
    assert_disjoint,
    generate_nested_teacher_targets,
    guard_legacy_apparent_fallback,
    harrell_c_index,
    patient_ids_hash,
    train_referenced_percentile,
    verify_provenance,
    within_train_percentile,
)

FIXED_NOW = lambda: datetime(2026, 12, 31, tzinfo=UTC)  # noqa: E731


def synthetic(n=150, p=6, seed=7):
    """Survival data with a real signal in the first covariates."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    eta = X[:, 0] * 0.9 + X[:, 1] * 0.6 - X[:, 2] * 0.4
    true_time = rng.exponential(scale=np.exp(-eta))
    censor = rng.exponential(scale=2.0, size=n)
    times = np.minimum(true_time, censor) + 0.01
    events = (true_time <= censor).astype(int)
    ids = [f"P{i:03d}" for i in range(n)]
    # Student outer folds: 5-fold shuffle (stand-in for volume-quintile
    # stratification; the nesting property must hold for ANY partition).
    perm = np.random.default_rng(42).permutation(n)
    folds = []
    for chunk in np.array_split(perm, 5):
        te = np.array(sorted(chunk))
        tr = np.setdiff1d(np.arange(n), te)
        folds.append((tr, te))
    return ids, X, times, events, folds


def run(ids, X, times, events, folds, **kw):
    kw.setdefault("fixed_lambda", 10.0)
    kw.setdefault("now_fn", FIXED_NOW)
    return generate_nested_teacher_targets(ids, X, times, events, folds, **kw)


def fold_targets(result, k):
    rows = [r for r in result.training_targets
            if r["student_outer_fold"] == k]
    rows.sort(key=lambda r: r["patient_id"])
    return rows


class TestPerturbationInvariance(unittest.TestCase):
    def setUp(self):
        self.ids, self.X, self.times, self.events, self.folds = synthetic()
        self.base = run(self.ids, self.X, self.times, self.events,
                        self.folds)

    def test_held_out_outcome_perturbation(self):
        """Flipping held-out events/times cannot move training targets."""
        for k, (_tr, te) in enumerate(self.folds):
            times2, events2 = self.times.copy(), self.events.copy()
            events2[te] = 1 - events2[te]          # flip every event
            times2[te] = times2[te][::-1] * 100.0  # scramble + rescale
            perturbed = run(self.ids, self.X, times2, events2, self.folds)
            base_rows = fold_targets(self.base, k)
            pert_rows = fold_targets(perturbed, k)
            self.assertEqual([r["patient_id"] for r in base_rows],
                             [r["patient_id"] for r in pert_rows])
            np.testing.assert_array_equal(
                [r["teacher_score_eta"] for r in base_rows],
                [r["teacher_score_eta"] for r in pert_rows])
            np.testing.assert_array_equal(
                [r["teacher_target_percentile"] for r in base_rows],
                [r["teacher_target_percentile"] for r in pert_rows])
            # Reference teacher also fit on train only: with held-out
            # features unchanged, held-out reference eta is unchanged.
            base_ref = sorted(
                (r for r in self.base.held_out_reference
                 if r["student_outer_fold"] == k),
                key=lambda r: r["patient_id"])
            pert_ref = sorted(
                (r for r in perturbed.held_out_reference
                 if r["student_outer_fold"] == k),
                key=lambda r: r["patient_id"])
            np.testing.assert_array_equal(
                [r["reference_score_eta"] for r in base_ref],
                [r["reference_score_eta"] for r in pert_ref])

    def test_held_out_feature_perturbation(self):
        """Extreme held-out features cannot move training targets."""
        k = 0
        tr, te = self.folds[k]
        X2 = self.X.copy()
        X2[te] = 1e6  # would wreck any full-cohort prep/percentile
        perturbed = run(self.ids, X2, self.times, self.events, self.folds)
        np.testing.assert_array_equal(
            [r["teacher_target_percentile"]
             for r in fold_targets(self.base, k)],
            [r["teacher_target_percentile"]
             for r in fold_targets(perturbed, k)])

    def test_training_outcome_perturbation_does_move_targets(self):
        """Negative control: the test above is not vacuous."""
        k = 0
        tr, te = self.folds[k]
        events2 = self.events.copy()
        events2[tr] = 1 - events2[tr]
        perturbed = run(self.ids, self.X, self.times, events2, self.folds)
        base_eta = [r["teacher_score_eta"]
                    for r in fold_targets(self.base, k)]
        pert_eta = [r["teacher_score_eta"]
                    for r in fold_targets(perturbed, k)]
        self.assertFalse(np.allclose(base_eta, pert_eta))


class TestEnforcementAndProvenance(unittest.TestCase):
    def setUp(self):
        self.ids, self.X, self.times, self.events, self.folds = synthetic()
        self.result = run(self.ids, self.X, self.times, self.events,
                          self.folds,
                          feature_names=[f"f{i}" for i in range(6)])

    def test_overlapping_outer_fold_raises(self):
        tr, te = self.folds[0]
        bad = [(np.append(tr, te[0]), te)] + self.folds[1:]
        with self.assertRaises(LeakageError):
            run(self.ids, self.X, self.times, self.events, bad)

    def test_assert_disjoint(self):
        with self.assertRaises(LeakageError):
            assert_disjoint(["a", "b"], ["b", "c"])
        assert_disjoint(["a"], ["b"])  # no raise

    def test_provenance_records_complete_and_verifiable(self):
        # 5 outer folds x (5 inner + 1 reference) fits
        self.assertEqual(len(self.result.provenance), 30)
        for k, (tr, te) in enumerate(self.folds):
            test_ids = [self.ids[i] for i in te]
            ref = [p for p in self.result.provenance
                   if p.teacher_fold_id == f"outer{k}/reference"]
            self.assertEqual(len(ref), 1)
            rec = ref[0]
            self.assertEqual(rec.student_outer_fold, k)
            self.assertEqual(rec.role, "held_out_reference")
            self.assertEqual(rec.fit_timestamp_utc,
                             "2026-12-31T00:00:00+00:00")
            self.assertTrue(rec.module_version)
            self.assertIsNotNone(rec.feature_names_sha256)
            # Exact training set verifies; held-out set does not.
            verify_provenance(rec, [self.ids[i] for i in tr], test_ids)
            with self.assertRaises((LeakageError, ValueError)):
                verify_provenance(rec, test_ids, test_ids)
            # Inner teachers: training set is a strict subset of
            # outer-train, disjoint from student test by construction;
            # hash must not equal the full-cohort or test-set hash.
            for rec in self.result.provenance:
                if rec.student_outer_fold == k and \
                        rec.role == "training_target":
                    self.assertLess(rec.n_teacher_train, len(tr))
                    self.assertNotEqual(
                        rec.training_patient_ids_sha256,
                        patient_ids_hash(self.ids))
                    self.assertNotEqual(
                        rec.training_patient_ids_sha256,
                        patient_ids_hash(test_ids))

    def test_public_provenance_is_aggregate_only(self):
        # Committed provenance must not carry the training-ID-set hash
        # (participant-level provenance); counts/lambda stay.
        for rec in self.result.provenance:
            pub = rec.to_public_dict()
            self.assertNotIn("training_patient_ids_sha256", pub)
            self.assertEqual(pub["n_teacher_train"],
                             rec.n_teacher_train)
            self.assertEqual(pub["lam"], rec.lam)
            self.assertIn("training_patient_ids_sha256",
                          rec.to_dict())

    def test_every_training_row_has_teacher_fold(self):
        self.assertEqual(len(self.result.training_targets),
                         sum(len(tr) for tr, _ in self.folds))
        self.assertEqual(len(self.result.held_out_reference),
                         len(self.ids))
        for row in self.result.training_targets:
            self.assertRegex(row["teacher_fold_id"],
                             rf"^outer{row['student_outer_fold']}/inner\d$")


class TestPercentiles(unittest.TestCase):
    def test_within_train_bounds_and_ties(self):
        pct = within_train_percentile(np.array([10.0, 20.0, 20.0, 40.0]))
        self.assertLess(pct.max(), 100.0)
        self.assertAlmostEqual(pct.max(), 4 / 5 * 100)
        self.assertEqual(pct[1], pct[2])  # tied scores, tied percentile

    def test_train_referenced_ignores_held_out_distribution(self):
        train = np.arange(100.0)
        pct = train_referenced_percentile(train, np.array([50.0, 1e9]))
        # (50 train scores below + 0.5 for the tie) / 101
        self.assertAlmostEqual(pct[0], 50.5 / 101 * 100)
        self.assertLess(pct[1], 100.0)


class TestLegacyFallbackGuard(unittest.TestCase):
    def test_disabled_by_default(self):
        with self.assertRaises(RuntimeError):
            guard_legacy_apparent_fallback()
        with self.assertRaises(RuntimeError):
            guard_legacy_apparent_fallback(False)

    def test_explicit_opt_in_warns(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            guard_legacy_apparent_fallback(True)
        self.assertEqual(len(caught), 1)
        self.assertIn("apparent", str(caught[0].message))


class TestTeacherSanity(unittest.TestCase):
    def test_deterministic_and_recovers_signal(self):
        ids, X, times, events, folds = synthetic()
        r1 = run(ids, X, times, events, folds)
        r2 = run(ids, X, times, events, folds)
        self.assertEqual(r1.training_targets, r2.training_targets)
        eta = {r["patient_id"]: r["reference_score_eta"]
               for r in r1.held_out_reference}
        risk = np.array([eta[i] for i in ids])
        self.assertGreater(harrell_c_index(times, events, risk), 0.6)

    def test_lambda_selection_path(self):
        """Inner-CV lambda selection runs and stays inside the fold."""
        ids, X, times, events, folds = synthetic(n=100)
        result = generate_nested_teacher_targets(
            ids, X, times, events, folds[:1],
            lambda_grid=(1.0, 100.0), now_fn=FIXED_NOW)
        self.assertTrue(all(
            p.lambda_selection == "inner_cv_pooled_c_index"
            for p in result.provenance))
        self.assertTrue(all(p.lam in (1.0, 100.0)
                            for p in result.provenance))


if __name__ == "__main__":
    unittest.main()

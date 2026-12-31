"""Nested teacher-target generation for the finetune risk head.

The historical risk target was cross-fitted on the Cox teacher's own
event-stratified folds but consumed under independent volume-quintile
student folds, so most of each student-test patient's outcome
exposure sat inside the teacher fits behind the student-training
labels, and the percentile transform ranked over the full cohort.
That target is methodologically compromised (see README correction,
2026-12-31). This module implements the nested contract instead:

* For each student *outer* fold, every teacher fit (preprocessing,
  lambda selection, coefficients) uses only that fold's outer-training
  patients. Held-out patients contribute nothing -- not outcomes, not
  features, not ranks.
* Student-training targets are *inner*-cross-fitted within the
  outer-training partition, so a training patient's own outcome does
  not enter their own target either.
* Percentiles are computed within the outer-training partition only
  (``rank / (n_train + 1) * 100``); the held-out reference percentile
  is train-referenced (ECDF of the inner-OOF training scores).
* Every teacher fit emits an explicit provenance record (teacher fold
  id, SHA-256 of the sorted training patient IDs, fit timestamp,
  module version, lambda). The full record is participant-level
  provenance and stays private; only the aggregate form
  (:meth:`TeacherProvenance.to_public_dict`, which drops the
  training-ID-set hash) is committed. Fold membership is enforced by
  assertion: any overlap between a teacher training set and the
  student held-out set raises :class:`LeakageError` before fitting.

The teacher itself mirrors the historical clinical+imaging ridge Cox
(Breslow partial likelihood, ``-loglik + lam/2 * ||beta||^2``,
L-BFGS-B), its preprocessing (median imputation, 1/99% clipping,
standardization, fit on teacher-training rows only), its lambda grid
``{0.1, 1, 10, 100, 1000}`` chosen by inner 5-fold CV pooled C-index
(ties toward larger lambda, inner seed 123), and its event-stratified
fold construction. Keeping the teacher identical isolates the nesting
change; it does not by itself validate any number.
"""
from __future__ import annotations

import hashlib
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime

import numpy as np
from scipy.optimize import minimize

TEACHER_MODULE_VERSION = "nested-teacher/1.0.0"
LAMBDA_GRID = (0.1, 1.0, 10.0, 100.0, 1000.0)
INNER_SEED = 123


class LeakageError(ValueError):
    """A teacher training set overlaps a held-out set it must not see."""


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------

def patient_ids_hash(patient_ids: Iterable[str]) -> str:
    """SHA-256 of the sorted patient IDs, one per line.

    Order-independent, so a verifier holding the candidate ID set can
    recompute it; the hash alone does not reveal the IDs.
    """
    joined = "\n".join(sorted(str(i) for i in patient_ids))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TeacherProvenance:
    """Provenance record for one teacher fit.

    Attributes:
        teacher_fold_id: ``outer{k}/inner{j}`` for an inner-cross-fitted
            training-target teacher, ``outer{k}/reference`` for the
            teacher fit on the full outer-training partition that scores
            held-out patients.
        student_outer_fold: Index of the student outer fold this fit
            belongs to.
        role: ``"training_target"`` or ``"held_out_reference"``.
        n_teacher_train: Number of patients the teacher was fit on.
        training_patient_ids_sha256: Hash of the exact training ID set
            (see :func:`patient_ids_hash`).
        n_held_out: Size of the student held-out set for this outer
            fold (asserted disjoint from the training set).
        lam: Ridge penalty used, and how it was chosen is in
            ``lambda_selection``.
        lambda_selection: ``"inner_cv_pooled_c_index"`` or ``"fixed"``.
        feature_names_sha256: Hash of the ordered feature-name list, or
            None if names were not supplied.
        fit_timestamp_utc: ISO-8601 UTC timestamp of the fit.
        module_version: :data:`TEACHER_MODULE_VERSION` at fit time.
    """

    teacher_fold_id: str
    student_outer_fold: int
    role: str
    n_teacher_train: int
    training_patient_ids_sha256: str
    n_held_out: int
    lam: float
    lambda_selection: str
    feature_names_sha256: str | None
    fit_timestamp_utc: str
    module_version: str = TEACHER_MODULE_VERSION

    def to_dict(self) -> dict:
        """Full record, including the training-ID-set hash.

        Participant-level provenance: keep private, do not commit.
        """
        return asdict(self)

    def to_public_dict(self) -> dict:
        """Aggregate-only record safe to commit.

        Drops ``training_patient_ids_sha256`` (a hash of the exact
        participant set behind the fit); keeps fold id, role, counts,
        lambda, feature-list hash, timestamp, and module version.
        """
        d = asdict(self)
        del d["training_patient_ids_sha256"]
        return d


def verify_provenance(
    record: TeacherProvenance,
    candidate_training_ids: Sequence[str],
    held_out_ids: Sequence[str],
) -> None:
    """Verify a provenance record against explicit ID sets.

    Raises:
        LeakageError: If the candidate training set overlaps the
            held-out set.
        ValueError: If the candidate set does not hash to the record's
            ``training_patient_ids_sha256`` or sizes disagree.
    """
    assert_disjoint(candidate_training_ids, held_out_ids,
                    context=record.teacher_fold_id)
    if len(candidate_training_ids) != record.n_teacher_train:
        raise ValueError(
            f"{record.teacher_fold_id}: candidate training set size "
            f"{len(candidate_training_ids)} != recorded "
            f"{record.n_teacher_train}")
    if patient_ids_hash(candidate_training_ids) != \
            record.training_patient_ids_sha256:
        raise ValueError(
            f"{record.teacher_fold_id}: training ID hash mismatch")
    if len(held_out_ids) != record.n_held_out:
        raise ValueError(
            f"{record.teacher_fold_id}: held-out size "
            f"{len(held_out_ids)} != recorded {record.n_held_out}")


def assert_disjoint(train_ids: Iterable[str], held_out_ids: Iterable[str],
                    context: str = "") -> None:
    """Raise :class:`LeakageError` if the two ID sets intersect."""
    overlap = sorted(set(map(str, train_ids)) & set(map(str, held_out_ids)))
    if overlap:
        raise LeakageError(
            f"teacher training set overlaps held-out set"
            f"{' (' + context + ')' if context else ''}: "
            f"{len(overlap)} patient(s), e.g. {overlap[:5]}")


# --------------------------------------------------------------------------
# Legacy apparent-score fallback guard
# --------------------------------------------------------------------------

def guard_legacy_apparent_fallback(allow_legacy_apparent: bool = False,
                                   context: str = "risk reference") -> None:
    """Gate the legacy full-cohort apparent-score fallback.

    The published ``calibrate_vlm.py`` silently falls back to the
    eval-rows ``cox_percentile`` column (full-cohort apparent Cox
    scores) when ``--risk-scores`` is omitted. That fallback must be
    off by default: apparent scores leak every held-out outcome into
    the reference.

    Raises:
        RuntimeError: If ``allow_legacy_apparent`` is False.
    """
    if not allow_legacy_apparent:
        raise RuntimeError(
            f"{context}: no cross-fitted/nested risk scores supplied and "
            "the legacy apparent-score fallback is disabled by default. "
            "Pass explicit risk scores, or opt in with "
            "--allow-legacy-apparent-fallback (results then use "
            "full-cohort apparent Cox percentiles and are NOT "
            "leakage-safe).")
    warnings.warn(
        f"{context}: using LEGACY full-cohort apparent Cox percentiles "
        "via explicit opt-in. Held-out outcomes leak into this "
        "reference; do not report these numbers as leakage-safe.",
        UserWarning, stacklevel=2)


# --------------------------------------------------------------------------
# Teacher: ridge Cox mirroring procova-simulation procova_sim/cox.py+scores.py
# --------------------------------------------------------------------------

def _stratified_folds(events: np.ndarray, n_splits: int,
                      rng: np.random.Generator) -> list[np.ndarray]:
    """Event-stratified fold index arrays (shuffled within strata).

    Identical construction to procova ``scores._stratified_folds``.
    Indices are relative to the array passed in.
    """
    folds: list[list[int]] = [[] for _ in range(n_splits)]
    for ev in (0, 1):
        idx = np.where(events == ev)[0]
        rng.shuffle(idx)
        for k, chunk in enumerate(np.array_split(idx, n_splits)):
            folds[k].extend(chunk.tolist())
    return [np.array(sorted(f), dtype=int) for f in folds]


def _prep_fit(X: np.ndarray):
    """Median imputation, 1/99% clipping, standardization (fit on X)."""
    med = np.nanmedian(X, axis=0)
    Xf = np.where(np.isnan(X), med, X)
    lo, hi = np.nanpercentile(Xf, [1, 99], axis=0)
    Xc = np.clip(Xf, lo, hi)
    mu, sd = Xc.mean(axis=0), Xc.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    return med, lo, hi, mu, sd


def _prep_apply(X: np.ndarray, prep) -> np.ndarray:
    med, lo, hi, mu, sd = prep
    Xf = np.where(np.isnan(X), med, X)
    return (np.clip(Xf, lo, hi) - mu) / sd


def fit_ridge_cox(X: np.ndarray, times: np.ndarray, events: np.ndarray,
                  lam: float) -> np.ndarray:
    """Ridge Cox coefficients; same objective as procova's fitter.

    Minimizes ``-loglik + lam/2 * ||beta||^2`` (Breslow ties) by
    L-BFGS-B with analytic gradient. ``X`` must already be preprocessed.
    """
    order = np.argsort(-times, kind="stable")
    Xs, ts, es = X[order], times[order], events[order]
    n = len(ts)
    ends = np.empty(n, dtype=int)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and ts[j + 1] == ts[i]:
            j += 1
        ends[i:j + 1] = j
        i = j + 1
    ev = es == 1

    def neg_obj(beta):
        eta = Xs @ beta
        shift = eta.max()
        w = np.exp(eta - shift)
        cum_w = np.cumsum(w)
        cum_wx = np.cumsum(Xs * w[:, None], axis=0)
        S0 = cum_w[ends]
        mean_x = cum_wx[ends] / S0[:, None]
        loglik = np.sum(eta[ev] - shift - np.log(S0[ev]))
        grad = np.sum(Xs[ev] - mean_x[ev], axis=0)
        return -loglik + 0.5 * lam * beta @ beta, -grad + lam * beta

    res = minimize(neg_obj, np.zeros(X.shape[1]), jac=True,
                   method="L-BFGS-B", options={"maxiter": 500})
    return res.x


def harrell_c_index(times: np.ndarray, events: np.ndarray,
                    risk: np.ndarray) -> float:
    """Harrell's C-index (higher risk = shorter survival)."""
    concordant = comparable = 0.0
    for i in range(len(times)):
        if events[i] != 1:
            continue
        mask = (times > times[i]) | ((times == times[i]) & (events == 0))
        if not mask.any():
            continue
        comparable += int(mask.sum())
        concordant += float(np.sum(risk[mask] < risk[i]))
        concordant += 0.5 * float(np.sum(risk[mask] == risk[i]))
    return concordant / comparable if comparable else float("nan")


def _choose_lambda(X: np.ndarray, times: np.ndarray, events: np.ndarray,
                   lambda_grid: Sequence[float],
                   rng: np.random.Generator) -> float:
    """Lambda by inner 5-fold CV pooled C-index; ties to larger lambda.

    ``X``/``times``/``events`` must already be restricted to the
    teacher-training partition; nothing outside it is touched.
    """
    folds = _stratified_folds(events, 5, rng)
    best_lam, best_c = None, -np.inf
    for lam in lambda_grid:
        oof = np.full(len(times), np.nan)
        for k in range(5):
            te = folds[k]
            tr = np.setdiff1d(np.arange(len(times)), te)
            prep = _prep_fit(X[tr])
            beta = fit_ridge_cox(_prep_apply(X[tr], prep), times[tr],
                                 events[tr], lam)
            oof[te] = _prep_apply(X[te], prep) @ beta
        c = harrell_c_index(times, events, oof)
        if c > best_c + 1e-12 or (abs(c - best_c) <= 1e-12
                                  and best_lam is not None
                                  and lam > best_lam):
            best_c, best_lam = c, lam
    return float(best_lam)


def _fit_teacher(X: np.ndarray, times: np.ndarray, events: np.ndarray,
                 fixed_lambda: float | None,
                 lambda_grid: Sequence[float]):
    """Fit preprocessing + (lambda) + coefficients on given rows only."""
    if fixed_lambda is not None:
        lam, selection = float(fixed_lambda), "fixed"
    else:
        lam = _choose_lambda(X, times, events, lambda_grid,
                             np.random.default_rng(INNER_SEED))
        selection = "inner_cv_pooled_c_index"
    prep = _prep_fit(X)
    beta = fit_ridge_cox(_prep_apply(X, prep), times, events, lam)
    return prep, beta, lam, selection


# --------------------------------------------------------------------------
# Percentiles (training-partition only)
# --------------------------------------------------------------------------

def within_train_percentile(train_scores: np.ndarray) -> np.ndarray:
    """Percentile of each training score within the training partition.

    ``rank / (n_train + 1) * 100`` with average ranks for ties, so the
    maximum is ``n/(n+1)*100 < 100`` and no held-out score can move it.
    """
    scores = np.asarray(train_scores, dtype=float)
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    return ranks / (len(scores) + 1) * 100.0


def train_referenced_percentile(train_scores: np.ndarray,
                                scores: np.ndarray) -> np.ndarray:
    """Percentile of ``scores`` against the training-score ECDF only.

    ``(count(train < s) + 0.5 * count(train == s)) / (n_train + 1) * 100``.
    Held-out scores never enter the reference distribution.
    """
    train = np.sort(np.asarray(train_scores, dtype=float))
    s = np.asarray(scores, dtype=float)
    less = np.searchsorted(train, s, side="left")
    equal = np.searchsorted(train, s, side="right") - less
    return (less + 0.5 * equal) / (len(train) + 1) * 100.0


# --------------------------------------------------------------------------
# Nested target generation
# --------------------------------------------------------------------------

@dataclass
class NestedTeacherResult:
    """Output of :func:`generate_nested_teacher_targets`.

    ``training_targets``: one row per (outer fold, outer-training
    patient) with keys ``patient_id``, ``student_outer_fold``,
    ``teacher_fold_id``, ``teacher_score_eta``,
    ``teacher_target_percentile``.
    ``held_out_reference``: one row per held-out patient with keys
    ``patient_id``, ``student_outer_fold``, ``teacher_fold_id``,
    ``reference_score_eta``, ``reference_percentile_train_referenced``.
    ``provenance``: one :class:`TeacherProvenance` per teacher fit.
    """

    training_targets: list[dict]
    held_out_reference: list[dict]
    provenance: list[TeacherProvenance]


def generate_nested_teacher_targets(
    patient_ids: Sequence[str],
    X: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    outer_folds: Sequence[tuple[Sequence[int], Sequence[int]]],
    *,
    n_inner: int = 5,
    inner_seed: int = INNER_SEED,
    fixed_lambda: float | None = None,
    lambda_grid: Sequence[float] = LAMBDA_GRID,
    feature_names: Sequence[str] | None = None,
    now_fn: Callable[[], datetime] | None = None,
) -> NestedTeacherResult:
    """Generate nested teacher targets for each student outer fold.

    Args:
        patient_ids: Patient ID per row of ``X`` (unique).
        X: Teacher covariate matrix ``[n, p]`` (clinical + imaging, raw;
            preprocessing is fit inside each teacher training set).
        times: Survival/censoring times ``[n]``.
        events: Event indicators ``[n]`` (1 = event).
        outer_folds: Student outer folds as ``(train_idx, test_idx)``
            index pairs. Each pair must partition the cohort exactly
            (disjoint, union = all rows) and test folds must be
            disjoint across folds. This exactness is enforced so no
            patient can silently sit outside the accounting.
        n_inner: Inner folds for cross-fitting targets within each
            outer-training partition.
        inner_seed: Seed for inner event-stratified folds (fresh RNG
            per outer fold, mirroring the procova convention).
        fixed_lambda: If set, skip lambda selection (tests/sensitivity
            only; a real rerun should use inner-CV selection).
        lambda_grid: Grid for inner-CV lambda selection.
        feature_names: Optional ordered covariate names, hashed into
            provenance.
        now_fn: Clock for provenance timestamps (injectable for
            deterministic tests); defaults to UTC now.

    Returns:
        :class:`NestedTeacherResult`.

    Raises:
        LeakageError: If any teacher training set would overlap its
            outer fold's held-out set.
        ValueError: On malformed folds or duplicate patient IDs.
    """
    ids = [str(i) for i in patient_ids]
    if len(set(ids)) != len(ids):
        raise ValueError("patient_ids must be unique")
    X = np.asarray(X, dtype=float)
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=int)
    n = len(ids)
    if X.shape[0] != n or len(times) != n or len(events) != n:
        raise ValueError("X, times, events must align with patient_ids")
    now = now_fn or (lambda: datetime.now(UTC))
    feat_hash = (hashlib.sha256("\n".join(map(str, feature_names))
                                .encode("utf-8")).hexdigest()
                 if feature_names is not None else None)

    seen_test: set[int] = set()
    training_targets: list[dict] = []
    held_out_reference: list[dict] = []
    provenance: list[TeacherProvenance] = []

    for k, (train_idx, test_idx) in enumerate(outer_folds):
        train_idx = np.array(sorted(map(int, train_idx)), dtype=int)
        test_idx = np.array(sorted(map(int, test_idx)), dtype=int)
        if set(train_idx) & set(test_idx):
            raise LeakageError(
                f"outer fold {k}: train/test index overlap")
        if set(train_idx) | set(test_idx) != set(range(n)):
            raise ValueError(
                f"outer fold {k}: train+test must partition the cohort")
        if seen_test & set(test_idx):
            raise ValueError(f"outer fold {k}: test set overlaps an "
                             "earlier outer fold's test set")
        seen_test |= set(test_idx)
        train_ids = [ids[i] for i in train_idx]
        test_ids = [ids[i] for i in test_idx]

        # --- inner-cross-fitted training targets (outer-train only) ---
        inner_folds = _stratified_folds(
            events[train_idx], n_inner, np.random.default_rng(inner_seed))
        eta_train = np.full(len(train_idx), np.nan)
        teacher_fold_of = [""] * len(train_idx)
        for j, inner_te_rel in enumerate(inner_folds):
            inner_tr_rel = np.setdiff1d(np.arange(len(train_idx)),
                                        inner_te_rel)
            inner_tr = train_idx[inner_tr_rel]
            inner_te = train_idx[inner_te_rel]
            teacher_fold_id = f"outer{k}/inner{j}"
            # Enforcement: teacher train must avoid BOTH the student
            # held-out set and the inner held-out patients it scores.
            assert_disjoint([ids[i] for i in inner_tr], test_ids,
                            context=teacher_fold_id + " vs student test")
            assert_disjoint([ids[i] for i in inner_tr],
                            [ids[i] for i in inner_te],
                            context=teacher_fold_id + " vs inner test")
            prep, beta, lam, selection = _fit_teacher(
                X[inner_tr], times[inner_tr], events[inner_tr],
                fixed_lambda, lambda_grid)
            eta_train[inner_te_rel] = _prep_apply(X[inner_te], prep) @ beta
            for rel in inner_te_rel:
                teacher_fold_of[rel] = teacher_fold_id
            provenance.append(TeacherProvenance(
                teacher_fold_id=teacher_fold_id,
                student_outer_fold=k,
                role="training_target",
                n_teacher_train=len(inner_tr),
                training_patient_ids_sha256=patient_ids_hash(
                    ids[i] for i in inner_tr),
                n_held_out=len(test_ids),
                lam=lam,
                lambda_selection=selection,
                feature_names_sha256=feat_hash,
                fit_timestamp_utc=now().isoformat(),
            ))
        if np.isnan(eta_train).any():
            raise RuntimeError(f"outer fold {k}: unfilled training target")
        pct_train = within_train_percentile(eta_train)
        for rel, idx in enumerate(train_idx):
            training_targets.append({
                "patient_id": ids[idx],
                "student_outer_fold": k,
                "teacher_fold_id": teacher_fold_of[rel],
                "teacher_score_eta": float(eta_train[rel]),
                "teacher_target_percentile": float(pct_train[rel]),
            })

        # --- held-out reference: teacher on full outer-train only ---
        teacher_fold_id = f"outer{k}/reference"
        assert_disjoint(train_ids, test_ids,
                        context=teacher_fold_id + " vs student test")
        prep, beta, lam, selection = _fit_teacher(
            X[train_idx], times[train_idx], events[train_idx],
            fixed_lambda, lambda_grid)
        eta_test = _prep_apply(X[test_idx], prep) @ beta
        pct_test = train_referenced_percentile(eta_train, eta_test)
        provenance.append(TeacherProvenance(
            teacher_fold_id=teacher_fold_id,
            student_outer_fold=k,
            role="held_out_reference",
            n_teacher_train=len(train_idx),
            training_patient_ids_sha256=patient_ids_hash(train_ids),
            n_held_out=len(test_ids),
            lam=lam,
            lambda_selection=selection,
            feature_names_sha256=feat_hash,
            fit_timestamp_utc=now().isoformat(),
        ))
        for rel, idx in enumerate(test_idx):
            held_out_reference.append({
                "patient_id": ids[idx],
                "student_outer_fold": k,
                "teacher_fold_id": teacher_fold_id,
                "reference_score_eta": float(eta_test[rel]),
                "reference_percentile_train_referenced":
                    float(pct_test[rel]),
            })

    return NestedTeacherResult(training_targets, held_out_reference,
                               provenance)

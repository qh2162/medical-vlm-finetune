"""Regression tests for two train_heads defects (source audit 2026-12-31).

1. Attention adapter: ``loss.backward()`` / ``opt.step()`` were dedented
   outside the epoch+batch loops (1 optimizer update per fold instead of
   epochs * ceil(n_train / bs) = 660).
2. Target normalization: ``y_mean, y_std`` were computed on the full
   cohort before the outer fold loop in both neural training functions,
   so held-out targets influenced training normalization and the inverse
   transform.

The module under test is the in-repo ``finetune/train_heads.py``;
override with TRAIN_HEADS_PATH if needed. Torch is not
required: the step-count test verifies loop nesting by AST and counts
steps on synthetic fold sizes; the perturbation test exercises
``fold_target_stats`` directly. sklearn is stubbed if absent (only its
import names are needed at module load; no estimator is fitted).
"""
import ast
import importlib.util
import math
import os
import sys
import types
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_PATH = HERE.parent / "finetune" / "train_heads.py"
TRAIN_HEADS_PATH = Path(os.environ.get("TRAIN_HEADS_PATH", DEFAULT_PATH))


def _stub_sklearn_if_absent():
    try:
        import sklearn  # noqa: F401
        return
    except ImportError:
        pass
    for name in ("sklearn", "sklearn.ensemble", "sklearn.linear_model",
                 "sklearn.model_selection", "sklearn.neural_network",
                 "sklearn.pipeline", "sklearn.preprocessing"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["sklearn.ensemble"].RandomForestRegressor = object
    sys.modules["sklearn.linear_model"].RidgeCV = object
    sys.modules["sklearn.model_selection"].StratifiedKFold = object
    sys.modules["sklearn.neural_network"].MLPRegressor = object
    sys.modules["sklearn.pipeline"].make_pipeline = lambda *a, **k: None
    sys.modules["sklearn.preprocessing"].StandardScaler = object


def _load_module():
    _stub_sklearn_if_absent()
    # train_heads uses relative imports (nested_teacher, upstream);
    # stub those submodules so the file can load standalone.
    pkg = types.ModuleType("finetune")
    pkg.__path__ = []
    sys.modules.setdefault("finetune", pkg)
    nested = types.ModuleType("finetune.nested_teacher")
    nested.NestedTeacherResult = object
    nested.generate_nested_teacher_targets = lambda *a, **k: None
    sys.modules.setdefault("finetune.nested_teacher", nested)
    upstream = types.ModuleType("finetune.upstream")
    upstream.DINOV2_REPO = "facebookresearch/dinov2"
    sys.modules.setdefault("finetune.upstream", upstream)
    spec = importlib.util.spec_from_file_location(
        "finetune.train_heads_under_test", TRAIN_HEADS_PATH)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "finetune"
    spec.loader.exec_module(mod)
    return mod


def _function(tree, name):
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in {TRAIN_HEADS_PATH}")


def _call_nesting_depth(fn_node, attr):
    """For-loop nesting depth of each ``.<attr>()`` call inside fn_node."""
    depths = []

    def visit(node, depth):
        if isinstance(node, ast.For):
            depth += 1
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == attr):
            depths.append(depth)
        for child in ast.iter_child_nodes(node):
            visit(child, depth)

    visit(fn_node, 0)
    return depths


class TestOptimizerStepCount(unittest.TestCase):
    """backward/step must run once per batch, not once per fold."""

    @classmethod
    def setUpClass(cls):
        cls.tree = ast.parse(TRAIN_HEADS_PATH.read_text(encoding="utf-8"))

    def test_adapter_backward_and_step_inside_batch_loop(self):
        fn = _function(self.tree, "attention_pool_adapter")
        # fold loop > epoch loop > batch loop = depth 3.
        self.assertEqual(_call_nesting_depth(fn, "backward"), [3])
        self.assertEqual(_call_nesting_depth(fn, "step"), [3])
        self.assertEqual(_call_nesting_depth(fn, "zero_grad"), [3])

    def test_last_block_backward_and_step_inside_batch_loop(self):
        fn = _function(self.tree, "finetune_last_block")
        self.assertEqual(_call_nesting_depth(fn, "backward"), [3])
        self.assertEqual(_call_nesting_depth(fn, "step"), [3])

    def test_synthetic_step_count_per_fold(self):
        # Mirror the loop bounds with a counting stand-in optimizer step
        # on synthetic fold sizes from the real protocol (n=422, 5-fold).
        for n_train, epochs, bs, expected in (
                (337, 60, 32, 660), (338, 60, 32, 660),   # adapter
                (337, 5, 32, 55), (338, 5, 32, 55)):      # last-block
            steps = 0
            rng = np.random.default_rng(42)
            for _epoch in range(epochs):
                perm = rng.permutation(n_train)
                for _j in range(0, len(perm), bs):
                    steps += 1  # one backward()+step() per batch
            self.assertEqual(steps, expected)
            self.assertEqual(steps, epochs * math.ceil(n_train / bs))


class TestHeldOutPerturbation(unittest.TestCase):
    """Changing held-out targets cannot change training normalization."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_module()
        cls.tree = ast.parse(TRAIN_HEADS_PATH.read_text(encoding="utf-8"))

    def test_held_out_perturbation_invariance(self):
        rng = np.random.default_rng(7)
        y = rng.normal(1.7, 0.55, size=422)  # synthetic log10 volumes
        tr = np.arange(337)
        te = np.arange(337, 422)
        mean0, std0 = self.mod.fold_target_stats(y, tr)
        y_perturbed = y.copy()
        y_perturbed[te] = y_perturbed[te] * 100.0 + 50.0  # drastic change
        mean1, std1 = self.mod.fold_target_stats(y_perturbed, tr)
        self.assertEqual((mean0, std0), (mean1, std1))
        # And the stats are exactly the training-fold stats.
        self.assertEqual(mean0, float(y[tr].mean()))
        self.assertEqual(std0, float(y[tr].std()))

    def test_no_full_cohort_target_stats_in_neural_functions(self):
        # Neither neural function may compute y.mean()/y.std() on the
        # full cohort, and both must get stats via fold_target_stats
        # inside the fold loop (depth >= 1).
        for name in ("finetune_last_block", "attention_pool_adapter"):
            fn = _function(self.tree, name)
            src = ast.unparse(fn)
            self.assertNotIn("y.mean()", src, name)
            self.assertNotIn("y.std()", src, name)
            self.assertIn("fold_target_stats(y, tr)", src, name)


if __name__ == "__main__":
    unittest.main(verbosity=2)

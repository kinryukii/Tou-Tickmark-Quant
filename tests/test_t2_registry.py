import unittest

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from tickmark import methods, registry


class T2RegistryTests(unittest.TestCase):
    def test_shared_ridge_uses_registered_parameters(self):
        spec = registry.describe("T2")
        self.assertEqual(spec["label"], "industry minus parent total return")
        self.assertEqual(spec["fit_scope"], "shared_across_industries")
        self.assertEqual(spec["feature_inputs"], ["daily", "one_minute"])
        self.assertEqual(tuple(spec["methods"]), methods.list_methods("T2"))
        self.assertEqual(tuple(spec["methods"]), ("ridge",))
        model = methods._model("ridge")
        self.assertIsInstance(model[0], StandardScaler)
        self.assertIsInstance(model[-1], Ridge)
        self.assertEqual(model[-1].alpha, spec["methods"]["ridge"]["alpha"])
        model.fit([[-2.0], [-1.0], [1.0], [2.0]], [-.02, -.01, .01, .02])
        low, high = model.predict([[-1.0], [1.0]])
        self.assertLess(low, 0)
        self.assertGreater(high, 0)

    def test_baselines_and_optional_t1_inputs(self):
        spec = registry.describe("T2")
        self.assertEqual(spec["baselines"],
                         ["relative_strength_20_sessions", "t1_oof_own_return_difference"])
        rules = spec["baseline_contracts"]
        simple = rules["relative_strength_20_sessions"]
        self.assertEqual(simple["score_field"], "simple_baseline")
        self.assertEqual(simple["rank_within"], ["decision_at", "benchmark"])
        t1 = rules["t1_oof_own_return_difference"]
        self.assertFalse(t1["required_for_fit"])
        self.assertIn("own_return_OOF", t1["score"])
        self.assertIn("execution_start", t1["require_same"])

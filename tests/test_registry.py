import unittest

from tickmark import methods, registry


class RegistryTests(unittest.TestCase):
    def test_registered_t4_parameters_are_the_ones_fitted(self):
        spec = registry.describe("T4")
        self.assertEqual(tuple(spec["methods"]), methods.list_methods("T4"))
        self.assertEqual(spec["baselines"], ["always_immediate", "fixed_time"])
        self.assertEqual(spec["fit_by"], ["buy", "sell"])
        self.assertEqual(spec["unit"], "bps")
        for name, parameters in spec["methods"].items():
            for side in spec["fit_by"]:
                model = methods._model(name)
                self.assertEqual({key: model.get_params()[key] for key in parameters}, parameters)
                value = 2.0 if side == "buy" else -2.0
                model.fit([[0.0], [1.0], [2.0]], [value] * 3)
                self.assertAlmostEqual(model.predict([[1.5]])[0], value)

    def test_snapshot_is_detached_and_unknown_target_rejected(self):
        spec = registry.describe("T4")
        spec["methods"]["shallow_gbr"]["max_depth"] = 1234
        self.assertNotEqual(registry.describe("T4")["methods"]["shallow_gbr"]["max_depth"], 1234)
        with self.assertRaises(KeyError):
            registry.describe("unregistered")

    def test_public_registry_distinguishes_weights_from_legacy_volume(self):
        import sys
        from unittest.mock import patch
        from tickmark import __main__ as cli

        with patch.object(sys, "argv", ["tickmark", "registry", "--all"]):
            catalog, code = cli.main()
        self.assertEqual(code, 0)
        self.assertEqual(list(catalog), [f"T{n}" for n in range(1, 9)])
        self.assertEqual(catalog["T7"]["method_kind"], "allocation_rule")
        self.assertEqual(catalog["T7"]["unit"], "fraction of NAV and shares")
        self.assertEqual(catalog["T8"]["method_kind"], "portfolio_evaluation")
        self.assertEqual(catalog["T8"]["methods"], {})
        self.assertEqual(registry.component("T8_ACTION_V3")["upstream_outputs"]["T7"], catalog["T7"]["schema"])
        self.assertFalse(registry.component("T7_CAPACITY")["active_component"])
        self.assertEqual(registry.frozen_legacy_spec("T7_CAPACITY")["unit"], "shares")
        self.assertEqual(registry.frozen_legacy_spec("T8_CAPACITY_V2")["upstream_outputs"]["T7"],
                         "volume_q20_shares")

    def test_t5_v4_public_plan_does_not_register_untrained_methods(self):
        import sys
        from unittest.mock import patch
        from tickmark import __main__ as cli

        original = registry.component("T5")
        with patch.object(sys, "argv", ["tickmark", "registry", "--target", "T5"]):
            public, code = cli.main()
        self.assertEqual(code, 0)
        plan = public.pop("training_plan")
        self.assertEqual(public, original)
        self.assertNotIn("training_plan", registry.describe("T5"))
        self.assertEqual(tuple(public["methods"]), ("shallow_gbr",))
        self.assertEqual((plan["id"], plan["status"]), ("T5-V4", "development"))
        self.assertFalse(plan["development"]["formal_test"])
        self.assertIn("tickmark.t5_r2 ", plan["development"]["policy_entry"])
        self.assertIn("--gbr-workers 4", plan["development"]["entry"])
        self.assertEqual(plan["development"]["event_clock"], "t5-simple-event-asof-v2")
        self.assertEqual(plan["development"]["methods"]["B"]["id"], "T5-V4-B")
        self.assertEqual(plan["development"]["performance_rounds"], [5, 10])
        self.assertEqual(set(plan["routes"]), {"T5-V4-" + route for route in "ABCD"})
        self.assertIn("M634", plan["proposed_estimators"])
        self.assertIn(plan["comparators"]["M096"], public["research_methods"])
        self.assertEqual(plan["remaining_fractions"], [[0, 1], [0, 0.5, 1], [0, 0.25, 0.5, 0.75, 1]])
        self.assertEqual(plan["b_nav_fractions"], [0.0005, 0.001, 0.002, 0.004, 0.008])
        with patch.object(sys, "argv", ["tickmark", "registry", "--all"]):
            catalog, code = cli.main()
        self.assertEqual(code, 0)
        self.assertEqual(catalog["T5"]["training_plan"], plan)
        self.assertNotIn("training_plan", catalog["T4"])

    def test_market_state_entry_uses_same_frozen_snapshot_as_standalone(self):
        import sys
        from unittest.mock import patch
        from tickmark import __main__ as cli, t1_market_data

        with patch.object(sys, "argv", ["tickmark", "status", "--target", "T1", "--historical-replay",
                                        "--market-state", "--historical-snapshot", "example"]), patch.object(
                t1_market_data, "preflight", return_value={"ready": False}) as checked:
            state, code = cli.main()
        self.assertEqual((state, code), ({"ready": False}, 0))
        self.assertEqual(checked.call_args.args[-1], "example")

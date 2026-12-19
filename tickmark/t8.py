"""Run the registered T8 account-action model in its configured data domain."""
import math

from . import layout, pipeline, registry, storage
from .resources import JobMeter


def engineering_root(project, *, legacy=False):
    from . import account, labels, t8_data, t8_fixture
    modules = [account, labels, t8_fixture]
    if not legacy:
        from . import t7_position
        modules.append(t7_position)
    identity = storage.digest([storage.file_hash(module.__file__) for module in modules]
                              + [t8_data.LEGACY_FEATURE_VERSION if legacy else t8_data.FEATURE_VERSION,
                                 t8_data.LABEL_VERSION])
    root = project.path("training", "engineering", "fixtures", "t8-" + identity[:16])
    storage.publish(root, lambda staging: t8_fixture.write_fixture(staging, legacy=legacy, project=project))
    layout.check_tree(root)
    return root


def command(action, *, legacy=False):
    from . import t8_data

    project = pipeline.LAYOUT
    synthetic = action == "acceptance"
    scope = "engineering" if synthetic else "development"
    target = "T8_CAPACITY_V2" if legacy else "T8"
    root = engineering_root(project, legacy=legacy) if synthetic else project.data
    state = t8_data.preflight(root, cutoff=pipeline.CUTOFF, legacy=legacy, project=project, scope=scope)
    expected_kind = "synthetic" if synthetic else "real"
    if state["ready"] and state.get("kind") != expected_kind:
        state.update(ready=False, status="wrong_delivery_kind", missing=[expected_kind + " T8 delivery"])
    state.update(target=target, scope=scope, data_root=str(root))
    if action == "status":
        return state, 0
    if not state["ready"]:
        state.update(real_training_started=False, observation_rows_read=0, fit_count=0,
                     registered_methods=registry.describe("T8_CAPACITY_V2" if legacy else "T8_ACTION_V3")["methods"])
        dest = project.path("training", scope, "t8", "last_preflight_v2.json" if legacy else "last_preflight.json")
        if not dest.is_file() or storage.read(dest) != state:
            storage.atomic_write(dest, state)
        return {**state, "receipt": str(dest)}, 2

    meter = JobMeter()
    from . import t8_fit

    def run():
        def rows():
            return t8_data.iter_t8(root, cutoff=state["cutoff"], delivery_id=state["delivery_id"], legacy=legacy,
                                   project=project, scope=scope, position_sha256=state.get("position_sha256"))
        return t8_fit.fit(project, scope, state, pipeline.CONFIG, meter, rows)

    result = run()
    model = t8_fit.load_model(result["final_model"])
    feature_count = len(t8_data.LEGACY_FEATURES if legacy else t8_data.FEATURES)
    if model.n_features_in_ != feature_count or not math.isfinite(float(model.predict([[0.] * feature_count])[0])):
        raise ValueError("T8 saved model failed the registry feature or reload check")
    if not result["final_train_rows"] or not result["oof_rows"]:
        raise ValueError("T8 requires a mature final fit and forward out-of-fold evidence")
    summary = {**result, "target": target, "scope": scope, "kind": expected_kind,
               "delivery_id": state["delivery_id"], "cutoff": state["cutoff"],
               "model_reload_verified": True}
    if synthetic:
        repeat = run()
        if (repeat["fit_count"] or repeat["incremental_bytes"]
                or repeat["model_sha256"] != result["model_sha256"]
                or repeat["identity"] != result["identity"]):
            raise ValueError("Identical T8 fit duplicated payloads or changed model identity")
        summary.update(status="synthetic_acceptance_passed", real_observation_rows=0,
                       repeat_new_fits=repeat["fit_count"], repeat_payload_bytes=repeat["incremental_bytes"])
    else:
        summary.update(status="development_fit_complete")
    summary["resources"] = meter.snapshot()
    receipt = "acceptance" if synthetic else "last_fit"
    dest = project.path("results", scope, "t8", receipt + ("_v2.json" if legacy else ".json"))
    storage.atomic_write(dest, summary)
    return {**summary, "receipt": str(dest)}, 0
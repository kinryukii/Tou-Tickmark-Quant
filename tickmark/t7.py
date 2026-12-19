"""T7 development and engineering entry points."""
from . import pipeline, storage
from .resources import JobMeter


def command(action):
    from . import t7_samples

    project = pipeline.LAYOUT
    synthetic = action == "acceptance"
    scope = "engineering" if synthetic else "development"
    root = project.data
    if synthetic:
        from . import t4_fixture
        root = project.path("training", scope, "fixtures", "t4-" + storage.file_hash(t4_fixture.__file__)[:16])
        t4_fixture.write_fixture(root)

    from . import t7_sip_delivery as sip_delivery
    use_sip = not synthetic and sip_delivery.paths(project)[0].is_file()
    state = (sip_delivery.preflight(project, pipeline.CUTOFF) if use_sip
             else t7_samples.preflight(root, cutoff=pipeline.CUTOFF))
    expected_kind = "synthetic" if synthetic else "real"
    if state["ready"] and state["kind"] != expected_kind:
        state.update(ready=False, status="wrong_delivery_kind", missing=[expected_kind + " T7 delivery"])
    state.update(target="T7", scope=scope, data_root=str(root))
    if action == "status":
        return state, 0
    if not state["ready"]:
        state.update(real_training_started=False, observation_rows_read=0, fit_count=0)
        dest = project.path("training", scope, "t7", "last_preflight.json")
        if not dest.is_file() or storage.read(dest) != state:
            storage.atomic_write(dest, state)
        return {**state, "receipt": str(dest)}, 2

    from . import t7_fit
    meter = JobMeter()
    delivery = state["delivery_id"]
    cutoff = state["cutoff"]

    from . import data, minutes, t4_data
    sample_recipe = dict(
        feature_names=list(t7_samples.FEATURES), feature_version=t7_samples.FEATURE_VERSION,
        label_version=t7_samples.LABEL_VERSION, baseline_lookback=t7_samples.LOOKBACK,
        sampling_implementation={m.__name__: storage.file_hash(m.__file__)
                                 for m in (data, minutes, t4_data, t7_samples)},
    )

    if use_sip:
        from . import t7_roster, t7_sip, t7_lookup
        sample_recipe.update(
            feature_version=t7_sip.FEATURE_VERSION, label_version=t7_sip.LABEL_VERSION,
            plan_sha256=state["plan_sha256"], source="AlgoSeek US Equities TAQ Extended minute bars",
            sampling_implementation={m.__name__: storage.file_hash(m.__file__)
                                     for m in (t7_samples, t7_roster, t7_sip, t7_lookup, sip_delivery)},
        )

    query_usage = {}

    def run():
        coverage = {}

        def rows(db):
            if use_sip:
                yield from sip_delivery.rows(project, delivery, coverage, query_usage)
            else:
                yield from t7_samples.iter_samples(root, cutoff=cutoff, delivery_id=delivery, scratch_db=db)

        return t7_fit.fit(
            rows,
            project.scope("training", scope), project.scope("results", scope),
            delivery_id=delivery, cutoff=cutoff,
            sample_recipe=sample_recipe, shared_sample_scratch=True,
            verify_delivery=(None if use_sip else lambda: t7_samples.verify_delivery(root, cutoff=cutoff, delivery_id=delivery)),
            source_coverage=coverage if use_sip else None,
            min_train_dates=pipeline.CONFIG["first_train_dates"], fold_dates=pipeline.CONFIG["fold_dates"],
            resource_snapshot=meter.snapshot, participation_rate=float(state["execution"]["participation"]),
        )

    first = run()
    model = t7_fit.load_model(first["final_model"])
    if model.n_features_in_ < 2 or first["final_train_rows"] < 2:
        raise ValueError("Incomplete T7 final model")
    summary = dict(target="T7", scope=scope, delivery_id=delivery, cutoff=cutoff,
                   first_date=first["first_date"], last_date=first["last_date"], panel_rows=first["panel"]["rows"],
                   final_train_rows=first["final_train_rows"], paired_oof_rows=first["scores"]["paired/model"]["rows"],
                   final_model=str(first["final_model"]), report=str(first["report"]),
                   registration=first["registration"], new_fits=first["fit_count"],
                   incremental_payload_bytes=first["incremental_bytes"], scratch_peak_bytes=first["scratch_peak_bytes"])
    if not synthetic:
        summary.update(status="development_fit_complete", resources=meter.snapshot())
        if use_sip:
            summary["query_io"] = query_usage
        dest = project.path("training", scope, "t7", "last_fit.json")
        storage.atomic_write(dest, summary)
        return {**summary, "receipt": str(dest)}, 0

    if not summary["paired_oof_rows"]:
        raise ValueError("T7 engineering acceptance requires paired out-of-fold predictions")
    repeated = run()
    if (repeated["fit_count"] or repeated["incremental_bytes"] or
            repeated["final_model"] != first["final_model"] or repeated["report"] != first["report"]):
        raise ValueError("Repeated T7 engineering fit duplicated a payload or changed its identity")
    summary.update(status="synthetic_acceptance_passed", real_observation_rows=0,
                   repeat_new_fits=repeated["fit_count"], repeat_payload_bytes=repeated["incremental_bytes"],
                   resources=meter.snapshot())
    dest = project.path("results", scope, "t7", "acceptance.json")
    storage.atomic_write(dest, summary)
    return {**summary, "receipt": str(dest)}, 0

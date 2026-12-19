"""Five paired synthetic optimization checks for the T3 EMOS kernel."""

import argparse
from importlib.metadata import version
from math import erf, exp, pi, sqrt
import platform
from statistics import median
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

from . import storage, t3_emos_model as model
from .resources import JobMeter


ROUNDS = (
    "variance column and response conditioning",
    "analytic CRPS gradient",
    "preceding-fold and nested valid starts",
    "vectorized predictive and interval scores",
    "prefix-sum whole-session block bootstrap",
)
KIND = "synthetic_t3_emos_optimization_v1"
DAYS = 737
NATIVE_TOLERANCE = 5e-8


def _fixture():
    rng = np.random.default_rng(942731)
    counts = rng.integers(200, 257, size=DAYS)
    rows = int(counts.sum())
    volatility = rng.lognormal(-4.4, 0.7, size=rows)
    disagreements = rng.normal(0, 0.016, size=rows)
    stress = np.repeat(rng.lognormal(0, 0.12, size=DAYS), counts)
    scale = np.sqrt(0.004**2 + 0.73 * volatility**2 + 1.03 * disagreements**2)
    error = rng.normal(size=rows) * scale * stress
    weights = np.repeat(1.0 / counts / DAYS, counts)
    daily = rng.normal(0, 0.003, size=DAYS)
    daily[rng.choice(DAYS, size=46, replace=False)] = np.nan
    return (error, volatility, disagreements, weights), counts, daily


def _solver_fixture(panel):
    error, volatility, disagreements, weights = panel
    observed = np.abs(error)
    variance = np.array([np.ones_like(observed), volatility**2, disagreements**2])
    return observed, variance, weights


def _reference_score(error, sigma):
    z = abs(error) / sigma
    density = sqrt(2 / pi) * exp(-0.5 * z**2)
    return abs(error) * erf(z / sqrt(2)) + sigma * (density - 1 / sqrt(pi))


def _control_fit(fixture, *, conditioned, gradient):
    """Hold the model, objective and initial native coefficients fixed across solver comparisons."""
    observed, variance, weights = fixture
    response_scale = np.median(observed)
    if conditioned:
        divisor = variance.mean(axis=1) / response_scale**2
        design = variance / variance.mean(axis=1)[:, None]
    else:
        divisor = np.ones(len(variance))
        design = variance / response_scale**2
    response = observed / response_scale
    inverse_sqrt_pi = 1 / sqrt(pi)

    def loss(parameters):
        sigma = np.sqrt(np.einsum("i,ij->j", parameters, design))
        z = response / sigma
        density = sqrt(2 / pi) * np.exp(-0.5 * z**2)
        values = response * (2 * ndtr(z) - 1) + sigma * (density - inverse_sqrt_pi)
        objective = float(np.sum(weights * values))
        if not gradient:
            return objective
        slope = weights * (density - inverse_sqrt_pi) / (2 * sigma)
        return objective, np.einsum("ij,j->i", design, slope)

    minimum = 0.0001**2 * divisor[0]
    initial = np.array([0.004**2, 0.5, 0.5]) * divisor
    outcome = minimize(loss, initial, jac=gradient, method="L-BFGS-B",
                       bounds=[(minimum, None), (0, None), (0, None)],
                       options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 500, "maxls": 50})
    if not np.isfinite(outcome.fun):
        raise ValueError("Non-finite optimizer control")
    return {"objective": float(response_scale * outcome.fun),
            "evaluations": outcome.nfev, "iterations": outcome.nit, "converged": bool(outcome.success)}


def _fit_endpoint(panel, previous=None):
    error, volatility, disagreement, weights = panel
    baseline = model.fit(error, volatility, None, weights, previous=previous[0] if previous else None)
    challenger = model.fit(error, volatility, disagreement, weights,
                           previous=previous[1] if previous else None, nested=baseline)
    return baseline, challenger


def _objectives(panel, fitted):
    error, volatility, disagreement, weights = panel
    return [float(np.average(model.scores(error, model.predict(result, volatility, disagreement))[:, 0],
                             weights=weights)) for result in fitted]


def _reference_scores(error, sigma):
    result = []
    for residual, standard_deviation in zip(error, sigma, strict=True):
        radius = model.Z80 * standard_deviation
        lower = residual < -radius
        upper = residual > radius
        result.append((_reference_score(residual, standard_deviation), not (lower or upper),
                       2 * radius + (10 * (abs(residual) - radius) if lower or upper else 0),
                       2 * radius, lower, upper))
    return np.asarray(result)


def _reference_interval(values, *, block_days=20, repeats=2000, seed=173):
    full, tail = divmod(len(values), block_days)
    generator = np.random.default_rng(seed)
    starts = generator.integers(0, len(values) - block_days + 1, size=(repeats, full + bool(tail)))
    # Materialize the exact draws independently of the prefix sum implementation.
    draws = (starts[:, :, None] + np.arange(block_days)).reshape(repeats, -1)[:, :len(values)]
    sample = values[draws]
    counts = np.isfinite(sample).sum(axis=1)
    sums = np.nansum(sample, axis=1)
    return np.quantile(sums[counts > 0] / counts[counts > 0], [0.025, 0.975]).tolist()


def _timed_pair(meter, number, reference, candidate, repeats):
    timings = [[], []]
    values = [None, None]
    for repeat in range(repeats):
        order = (0, 1) if repeat % 2 == 0 else (1, 0)
        for side in order:
            before = perf_counter()
            values[side] = (reference, candidate)[side]()
            timings[side].append(perf_counter() - before)
    reference_median, candidate_median = (median(items) for items in timings)
    return values, {
        "round": number, "optimization": ROUNDS[number - 1],
        "reference_seconds": timings[0], "candidate_seconds": timings[1],
        "reference_median_seconds": reference_median, "candidate_median_seconds": candidate_median,
        "reference_over_candidate_speed": reference_median / candidate_median,
        "process_peak_to_date": meter.snapshot(),
    }


def _boundary_checks():
    sigma = np.full(7, 0.01)
    edge = model.Z80 * sigma[0]
    errors = np.array([-0.1, -edge, 0, edge, 0.1, -0.01, 0.002])
    np.testing.assert_allclose(model.scores(errors, sigma), _reference_scores(errors, sigma), atol=1e-14)
    np.testing.assert_array_equal(model.scores(errors, sigma)[[1, 3], 1], [1, 1])
    zeros = np.zeros(64)
    base = model.fit(zeros, zeros, None, np.ones_like(zeros))
    nested = model.fit(zeros, zeros, zeros, np.ones_like(zeros), nested=base)
    np.testing.assert_allclose(model.predict(nested, zeros, zeros), 0.0001, rtol=1e-10, atol=1e-14)
    if not np.isfinite(nested).all() or model.paired_interval(np.arange(39.0)) is not None:
        raise ValueError("Boundary check failed")
    return ["inclusive interval endpoints", "degenerate variance floor", "insufficient-date bootstrap"]


def benchmark(*, repeats=3):
    if repeats < 3:
        raise ValueError("At least three measurements per side are required")
    meter = JobMeter()
    panel, counts, daily = _fixture()
    solver = _solver_fixture(panel)
    records = []
    with threadpool_limits(limits=1):
        for number, reference, candidate in (
            (1, (False, False), (True, False)),
            (2, (True, False), (True, True)),
        ):
            def run(configuration):
                conditioned, gradient = configuration
                return _control_fit(solver, conditioned=conditioned, gradient=gradient)

            (before, after), duration = _timed_pair(meter, number, lambda: run(reference),
                                                   lambda: run(candidate), repeats)
            delta = after["objective"] - before["objective"]
            if not after["converged"] or delta > NATIVE_TOLERANCE or (number == 2 and abs(delta) > NATIVE_TOLERANCE):
                raise ValueError(f"Solver round {number} failed the objective check: {before}, {after}")
            records.append(dict(duration, reference=before, candidate=after, native_crps_delta=delta))

        earlier_length = int(counts[:-20].sum())
        previous = _fit_endpoint(tuple(column[:earlier_length] for column in panel))
        (cold, warm), duration = _timed_pair(meter, 3, lambda: _fit_endpoint(panel),
                                             lambda: _fit_endpoint(panel, previous), repeats)
        cold_score, warm_score = _objectives(panel, cold), _objectives(panel, warm)
        if (abs(warm_score[1] - records[1]["candidate"]["objective"]) > NATIVE_TOLERANCE
                or warm_score[1] > warm_score[0] + 1e-12
                or np.max(np.abs(np.subtract(cold_score, warm_score))) > NATIVE_TOLERANCE):
            raise ValueError("Final production fit differs from independent CRPS or violates nesting")
        records.append(dict(duration, initial_history_rows=earlier_length, reference_crps=cold_score,
                            candidate_crps=warm_score, max_abs_delta=float(np.max(np.abs(
                                np.subtract(cold_score, warm_score))))))

        length = int(counts[-20:].sum())
        error, volatility, disagreements, _ = tuple(column[-length:] for column in panel)
        sigma = model.predict(warm[1], volatility, disagreements)
        (expected, actual), duration = _timed_pair(meter, 4, lambda: _reference_scores(error, sigma),
                                                    lambda: model.scores(error, sigma), repeats)
        np.testing.assert_allclose(actual, expected, atol=2e-14, rtol=0)
        records.append(dict(duration, validation_rows=length, max_abs_delta=float(np.max(np.abs(actual - expected)))))

        (expected, actual), duration = _timed_pair(meter, 5, lambda: _reference_interval(daily),
                                                    lambda: model.paired_interval(daily), repeats)
        np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)
        records.append(dict(duration, block_days=20, draws=2000, gaps=int(np.isnan(daily).sum()),
                            max_abs_delta=float(np.max(np.abs(np.subtract(actual, expected))))))
        checks = _boundary_checks()

    return {"kind": KIND, "training_rows": int(counts.sum()), "training_days": DAYS,
            "repetitions": repeats, "blas_threads": 1, "rounds": records, "boundary_checks": checks}


def _implementation():
    return {"benchmark_sha256": storage.file_hash(__file__), "model_sha256": storage.file_hash(model.__file__),
            "python": platform.python_version(), "packages": {name: version(name) for name in
                                                               ("numpy", "scipy", "threadpoolctl")}}


def _path(layout, benchmark_id):
    if len(benchmark_id) != 64 or any(c not in "0123456789abcdef" for c in benchmark_id):
        raise ValueError("Expected the complete benchmark SHA-256")
    return layout.path("results", "engineering", "t3", "emos", benchmark_id, "benchmark.json")


def read_receipt(layout, benchmark_id):
    receipt = storage.read(_path(layout, benchmark_id))
    if (storage.digest(receipt) != benchmark_id or receipt["kind"] != KIND
            or receipt["implementation"] != _implementation()
            or receipt["training_rows"] < 160000 or receipt["training_days"] != DAYS
            or [item["optimization"] for item in receipt["rounds"]] != list(ROUNDS)
            or receipt["repetitions"] < 3
            or len(receipt["boundary_checks"]) != 3):
        raise ValueError("Invalid or stale T3 EMOS five-round benchmark")
    return receipt


def publish(layout, *, repeats=3):
    receipt = dict(benchmark(repeats=repeats), implementation=_implementation())
    benchmark_id = storage.digest(receipt)
    path = _path(layout, benchmark_id)
    if not path.is_file():
        storage.publish(path.parent, lambda staging: storage.write(staging / path.name, receipt))
    read_receipt(layout, benchmark_id)
    return dict(receipt, benchmark_id=benchmark_id, receipt=str(path))


def main():
    from .pipeline import LAYOUT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--verify", metavar="BENCHMARK_ID")
    args = parser.parse_args()
    result = read_receipt(LAYOUT, args.verify) if args.verify else publish(LAYOUT, repeats=args.repeats)
    print(storage.encode(result).decode("utf-8"), flush=True)


if __name__ == "__main__":
    main()

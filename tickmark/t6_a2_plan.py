"""Registered design for the T6 daily A2 experiment. No trading or formal path."""
from pathlib import Path
import re

from . import pipeline, storage, t3_direction_features, t6_overnight_proxy_fit as overnight
from .layout import safe_child

LAYOUT = pipeline.LAYOUT
END = overnight.CUTOFF
NAME = "a2-overnight-v1"
SCOPE = LAYOUT.scope("training", "development")
T = overnight.QUANTILES
OUTER = "2018-01-01"
INNER = ("2015-01-01", "2016-01-01", "2017-01-01", OUTER)
DAYS = overnight.FOLD_DAYS
A2 = (
    "ret_1d", "ret_3d", "ret_5d", "ret_10d", "ret_20d", "ret_40d", "ret_60d", "ret_120d",
    "price_vs_ma10", "price_vs_ma20", "price_vs_ma50", "price_vs_ma120",
    "ma10_vs_ma20", "ma20_vs_ma50", "ma50_vs_ma120", "realized_vol_5d", "realized_vol_10d",
    "realized_vol_20d", "realized_vol_60d", "downside_vol_20d", "upside_vol_20d",
    "distance_from_high_20d", "distance_from_high_60d", "distance_from_low_20d",
    "distance_from_low_60d", "max_drawdown_20d", "max_drawdown_60d",
    "avg_volume_20d", "avg_volume_60d", "volume_ratio_5d_20d", "volume_ratio_20d_60d",
    "avg_dollar_volume_20d")
SHARED = tuple(t3_direction_features.ENHANCED_FEATURES)
RISK = ("gap_std20", "close_std20", "gap_down20", "gap_frequency120", "gap_worst120")
SECTOR = ("industry_std", "industry_down", "industry_return5")
SPY = ("spy_std", "spy_down", "spy_return5")
BETA = ("industry_market", "stock_market", "stock_industry", "residual_std", "market_risk", "industry_risk")
JOIN = tuple(c for c in SHARED if c not in {"ret_1","ret_5","ret_20","ret_60","volatility_20"})
FEATURES = {"P": A2, "A": A2 + RISK, "B": A2 + RISK + SECTOR,
            "C": A2 + RISK + SECTOR + SPY + BETA, "D": A2 + RISK + SPY,
            "F": SHARED, "G": A2 + RISK + SECTOR + SPY + BETA + JOIN}
# Five pre-specified recipes, all compared on exactly the same early walk-forward splits.
RECIPES = [dict(round=i+1, penalty=p, logistic=l, l1_ratio=r, depth=d, trees=n, learning_rate=a,
                min_leaf=m, ewma_decay=h)
           for i,(p,l,r,d,n,a,m,h) in enumerate((
               (.1,   .1,    .10, 2, 24, .05, 200, .94),
               (.01,  .01,   .15, 2, 48, .05, 120, .90),
               (.001, .001,  .20, 3, 48, .05, 120, .96),
               (.01,  .003,  .35, 3, 72, .035, 200, .97),
               (.001, .0003, .05, 3, 96, .025, 300, .98)))]
PROTOCOL = dict(
    target="T6", version=NAME, scope="exploratory historical daily proxy, 2025 exposed",
    cutoff_exclusive=END, formal=False, execution=False, features=FEATURES,
    legacy_equations_sha256="415935ebf06b448f0511a511e5ebca2cbb38f3fffee03431be8af33b412999ec",
    source="Verified 13F 300. Same executing CUSIP, vendor and units, no unbridged action. "
           "Historical daily proxy only. No proof of a published vintage at close+5.",
    legacy_transform="121 contiguous closes. 32 A2 formulas, volume levels and dollar volume divided "
                     "by own trailing 120-session means for split-scale invariance. No future fills.",
    information="close+5 UTC calendar proxy. No target as feature. Each label ends on actual "
                "session t+1 or t+5 and must mature strictly before fitting. No execution price.",
    shared="T3 enhanced projection on matching asset and clock only. No T3 labels. "
           "G excludes four overlapping returns and 20-session volatility. Never limits P.",
    base="E rolling Q05/90/95 of 120 gaps, 60 valid incl one last five. EWMA volatility ratio "
         "20 vs 120 clipped to [0.5,2]. Probability references expanding date mean and stock "
         "120-gap frequency compounded over five days.",
    outcomes="Signed next opening gap, adverse maximum overnight gap over five complete sessions "
             ">=5% and event-conditional Q50/Q90. S/U/H in units of prior close only.",
    schedule=dict(inner=INNER, outer=OUTER, fold_sessions=DAYS, train="all earlier mature",
                  final="all mature before cutoff, no holdout claims"),
    methods="L2 pinball offset P/A/B/C/D/F/G. L2 logistic by feature set. Elastic net, shallow "
            "LightGBM binary and quantiles P/F/G. P intercept calibrated on earlier mature OOF "
            "only. P L2 conditional severity. Discrete post-shock first recurrence hazard.",
    five_recipes=RECIPES, weights="equal dates then equal stocks, train only scaling",
    selection="earlier date-mean P Brier for logistic, elastic and binary trees separately. "
              "Mean delivered P pinball for quantile lambda, tree and EWMA separately. "
              "Conditional pinball for severity. Reuse P parameters for subgroups. "
              "First recipe breaks ties, first if no supported candidate. No outer optimization.",
    support="60 mature dates, 10 dates each tail for Q, 10 per class for logistic. "
            "Conditional severity 20 events on 10 dates. Recurrence requires 100 nonoverlapping "
            "5-session shock windows, 20 recurrences on 10 dates, use P logistic regularization.",
    instruments="model-missing rows kept. C->B->A->E. Score direct effects on matched rows. "
                "5% shock close as recovery landmark, independent windows separated by >5 sessions.",
    metrics="proper losses, calibration, top ceil(10%) alerts at prediction time (CUSIP tie), "
            "distinct shock recall, annual and five phase sensitivity, paired circular date "
            "bootstrap 95% blocks 10,5,20 days, 2000 replicates seed 611. No capital promotion.",
    eligibility="No production, capital or economic promotion on these development proxies.",
    resources="one process, one model thread, sequential folds, measured pilot before expansion")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def folder(role, *parts):
    return LAYOUT.path(role, "development", "t6", NAME, *parts)


def keyed(role, stage, key):
    require(isinstance(key, str) and re.fullmatch("[a-f0-9]{64}", key), "Invalid run key")
    return folder(role, stage, key)


def code(*names):
    return {name: storage.file_hash(Path(__file__).with_name(name+".py")) for name in names}


def seal(path, fields):
    files = {f.name: storage.file_hash(f) for f in path.iterdir() if f.is_file() and f.name!="seal.json"}
    storage.write(path/"seal.json", dict(fields=fields, files=files, digest=storage.digest([fields, files])))


def check(path, **expected):
    record = storage.read(safe_child(path, "seal.json"))
    fields, files = record["fields"], record["files"]
    require(storage.digest([fields, files]) == record["digest"] and
            all(fields[k] == v for k,v in expected.items()), "Artifact identity mismatch")
    for name, digest in files.items():
        require(storage.file_hash(safe_child(path, name)) == digest, "Changed artifact "+name)
    return record

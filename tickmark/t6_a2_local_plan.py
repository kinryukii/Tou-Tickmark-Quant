"""Pre-registered T6 independent learning units on the frozen A2 development panel."""
from . import storage
from .t6_a2_plan import (PROTOCOL as BASE, END, T, DAYS, OUTER, SCOPE, LAYOUT, FEATURES,
                         A2, RISK, SPY, SHARED, SECTOR, BETA, JOIN, check, seal, code,
                         require, keyed as parent_path)
from .t3_peer_groups import ANCHORS, PARENT
from tools.t3_sector_membership import PAIRS

NAME = "independent-risk-v1"
SECTORS=tuple(sorted(PAIRS))
THEMES=tuple(sorted(ANCHORS))
EXTRA=("theme_gap_vol20","theme_gap_dn20","stock_less_theme5","theme_corr120",
       "theme_beta120","residual_vol120","other_members_gap_down5_share_today")
FIELDS={"F1":A2, "F2":FEATURES["A"],"F3":FEATURES["D"],"F4":FEATURES["C"],
        "F5":FEATURES["F"],"F6":FEATURES["G"],"F7":FEATURES["D"]+EXTRA}
# All choices below are fixed before membership projection and any model comparisons.
ROUND=[
    dict(n=1,name="F1 independent control and F3 full history",lam=.1,logistic=.1,decay=.94),
    dict(n=2,name="smaller penalties and feature ablations",lam=.01,logistic=.01,
         elastic=.01,l1_ratio=.15,decay=.90),
    dict(n=3,name="recent 504 calendar sessions vs expanding",lam=.01,logistic=.01,
         trailing=504,decay=.96),
    dict(n=4,name="nonlinear comparison and intercept calibration",depth=2,trees=32,
         learning_rate=.05,min_leaf=32,decay=.97),
    dict(n=5,name="weak penalty and selection from preceding OOF",lam=.001,logistic=.001,decay=.98)]
REQUIREMENTS=dict(min_dates=60,tail_dates=10,per_class=10,distinct_shock_dates=3,
                  medium=250,tree=500,severity_events=20,severity_dates=10,
                  survival_windows=100,recurrences=20,recurrence_dates=10,prior_dates=60)
METHODS=("F1","F3","F2","F4","F5","F6","F7","light","recent","weak","tree")
PROTOCOL=dict(target="T6",version=NAME,scope="exploratory daily historical proxy, 2025 exposed, earlier "
              "development windows already examined. No execution, no formal access or capital claim.",
              panel=BASE["legacy_equations_sha256"],cutoff_exclusive=END,
              population="Every historical 13F CUSIP in frozen A2; all 11 SPDR families and 9 as-disclosed "
              "technology themes; all full stock histories, including unclassified. Ineligible retained.",
              timing="proxy close+5 minutes UTC incl short sessions. No vendor first-release evidence. "
              "Membership checked against as-of clock and available roster. No substitutions after the fact.",
              classification="T6 base T2/early SPDR, supplement only matched T3 single-sector intervals if "
              "CUSIP, quarter, rank and public clock agree. Suppress contradictory parents. Never backfill "
              "by present-day identity. N-PORT + independent EDGAR clock and complete replacement within "
              "eligible XLK only. Cross-themes allowed. No unadmitted SIC or inferential remapping.",
              industries=SECTORS,leaf=ANCHORS,parent=PARENT,
              theme_features="prior/decision known full sessions only, same ETF strategy segment; 60 of 120 "
              "joint pairs. Same-day already-known peer gaps at the decision, exclude self and missing.",
              isolation="each head uses that unit's own rows only, own scaler, weights and calibration. "
              "No pooled predictions as targets or features. Independent local empirical stock offsets.",
              tasks=BASE["outcomes"],stock_history=BASE["legacy_transform"],features=FIELDS,
              calendar="20-session expanding outer origins matching previous run starting "+OUTER+
              ", earlier historical blocks for inner OOF. All dates, labels and calibration maturity strict "
              "before current origin. Repeated nested prequential selection on older mature OOF only.",
              maturity="t+1 for next gap, t+5 for complete five-gap adverse event and recurrence",
              algorithms="T6 certified L2 pinball offset, L2 logit, EN, shallow LightGBM, intercept "
              "calibration, projected conditional Q50/Q90, discrete time hazard. Day-balanced. "
              "Every group and origin assessed independently for each task.",
              schedule=ROUND,gates=REQUIREMENTS,weights="equal dates, equal securities within date",
              comparison="F1 and F3 strong L2 on every supported group. F2 F4 F5 F6 F7 same penalty "
              "where independently supported (F7 themes only). Additional F3 hyperparameter search, "
              "EN and conditional severity >=250 dates. F3 binary and offset trees >=500 dates. "
              "Recovery conditional on independent shocks separated by >5 sessions, same gate as baseline.",
              fallback="Never count an empirical or pooled fallback as a local fit. Absent target/feature "
              "and unmet gates remain explicit. Use pooled and empirical paths as separate controls.",
              routing="Local parameter selection and L4 forecast separately by task on matched earlier "
              "mature OOF. When >=60 prior dates, choose lowest paired date-mean loss change against "
              "fixed local F3 or pooled D, favor baseline on ties. L4 per-asset by unit identity, "
              "never carry current membership into the past; blend winner with D at n/(n+120).",
              outcomes="Date-mean delivered pinball on sorted .05/.90/.95, coverage and overshoot; "
              "Brier vs simple and pooled D, calibration and daily top ceil(10%) by CUSIP on forecastable "
              "rows before labels. Conditional loss and recurrence at 1/3/5. Honest matched coverage.",
              uncertainty="paired calendar block bootstrap 2000 draws seed 611, 10 sessions, 5 and 20 "
              "sensitivity. Annual and five phase results. Full opportunity set for fallback. "
              "Shock stratification ex post only: SPY/sector/leaf absolute gap >=2%, isolated stock "
              "absolute innovation >=5%. Do not count overlapping leaf signals twice.",
              pricing=BASE["base"],admission="No live price, order, profit, execution or capital promotion.",
              resources="No nested parallelism. RAM and timing measured on pilot. Shared read-only projections, "
              "compact unit dependencies, deterministic checkpoints; never silently drop slow groups.")


def path(role,stage,identity):
    import re
    require(isinstance(identity,str) and re.fullmatch("[a-f0-9]{64}",identity),"Bad key")
    return LAYOUT.path(role,"development","t6",NAME,stage,identity)


def deps(*names):
    return code(*("t6_a2_local_"+k for k in names))


def register_scope():
    require(END=="2026-01-01" and DAYS==20 and len(SECTORS)==11 and len(THEMES)==9,
            "Unexpected development or industry protocol")
    return SCOPE

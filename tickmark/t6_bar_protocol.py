"""T6 predeclared historical component experiments with simplified bar fills."""
import re
from . import storage
from .layout import safe_child
from .t6_a2_plan import (LAYOUT, END, SCOPE, require, check, seal, code, keyed)

NAME = "bar-protection-v1"
FEES = (0,5,10)
EXIT = ("hold","fixed5","ewma2","history","model","legacy5q10")
ENTRY = ("now","wait10","wait30","history","model","skip_high")
RESET = ("immediate","wait1","wait3","wait5","vol","risk","joint")
HORIZONS = (1,3,5)
WATCH = 10
POLICY = dict(
    target="T6", version=NAME, cutoff_exclusive=END, formal=False, exposed=True,
    scope="Development component simulation. Exposed historical predictions, including 2025. "
          "No real orders, account, capital, production, tax or execution admission.",
    request="Ignore spread, queue, size constraints and first publication proof. No future bars at decision.",
    unit="One synthetic share per eligible opportunity. Front book always long or has an eligible unit "
         "buy. Finite independent matched paths, terminal marks, no forced liquidation or cash interest. "
         "No capital scaling. Costs in bp on each executed leg; no additional slippage.",
    price="Freeze existing A2 shared D and E at prior close+5. P (32) probabilities for repeated "
          "downside warning after a stop. No refits. Same CUSIP. Preserve gaps, corporate action and "
          "unit breaks. Today's daily open is the opening auction proxy. Map within-day minute prices "
          "into the daily share unit by the ratio to the first minute open. No future close normalization. "
          "Scale all values by preceding close. Fill from minute offset 1, in whole 1-share units. "
          "The first bar is complete. Only preauthorized standing limits may fill at an open within cap.",
    tape="Registered T4 stock index, unfilled regular sessions incl early closes. Use one archive per "
         "asset/day by stream priority base then xlk_open30 then other_open30 and vendor/id, never by "
         "full coverage or outcome. Historical vendor reconstruction itself can be retrospective. "
         "Report base-only and close-alignment sensitivities. Missing bars never become no fills.",
    stop=dict(arms=EXIT,horizons=HORIZONS,trigger="Only next formal open <= frozen lower line. "
              "At offset 1 sell the one held share. No sale if no trigger. Net value at session +1/+3/+5 "
              "close minus prior close. Full opportunity set on common coverage. Separate model hits.",
              lines="Hold, -5%, 2x20 day close-return EW RMS .94, historical overnight Q05, "
                    "pooled D. Contract diagnostic fifth-day downside Q10 uses last 60 fully "
                    "mature windows with >=20 usable outcomes. Primary five arms unaffected.",
              primary="D vs hold and historical overnight, fifth close, 5bp. Lower ES95 and higher mean return."),
    buy=dict(arms=ENTRY,starts=[1,11,31],window="One full regular session. 10 and 30 minutes "
             "from first permitted attempt. Open strictly above U pauses the buy. Order initially "
             "limit H from offset 1 through the last minute opening. First open <=H fills at that "
             "open. Without a high gap buy immediately. Last arm skips only on model high gaps.",
             loss="Cost relative to first eligible minute open, including fees. Unfilled valued at "
                  "same-day daily close including upside missed and downside avoided. No fills on "
                  "a low touched inside a bar. Main sample requires intact tape. Separate high-only.",
             primary="D vs immediate and history, 5bp. Lower cost, tail and completion tradeoff."),
    reentry=dict(arms=RESET,post_sessions=WATCH,primary="Compare to immediate eligibility on shared "
                 "model stops at 10th subsequent close. Also days 1/3/5. 5bp each executed leg.",
                 episodes="Per asset first D hit then lock through event+10 before next independent "
                 "episode, prior to any coverage filtering. No same-share double sale. D exit at offset "
                 "1. Restore eligibility at close, standardized fresh unit reviews only next session, "
                 "buy at offset 1 unless another D hit cancels. Further hits reset the watch clock. "
                 "Exit again only if actually holding. No high-gap gate to isolate reset. "
                 "Immediate allows first subsequent session; fixed waits skip 1/3/5 complete sessions. "
                 "Vol: current 20d close EW RMS <= pre-hit. Risk: latest frozen pooled P predicted "
                 "5-session downside probability strictly below hit-day close probability. This is a "
                 "rolling post-hit proxy, not the sparsely available conditional hazard. Joint: vol "
                 "plus same-sector and SPY overnight volatility each <= pre-hit. Unknown blocks release. "
                 "Fixed and P/vol arms scored on aligned 11 sessions with opening proxy + next bar. "
                 "Joint separately requires observed stable group and risk fields at all decision closes. "
                 "Synthetic unit P/L normalized by original prior close, no cash budget or actual T7."),
    fees_bps=FEES, weight="Equal sessions then equal opportunities per date. Separate experiments.",
    uncertainty="Calendar-block paired bootstrap, 2000 draws seed 611, length 10 with 5/20 sensitivity. "
                "Net gain CI and paired tail CI for primary. Positive relative gain favors candidate. "
                "Exposure and overlapping horizons prevent an independent test interpretation.",
    reporting="Calendar years, non-overlapping 5 session phase diagnostics, input, timing and omissions. "
              "All results exploratory, no tuning. No forecasts or observations on/after cutoff.")


def root(role,stage,identity):
    require(role in ("training","results","analysis") and
            re.fullmatch("[a-f0-9]{64}",identity) and re.fullmatch("[a-z_]+",stage),"Invalid bar scope")
    return LAYOUT.path(role,"development","t6",NAME,stage,identity)


def modules(*parts):
    return code(*("t6_bar_"+k for k in parts))


def ancestor(run):
    old=keyed("training","runs",run)
    rec=check(old/"complete",run=run)
    m=storage.read(old/"complete/manifest.json")
    spec=storage.read(old/"design/spec.json")
    require(END=="2026-01-01" and not m["formal"] and m["run"]==run and
            spec["protocol"]["cutoff_exclusive"]==END and spec["protocol"]["formal"] is False and
            spec["protocol"]["execution"] is False and rec["fields"]["manifest"]==storage.digest(m),
            "Unbounded parent")
    panel=keyed("results","panel",m["panel"])
    validated=check(panel,key=m["panel"],cutoff=END)
    return m,panel,rec["digest"],validated


def design(run):
    m,panel,receipt,validated=ancestor(run)
    src=safe_child(LAYOUT.data,"T4","stock-minute-index-v1","index.json")
    pointer=storage.read(src)
    require(pointer["cutoff"]==END and re.fullmatch("[a-f0-9]{64}",pointer["id"]),"Tape scope")
    return dict(protocol=POLICY,parent=run,weight=receipt,panel=m["panel"],panel_seal=validated["digest"],
                source=pointer,code={**modules("protocol","daily","tape","rules"),**code("t6_a2_sources",
                "t6_a2_data","t6_a2_fit","t6_a2_plan","t4_minute_index","t4_wide_bars","t6_vintage")})


def resolve(key):
    folder=root("training","runs",key)
    check(folder/"design",key=key)
    obj=storage.read(folder/"design/spec.json")
    require(storage.digest(obj)==key==storage.digest(design(obj["parent"])),"Training inputs changed")
    return obj,folder

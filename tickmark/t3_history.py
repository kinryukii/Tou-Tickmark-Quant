"""Return-only historical T3 replay. Archived bars use the declared market clock."""
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
import csv
import hashlib
import math
import sqlite3

from . import data, methods, storage, study
from .layout import market_data_directory, safe_child

REPLAY = "completed-bar-t3-gross-return-v1"
ETFS = "XLB XLC XLE XLF XLI XLK XLP XLRE XLU XLV XLY".split()
NATIVE = ("date", "cusip", "traded_cusip", "source", "price_basis", "open", "close", "volume",
          "splitFactor", "divCash", "dividend_event_ids", "split_event_id")
MEMBERS = "SELECT quarter,cusip,rank,start_utc,end_utc,status,benchmark FROM candidate_intervals WHERE start_utc < ? ORDER BY quarter,cusip,start_utc"
STOCK = "SELECT cusip,symbol,session,open,close,volume,div_cash,split_factor FROM daily_bars WHERE session < ? ORDER BY cusip,session"
SOURCE = {1: "vendor_split_adjusted_ratios", 2: "as_traded", 3: "vendor_total_return_adjusted_ratios"}
COLUMNS = ("open", "close", "volume", "cash", "split", "basis", "tri_open", "tri_close", "segment")
MANIFEST = "historical-daily-input-v1.json"


def _db(path):
    if not path.is_file():
        raise ValueError("Missing historical input: " + str(path))
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)


def _parquet(path, clock, columns, cutoff, lower=None):
    """Check physical time ranges before reading only the authorized projected columns."""
    import pyarrow.parquet as pq
    file = pq.ParquetFile(path)
    column = file.schema.names.index(clock)
    for group in range(file.num_row_groups):
        bounds = file.metadata.row_group(group).column(column).statistics
        if not bounds or not bounds.has_min_max or str(bounds.max)[:10] >= cutoff:
            raise ValueError("Cannot admit an unbounded or mixed period: " + str(path))
        if lower and str(bounds.min)[:10] < lower:
            raise ValueError("Physical trading-year label differs: " + str(path))
    yield from file.iter_batches(columns=columns, batch_size=8192, use_threads=False)


def _projection_hash(path, clock, columns, cutoff, lower=None):
    h = hashlib.sha256()
    for batch in _parquet(path, clock, columns, cutoff, lower):
        h.update(batch.serialize())
    return h.hexdigest()


def _sql_hash(path, query, until):
    h = hashlib.sha256()
    with closing(_db(path)) as db:
        for row in db.execute(query, (until,)):
            h.update(storage.encode(row) + b"\n")
    return h.hexdigest()


def _paths(root):
    return safe_child(root, "T3", "sector-membership.sqlite3"), safe_child(root, "T3", "tiingo-stock-eod.sqlite3")


def freeze(root, cutoff=data.HARD_STOP):
    """Publisher step. References original files and fingerprints only admitted columns."""
    root = safe_child(root)
    if data._day(cutoff) > data.HARD_STOP:
        raise ValueError("Historical replay exceeds the development boundary")
    member, stocks = _paths(root)
    items = []
    for year in range(2021, int(cutoff[:4])):
        for p in sorted(safe_child(root, "美股日线", str(year)).glob("*.parquet")):
            p = safe_child(root, p.relative_to(root))
            h = _projection_hash(p, "date", NATIVE, cutoff, str(year) + "-01-01")
            items.append([p.relative_to(root).as_posix(), h])
    etf = {}
    for name in ETFS:
        result = []
        for directory, source, field, cols in (
                ("etf_daily","tiingo-adj-open-close","session",["session","adj_open","adj_close"]),
                ("etf_actions","tiingo-eod","ex_date",["ex_date","cash_per_share_usd","split_factor"])):
            p = safe_child(market_data_directory(root, directory), source, name + ".parquet")
            if not p.is_file():
                break
            result.append([p.relative_to(root).as_posix(), _projection_hash(p,field,cols,cutoff)])
        if len(result) == 2:
            etf[name] = result
    calendars = []
    directory = safe_child(root,"training-input","calendar")
    for file in sorted(directory.glob("*.csv")):
        match = data.PARTITION_NAME.fullmatch(file.stem)
        if match and max(match.group(2),match.group(3)) < cutoff:
            calendars.append([file.relative_to(root).as_posix(),storage.file_hash(safe_child(root,file.relative_to(root)))])
    if not (items and etf and calendars):
        raise ValueError("Real historical prices, ETF bars and calendar required")
    upper = cutoff + "T00:00:00+00:00"
    m = dict(schema=1, kind="real_historical_replay", protocol=REPLAY, cutoff=cutoff,
             native_daily=items, etf=etf, calendar=calendars,
             membership_projection=_sql_hash(member,MEMBERS,upper),
             stock_supplement=_sql_hash(stocks,STOCK,cutoff) if stocks.is_file() else None)
    version = storage.digest(m)
    # Keep immutable evidence; the reference points at the currently frozen input.
    archive = safe_child(root,"T3","replay-inputs",version+".json")
    if not archive.exists():
        storage.atomic_write(archive,m)
    if storage.read(archive) != m:
        raise ValueError("Historical input identity mismatch")
    storage.atomic_write(safe_child(root,"T3",MANIFEST),{"id":version})
    return version


def _manifest(root,cutoff,*,delivery_id=None):
    version = storage.read(safe_child(root,"T3",MANIFEST))["id"] if delivery_id is None else delivery_id
    if not isinstance(version,str) or len(version)!=64 or any(c not in "0123456789abcdef" for c in version):
        raise ValueError("Invalid historical input identity")
    m=storage.read(safe_child(root,"T3","replay-inputs",version+".json"))
    if storage.digest(m)!=version or m["protocol"]!=REPLAY or m["cutoff"]>min(cutoff,data.HARD_STOP):
        raise ValueError("Incompatible historical input or cutoff")
    return version,m


def identity(root,cutoff=data.HARD_STOP,*,delivery_id=None):
    return _manifest(root,cutoff,delivery_id=delivery_id)[0]


class PricePanel:
    """One numeric panel per asset, with shared session clocks and bounded Python overhead."""
    def __init__(self,sessions):
        import numpy as np
        self.np=np
        self.sessions=sessions
        self.days=sorted(sessions)
        self.index={d:i for i,d in enumerate(self.days)}
        self.assets={}
        self.counts=Counter()

    def put(self,asset,day,op,cl,vol,cash,split,basis,break_before=False):
        if day not in self.index or not asset:
            return
        if any(x is None for x in (op,cl,vol,cash,split)):
            self.counts["incomplete_bar"]+=1
            return
        values=tuple(map(float,(op,cl,vol,cash,split)))
        if not all(map(math.isfinite,values)) or min(op,cl,split)<=0 or min(vol,cash)<0:
            self.counts["invalid_bar"]+=1
            return
        if asset not in self.assets:
            self.assets[asset]=self.np.full((len(self.days),len(COLUMNS)),self.np.nan)
        row=self.assets[asset][self.index[day]]
        if not self.np.isnan(row[5]):
            if int(row[5])==basis:
                if not self.np.allclose(row[:5],values,rtol=1e-8,atol=1e-8):
                    raise ValueError("Conflicting same-basis daily records: "+asset+"/"+day)
                row[8] = float(bool(row[8]) or break_before)
                return
            if int(row[5])==2:
                return
        row[:6]=(*values,basis)
        row[8]=float(break_before)

    def finish(self):
        for panel in self.assets.values():
            prior=-2
            for i in self.np.flatnonzero(self.np.isfinite(panel[:,5])):
                op,cl,_,cash,split,basis=panel[i,:6]
                if prior!=i-1 or panel[i,8] or basis!=panel[prior,5]:
                    first=i
                    tri_open=op
                else:
                    old=panel[prior]
                    tri_open=old[7]*(split if basis==2 else 1.0)*(op+cash)/old[1]
                panel[i,6:9]=(tri_open,tri_open*cl/op,first)
                prior=i
                self.counts[SOURCE[int(basis)]]+=1

    def get(self,key,default=None):
        asset,day=key
        p=self.assets.get(asset)
        i=self.index.get(day)
        if p is None or i is None or not math.isfinite(p[i,6]):
            return default
        op,cl,vol,_,_,basis,tri_open,tri_close,seg=p[i]
        return (dict(open=op,close=cl,volume=vol,tri_open=tri_open,tri_close=tri_close,
                     published_at=self.sessions[day][2],price_basis=SOURCE[int(basis)],
                     tri_segment=int(seg),tri_segment_start=self.days[int(seg)]),)


def load(root,cutoff=data.HARD_STOP, *, include_unclassified=False, delivery_id=None):
    root=safe_child(root)
    version,m=_manifest(root,cutoff,delivery_id=delivery_id)
    limit=m["cutoff"]
    sessions={}
    for name,digest in m["calendar"]:
        p=safe_child(root,name)
        if storage.file_hash(p)!=digest:
            raise ValueError("Calendar changed")
        with p.open(encoding="utf-8-sig",newline="") as stream:
            for row in csv.DictReader(stream):
                day=data._day(row["session"])
                op,cl,decision=map(data._stamp,(row["open_at"],row["close_at"],row["decision_at"]))
                if day>=limit or op[:10]!=day or cl[:10]!=day or not op<cl<decision or data.timestamp(decision)-data.timestamp(cl)!=timedelta(minutes=5):
                    raise ValueError("Invalid historical calendar")
                data._insert(sessions,day,(op,cl,decision))
    upper=limit+"T00:00:00+00:00"
    member,stocks=_paths(root)
    if "stock_supplement_path" in m:
        stocks=safe_child(root,m["stock_supplement_path"])
        if m["stock_supplement"] is None or not stocks.is_relative_to(safe_child(root,"T3","replay-inputs")):
            raise ValueError("Historical stock supplement must be bound under T3/replay-inputs")
    members=defaultdict(list)
    h=hashlib.sha256()
    with closing(_db(member)) as db:
        for rec in db.execute(MEMBERS,(upper,)):
            h.update(storage.encode(rec)+b"\n")
            quarter,asset,rank,start,end,status,peer=rec
            if status != "single_sector" or peer not in m["etf"]:
                if not include_unclassified:
                    continue
                peer = None
            start,end=data._stamp(start),data._stamp(end)
            members[asset].append(dict(valid_from=start[:10],valid_to=end[:10],valid_until_at=end,
                       published_at=start,membership_id=quarter+"|"+start,rank=rank,trade_eligible=True,
                       sector=peer,benchmark=peer))
    if h.hexdigest()!=m["membership_projection"]:
        raise ValueError("Sector membership changed since freeze")
    prices=PricePanel(sessions)
    for name,digest in m["native_daily"]:
        p=safe_child(root,name)
        h=hashlib.sha256()
        for batch in _parquet(p,"date",NATIVE,limit,p.parent.name+"-01-01"):
            h.update(batch.serialize())
            for r in batch.to_pylist():
                asset=r["cusip"]
                if asset not in members or (r["traded_cusip"] and r["traded_cusip"]!=asset):
                    continue
                basis=r["price_basis"]
                if basis not in ("as_traded","vendor_split_adjusted"):
                    continue
                cash,split=r["divCash"],r["splitFactor"]
                if cash is None or split is None:
                    prices.counts["missing_action_fields"]+=1
                    continue
                # Yahoo levels are split-adjusted, not executable raw prices. Same-basis
                # ratios cancel a common split scale. Do not cross unresolved cash units.
                adjusted=basis=="vendor_split_adjusted"
                unresolved = (adjusted and (cash!=0 or bool(r["dividend_event_ids"]) or split!=1 or bool(r["split_event_id"])))
                unresolved |= not adjusted and ((cash==0 and bool(r["dividend_event_ids"])) or
                                                (split==1 and bool(r["split_event_id"])))
                if unresolved:
                    prices.counts["unbridged_action_boundaries"]+=1
                prices.put(asset,str(r["date"])[:10],r["open"],r["close"],r["volume"],
                           0 if adjusted else cash,1 if adjusted else split,1 if adjusted else 2,unresolved)
        if h.hexdigest()!=digest:
            raise ValueError("Native daily projection changed: "+name)
    if m["stock_supplement"] is not None:
        h=hashlib.sha256()
        with closing(_db(stocks)) as db:
            for row in db.execute(STOCK,(limit,)):
                h.update(storage.encode(row)+b"\n")
                asset,_,day,op,cl,vol,cash,split=row
                if asset in members or asset in m["etf"]:
                    prices.put(asset,day,op,cl,vol,cash,split,2)
        if h.hexdigest()!=m["stock_supplement"]:
            raise ValueError("Daily supplement changed since freeze")
    for name,(quotes,actions) in m["etf"].items():
        events=set()
        for (path,expected),clock,cols in ((actions,"ex_date",["ex_date","cash_per_share_usd","split_factor"]),
                                       (quotes,"session",["session","adj_open","adj_close"])):
            h=hashlib.sha256()
            for batch in _parquet(safe_child(root,path),clock,cols,limit):
                h.update(batch.serialize())
                for row in batch.to_pylist():
                    day=str(row[clock])[:10]
                    if clock=="ex_date":
                        if row["cash_per_share_usd"] or row["split_factor"] not in (None,1):
                            events.add(day)
                    else:
                        prices.put(name,day,row["adj_open"],row["adj_close"],0,0,1,3,day in events)
            if h.hexdigest()!=expected:
                raise ValueError("ETF projection changed: "+path)
    prices.finish()
    days=prices.days
    possible=[d for d in days if "2021-01-01"<=d<limit]
    if not members or len(possible)<66:
        raise ValueError("Insufficient historical joint panel")
    manifest=dict(schema=1,kind="real_historical_replay",version=version,first_decision=possible[0],
                  last_decision=possible[-6],allow_empty_dates=True)
    return manifest,limit,sessions,members,prices


def fit(layout,root,meter,*,cutoff=data.HARD_STOP,min_train_dates=30,fold_dates=20,delivery_id=None):
    from importlib.metadata import version
    root=safe_child(root)
    if root!=layout.data:
        raise ValueError("Historical research requires the configured data domain")
    delivery=identity(root,cutoff,delivery_id=delivery_id)
    protocol=dict(target="T3",mode=REPLAY,clock="session_close_plus_five_minutes",
                  price_inputs="scale-invariant returns; strict contiguous economic segments",
                  algorithm_params={m:methods.PARAMS[m] for m in methods.DEFAULT_PAIR},
                  first_train_dates=min_train_dates,fold_dates=fold_dates,features=data.FEATURES,
                  primary=study.PRIMARY,version={n:version(n) for n in ("numpy","scikit-learn","pyarrow")},
                  implementation={m:storage.file_hash(f) for m,f in (("history",__file__),("data",data.__file__),("methods",methods.__file__))})
    tr=layout.path("training","development","t3","historical")
    results=layout.path("results","development","t3","historical")
    spec=dict(delivery_id=delivery,cutoff=cutoff,protocol=protocol)
    with study.track(layout.scope("training","development"),"fit",spec) as trial:
        loaded=load(root,cutoff,delivery_id=delivery)
        panel=loaded[-1]
        covered=Counter()
        def stream():
            for row in data._iter_loaded(loaded,32):
                covered["matched_sector_decisions"]+=1
                covered["finite_features"]+=int(not row["missing_reason"])
                covered["mature_targets"]+=int(row["y"] is not None)
                if row["missing_reason"] and row["y"] is None:
                    covered["neither_feature_nor_target"]+=1
                # Ex ante membership determines the validation calendar even if the outcome is missing.
                row["feature_version"] = REPLAY
                row["label_version"] = "T3-contiguous-gross-open-to-fifth-close-v1"
                yield row
        fit=methods.run_methods(stream(),safe_child(tr,"models"),data_version=delivery,cutoff=cutoff,
                feature_version=REPLAY,label_version="T3-contiguous-gross-open-to-fifth-close-v1",
                min_train_dates=min_train_dates,fold_dates=fold_dates,result_store=safe_child(results,"models"),
                resource_snapshot=meter.snapshot)
        if not fit["representative_folds"]:
            raise ValueError("No scored fit in historical data")
        run=Path(fit["run_dir"])
        counts=Counter(); sums=Counter(); session_errors=defaultdict(lambda:[0.,0.,0])
        for fold in methods.iter_evaluation_folds(run,result_store=safe_child(results,"models")):
            preds=fold["predictions"]
            for a,b,e,w in zip(*(preds[k] for k in ("A","B","equal","learned")),strict=True):
                if a["sample_id"]!=b["sample_id"] or a.get("y") is None or any(x["prediction"] is None for x in (a,b,e,w)):
                    continue
                for k,r in zip(("A","B","equal","learned"),(a,b,e,w)):
                    sums[k]+=abs(r["prediction"]-a["y"])
                day=a["decision_at"][:10]; v=session_errors[day]
                v[0]+=abs(a["prediction"]-a["y"]);v[1]+=abs(b["prediction"]-a["y"]);v[2]+=1
                counts["paired_oof_rows"]+=1
        n=counts["paired_oof_rows"]
        if not n: raise ValueError("No jointly scorable development predictions")
        result=dict(kind="real_historical_replay",target="T3",delivery_id=delivery,run_id=run.name,
              registered_fit=trial.key,decisions=[min(session_errors),max(session_errors)],
              paired_oof_rows=n,paired_decision_dates=len(session_errors),
              mae_by_row={k:v/n for k,v in sums.items()},primary_date_equal_mae_A_minus_B=
                  sum((a-b)/c for a,b,c in session_errors.values())/len(session_errors),
              panel_counts=dict(covered),price_counts=dict(panel.counts),methods=list(methods.DEFAULT_PAIR))
        path=safe_child(results,"comparisons",run.name,"summary.json")
        storage.atomic_write(path,result)
        trial.result={"run_id":run.name,"summary":str(path),"mode":REPLAY}
    return {**result,"fit_count":fit["fit_count"],"fold_count":fit["fold_count"],"summary":str(path),"resources":meter.snapshot()}

"""Time-bounded T3 sector evidence. No provider calls and no changes to a frozen input."""
from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import math

import pyarrow.parquet as pq

from . import data, storage, t3_history as history
from .layout import safe_child
from tools import t3_sector_membership as disclosed

# Use only complete source packages with an identity, calendar and independent event reference.
PACKAGES=("xlk-2021-01-04-to-2024-01-31-v1","year=2024/xlk-2024-02-01-to-2024-07-31-v1",
          "xlk-2024-08-01-to-2025-12-31-v1")
PRICE_FIELDS="session symbol cusip open close volume div_cash split_factor".split()
PROTOCOL="t3-disclosed-sector-supply-v1"


def source_files(root):
    return [safe_child(root,"T3","sector-etf-daily","tiingo-eod-as-traded",*part.split("/"),"XLK.source.json")
            for part in PACKAGES]


def raw_technology(root,sessions,cutoff):
    """Build a new single-source historical TRI. Retrieval time is never a publication time."""
    native,spec=history._manifest(root,cutoff)
    if cutoff!=spec["cutoff"]:
        raise ValueError("An earlier frozen boundary applies")
    actions,expected=spec["etf"]["XLK"][1]
    action_file=safe_child(root,actions)
    cols=["ex_date","cash_per_share_usd","split_factor"]
    if history._projection_hash(action_file,"ex_date",cols,cutoff)!=expected:
        raise ValueError("Changed corporate action series")
    evidence={}
    for batch in history._parquet(action_file,"ex_date",cols,cutoff):
        for row in batch.to_pylist():
            d=str(row["ex_date"])[:10]
            cash,ratio=row["cash_per_share_usd"] or 0.,row["split_factor"] or 1.
            if cash or ratio!=1:
                data._insert(evidence,d,(float(cash),float(ratio)))
    panel=history.PricePanel(sessions)
    valid={d for d in sessions if "2021-01-01"<=d<cutoff}
    covered=set()
    receipts=[]
    cusip=None
    for file in source_files(root):
        r=storage.read(file)
        path=safe_child(file.parent,"XLK.parquet")
        first,last=r["first_session"],r["last_session"]
        proof=r["action_comparison"]
        cusip=cusip or r["cusip"]
        if (r["origin_frozen_delivery"]!=native or not "2021-01-01"<=first<=last<cutoff
            or r["scope"]!="development_only_source_archive" or not r["complete_exchange_calendar"]
            or r["kind"]!="t3-historical-sector-raw-eod-source"
            or r["provider"]!="Tiingo historical EOD archive" or not disclosed.cusip_ok(cusip)
            or r["cusip"]!=cusip or r["path"]!=path.relative_to(root).as_posix()
            or not proof["exact_on_frozen_actions_within_tolerance"]
            or proof["projection_sha256"]!=expected or proof["path"]!=actions):
            raise ValueError("Sector archive does not bind to the frozen identity")
        desired={d for d in valid if first<=d<=last}
        incoming=set()
        for batch in history._parquet(path,"session",PRICE_FIELDS,cutoff,first):
            for row in batch.to_pylist():
                d=str(row["session"])[:10]
                if (d not in desired or d in incoming or d in covered
                    or row["symbol"]!="XLK" or row["cusip"]!=cusip):
                    raise ValueError("Duplicate or mismatched raw ETF identity")
                cash,split=row["div_cash"],row["split_factor"]
                div,ratio=evidence.get(d,(0.,1.))
                if not (math.isclose(cash,div,abs_tol=1e-6) and math.isclose(split,ratio,abs_tol=1e-9)):
                    raise ValueError("Frozen fund actions do not reconcile")
                panel.put("XLK",d,row["open"],row["close"],row["volume"],cash,split,2)
                incoming.add(d)
        if incoming!=desired or len(incoming)!=r["rows"] or storage.file_hash(path)!=r["sha256"]:
            raise ValueError("Damaged sector source archive or missing sessions")
        covered.update(incoming)
        receipts.append(dict(file=file.relative_to(root).as_posix(),source=storage.file_hash(file),prices=r["sha256"]))
    panel.finish()
    first=min(valid)
    if covered!=valid or any(panel.get(("XLK",d),({},))[0].get("tri_segment_start")!=first for d in valid):
        raise ValueError("Technology sector index is not continuous")
    return panel,dict(first=first,last=max(valid),sessions=len(valid),cusip=cusip,packages=receipts,
                      actions=len(valid & evidence.keys()),segments=1,clock="historical_completed_bar_only")


class HistoricalOverlay:
    """Keep the early series separate. Never splice across a source switch."""
    def __init__(self, prices, raw, start):
        self.prices,self.raw,self.start=prices,raw,start
        self.legacy=prices.legacy
        self.days,self.index,self.sessions=prices.days,prices.index,prices.sessions

    def get(self,key,default=None):
        if key[0]!="XLK" or key[1]<self.start:
            return self.prices.get(key,default)
        rows=self.raw.get(key)
        if not rows:
            return default
        return tuple(dict(r,tri_segment=("sector_raw",r["tri_segment"])) for r in rows)


def strict_evidence(root,sessions,cutoff):
    """Check the native producer status and independently clock the immutable vintage candidate."""
    policy=storage.read(safe_child(root,"T3","daily-publication-evidence.json"))
    if policy["development_end_exclusive"]!=cutoff:
        raise ValueError("Publication audit cutoff mismatch")
    folder=safe_child(root,"T6","daily-vintage-v1")
    m=storage.read(safe_child(folder,"manifest.json"))
    part=next(r for r in m["files"] if r["path"]=="prices.parquet")
    p=safe_child(folder,part["path"])
    if (m["exclusive_cutoff"]!=cutoff or m["kind"]!="real"
        or max(part["last"],part["last_knowledge_date"])>=cutoff):
        raise ValueError("Cannot inspect a mixed vintage")
    pf=pq.ParquetFile(p)
    for name in ("session","published_at"):
        for i in range(pf.num_row_groups):
            st=pf.metadata.row_group(i).column(pf.schema.names.index(name)).statistics
            if not st or not st.has_min_max or str(st.max)[:10]>=cutoff:
                raise ValueError("Unbounded vintage clock")
    if storage.file_hash(p)!=part["sha256"] or pf.metadata.num_rows!=part["rows"]:
        raise ValueError("Changed daily vintage")
    count=Counter()
    first_known={}
    for batch in pf.iter_batches(columns=["asset","session","published_at"],use_threads=False):
        for row in batch.to_pylist():
            d=str(row["session"])[:10]
            stamp=data._stamp(row["published_at"])
            if d not in sessions or stamp<sessions[d][1] or stamp[:10]>=cutoff:
                raise ValueError("Unsupported version clock")
            k=row["asset"],d
            first_known[k]=min(stamp,first_known.get(k,stamp))
            count["versions"]+=1
    count["unique_asset_sessions"]=len(first_known)
    count["available_by_decision"]=sum(t<=sessions[d][2] for (_,d),t in first_known.items())
    count["late_asset_sessions"]=len(first_known)-count["available_by_decision"]
    return {"historical_contract":policy["qualification"],"vintage":dict(count),
            "vintage_sha256":part["sha256"],"missing_vintage_fields":sorted(set(data.COLUMNS["prices"])
                -set(pf.schema.names)-{"native_quarter","tri_open","tri_close"}),
            "same_day_bar_derived_from_retrieval":False,"preflight":data.preflight(root,cutoff=cutoff)}


def session_span(days,clocks,lo,hi):
    """Effective instants are half-open. The physical file uses inclusive trading dates."""
    left,right=bisect_left(clocks,lo),bisect_left(clocks,hi)
    return (days[left],days[right-1]) if left<right else None


def disclosed_universe(root,loaded,train_rank,trade_rank):
    """Cross-check each decision against the as-disclosed portfolio. Retain every failed identity separately."""
    meta,limit,sessions,members,_=loaded
    first=meta["first_decision"]
    days=sorted(d for d in sessions if first<=d<limit)
    clocks=[sessions[d][2] for d in days]
    dbfile=history._paths(root)[0]
    raw=[]
    by_day=defaultdict(dict)
    with closing(history._db(dbfile)) as db:
        db.execute("BEGIN")
        expected=history._manifest(root,limit)[1]["membership_projection"]
        digest=hashlib.sha256()
        rosters={q:(data._stamp(pub),data._stamp(lo),data._stamp(hi),sha) for q,pub,lo,hi,sha in db.execute(
            "SELECT quarter,known_utc,start_utc,end_utc,source_sha256 FROM rosters WHERE start_utc<? AND known_utc<?",
            (limit,limit))}
        for rec in db.execute(history.MEMBERS,(limit+"T00:00:00+00:00",)):
            digest.update(storage.encode(rec)+b"\n")
            q,a,rank,lo,hi,status,sector=rec
            if rank>train_rank:
                continue
            lo,hi=data._stamp(lo),data._stamp(hi)
            span=session_span(days,clocks,lo,hi)
            if not span:
                continue
            public,start,end,sha=rosters[q]
            if not (public<=start<=lo<hi<=end and sha and rank>=1 and a in members):
                raise ValueError("Inadmissible roster interval")
            for at in range(bisect_left(clocks,lo),bisect_left(clocks,hi)):
                data._insert(by_day[days[at]],a,(status,sector,rank))
            raw.append({"asset":a,"membership_id":q+"|"+lo,"valid_from":span[0],"valid_to":span[1],
                        "published_at":lo,"rank":rank,"sector":sector,"benchmark":sector,
                        "trade_eligible":rank<=trade_rank,"currency":"USD","source":"13F:"+q+":"+sha+"|sector-membership",
                        "status":status,"roster_known_at":public})
    if digest.hexdigest()!=expected:
        raise ValueError("Stale classification input")
    filings,quarters=disclosed.portfolio(root,limit)
    active={}
    pos=0
    counts=Counter()
    for d,clock in zip(days,clocks,strict=True):
        while pos<len(filings) and data._stamp(filings[pos]["published_at"])<=clock:
            disclosed.latest(active,filings[pos])
            pos+=1
        holdings,_=disclosed.coverage(active,quarters,clock)
        if len(by_day[d])!=train_rank:
            raise ValueError("Incomplete frozen rank roster "+d)
        for a,(status,sector,rank) in by_day[d].items():
            tag,b,_=disclosed.classify(a,holdings)
            effective=data._membership(members[a],d,clock)
            if ((tag,b or "")!=(status,sector or "") or effective is None
                or effective["rank"]!=rank or (effective["benchmark"] or "")!=(b or "")):
                raise ValueError("Frozen classification disagrees with the historical release")
            if d<=meta["last_decision"]:
                counts[status]+=1
                counts["trade_"+status]+=int(rank<=trade_rank)
    selected=[{k:r[k] for k in data.COLUMNS["universe"] if k in r} for r in raw if r["status"]=="single_sector"]
    unresolved=[r for r in raw if r["status"]!="single_sector"]
    return selected,unresolved,dict(counts=counts,first=first,last=days[-1],last_decision=meta["last_decision"],
                                    recognized_intervals=len(selected),unresolved_intervals=len(unresolved),
                                    source_membership=expected,filings=len(filings),session_count=len(days))

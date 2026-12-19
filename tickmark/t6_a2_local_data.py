"""Local risk membership. No backfilling of industry, tickers or future outcomes."""
from bisect import bisect_left
from collections import Counter
from contextlib import closing
import hashlib
import argparse
import numpy as np
import pyarrow.parquet as pq

from . import (data, study, storage, t3_history as hist, t3_peer_inputs as peer,
               t6_a2_sources as sources, t6_a2_data as original, t6_a2_engine as eng,
               t6_overnight_proxy as proxy)
from .layout import safe_child
from .resources import JobMeter
from .t6_a2_local_plan import (END, SECTORS, THEMES, PARENT, EXTRA, PROTOCOL, LAYOUT, code,
                                register_scope, require, check, seal, path, parent_path, deps)
from tools.t3_sector_membership import SECTOR as FAMILY


def identity(parent):
    base=parent_path("training","runs",parent)
    require(check(base/"design",key=parent) and check(base/"complete",run=parent),"Parent seal")
    spec=storage.read(base/"design/spec.json")
    require(storage.digest(spec)==parent and spec["protocol"]["cutoff_exclusive"]==END and
            spec["protocol"]["formal"] is False, "Not a sealed historical fit")
    projected=check(parent_path("results","panel",spec["panel"]),key=spec["panel"],cutoff=END)
    require(projected["digest"]==spec["panel_digest"],"Changed parent projection")
    inventory=sources.inventory()
    require(storage.digest(inventory)==projected["fields"]["inventory"],"Parent daily binding changed")
    mid,m=hist._manifest(LAYOUT.data,END)
    require(m["cutoff"]==END and set(m["etf"])==set(SECTORS),"Unknown sector projection")
    funds=peer.fund_inventory(LAYOUT)
    require(not funds["missing"] and not funds["master"]["missing"] and
            all(peer.archive.bounds(k)[1]<=END for k in funds["partitions"]),"Missing filing proof")
    tech=peer.technology(LAYOUT.data)
    require(set(tech)==set(THEMES) and all(t["end_exclusive"]<=END for t in tech.values()),
            "Out-of-bounds fund input")
    s=dict(protocol=PROTOCOL,operation="membership and eligible input only",run=parent,panel=spec["panel"],
           panel_digest=projected["digest"],inventory=storage.digest(inventory),sector_id=mid,
           sector_projection=m["membership_projection"],funds=funds,anchors=tech,
           dependencies={**deps("plan","data"),**code("t3_history","t3_peer_groups","t3_peer_inputs",
                          "t2_etf_data","t6_a2_data","t6_a2_engine","t6_a2_sources","t6_overnight_proxy")},
           readers=[storage.file_hash(t.__file__) for t in (peer.funds,peer.master,peer.archive)])
    return s,inventory


def enrich(p,table,config):
    """Join the disclosed historical voter roster and the exact candidate interval."""
    clocks=[p.index["calendar"][d][2] for d in p.days]
    iasset={x:k for k,x in enumerate(p.index["assets"])}
    n=len(clocks)
    old=table.sector.to_numpy(copy=True)
    fresh=np.zeros(len(old),dtype=np.int8)
    x=np.full((len(iasset),n),-1,np.int32)
    x[table.asset_id,table.day]=np.arange(len(table))
    roster=np.array(p.index["rosters"])
    ranks=table["rank"].to_numpy()
    syms={s:j for j,s in enumerate(p.index["symbols"])}
    counts=Counter()
    dig=hashlib.sha256()
    with closing(hist._db(hist._paths(LAYOUT.data)[0])) as db:
        db.execute("BEGIN")
        query=("select quarter,known_utc,start_utc,end_utc,source_sha256 from rosters "
               "where start_utc<? and known_utc<?")
        scopes={q:(data._stamp(k),data._stamp(lo),data._stamp(hi),h)
                for q,k,lo,hi,h in db.execute(query,(END,END))}
        for rec in db.execute(hist.MEMBERS,(END+"T00:00:00+00:00",)):
            dig.update(storage.encode(rec)+b"\n")
            q,asset,rank,lo,hi,status,symbol=rec
            if asset not in iasset or status!="single_sector" or symbol not in FAMILY:
                continue
            lo,hi=data._stamp(lo),data._stamp(hi)
            public,start,end,h=scopes[q]
            require(public<=start<=lo<hi<=end and h and 1<=rank<=300,"Invalid release interval")
            dates=np.arange(bisect_left(clocks,lo),bisect_left(clocks,hi))
            dates=dates[roster[dates]==q]
            loc=x[iasset[asset],dates]
            loc=loc[loc>=0]
            counts["rank_mismatch"]+=int((ranks[loc]!=rank).sum())
            loc=loc[ranks[loc]==rank]
            require(not fresh[loc].any(),"Overlapping sector disclosures")
            fresh[loc]=syms[FAMILY[symbol]]
    require(dig.hexdigest()==config["sector_projection"],"Changed registered membership")
    conflict=(fresh!=0)&(old!=0)&(old!=fresh)
    new=np.where(conflict,0,np.where(old!=0,old,fresh)).astype(np.int8)
    mask=table.eligible_row.to_numpy()>=0
    for name,z in (("parent",old>0),("supplement",(old==0)&(fresh>0)),
                   ("conflict",conflict),("eligible",new!=0)):
        counts[name]=int(z[mask].sum())
        counts["universe_"+name]=int(z.sum())
    return new,counts


def aliases(p,inventory):
    # Last observed ticker for the report only. CUSIP remains the sole key.
    assets=set(p.index["assets"])
    labels={}
    for f in inventory["files"]:
        old=f["kind"]=="extension"
        a="holding_cusip" if old else "cusip"
        flag="whole_day_membership_proven" if old else "full_session_within_disclosure_window"
        g=sources.projection(f,["date",a,"traded_cusip","traded_ticker",flag])
        g=g[g[a].eq(g.traded_cusip)&g[flag].eq(True)&g.traded_ticker.notna()&g[a].isin(assets)]
        for d,x,_,ticker,_ in g.sort_values("date").drop_duplicates(a,keep="last").itertuples(index=False,name=None):
            d=str(d)[:10]
            require(d<END,"Display ticker outside cutoff")
            if ticker and d>labels.get(x,[""])[0]:
                labels[x]=[d,str(ticker)]
    return labels


def theme_join(panel,table,sector,spec):
    book,summary,review=peer.fund_book(LAYOUT,spec["funds"])
    require(set(book.groups)==set(THEMES),"Unexpected hierarchy")
    parent=panel.index["symbols"].index(PARENT)
    active=sector==parent
    n=len(panel.days)
    lookup={x:k for k,x in enumerate(panel.index["assets"])}
    day=table.day.to_numpy()
    asset=table.asset_id.to_numpy()
    tags=np.zeros(len(table),np.int16)
    coverage=Counter()
    for t,d in enumerate(panel.days):
        if d<"2019-10-01":
            continue
        state=book.at(d,panel.index["calendar"][d][2])
        take=np.arange(t*300,(t+1)*300)
        require((day[take]==t).all(),"Inconsistent daily universe")
        ids={int(asset[idx]):idx for idx in take}
        for k,name in enumerate(THEMES):
            members=state[name]["members"]
            for a in members.keys()&lookup.keys():
                pos=ids.get(lookup[a])
                if pos is None:
                    continue
                if active[pos]:
                    tags[pos]|=1<<k
                    coverage[name]+=1
                else:
                    coverage["not_confirmed_XLK"]+=1
    return tags,dict(coverage),len(review["blocked"])


def gaps_and_prices(days,spec):
    out=np.full((len(THEMES),len(days)),np.nan)
    newseg=np.full_like(out,-1,dtype=np.int16)
    opening=out.copy()
    ix={d:k for k,d in enumerate(days)}
    for k,theme in enumerate(THEMES):
        src=spec["anchors"][theme]
        for day,row in peer.etf._tech_rows(LAYOUT.data,src,{}):
            if day not in ix:
                continue
            j=ix[day]
            newseg[k,j]=row["strategy_segment"]
            out[k,j]=row["adj_close"]
            opening[k,j]=row["adj_open"]
    z=np.full_like(out,np.nan)
    np.divide(opening[:,1:],out[:,:-1],out=z[:,1:],
              where=(newseg[:,1:]==newseg[:,:-1])&(newseg[:,1:]>=0)&(out[:,:-1]>0)&(opening[:,1:]>0))
    return z-1.,out,newseg


def leaf_inputs(p,ids,k,theme,sg,table,tags):
    gap,close,segment=theme
    ga=gap[k]
    counts=Counter()
    gday=table.day.to_numpy()
    gid=table.asset_id.to_numpy()
    members=np.flatnonzero(tags&(1<<k))
    known=sg[gid[members],gday[members]]
    obs=np.bincount(gday[members],weights=np.isfinite(known),minlength=len(p.days))
    hits=np.bincount(gday[members],weights=known<=-.05+1.e-12,minlength=len(p.days))
    features=np.full((len(ids),len(EXTRA)),np.nan)
    for pos,i in enumerate(ids):
        t=p.d[i]
        start=t-119
        member=sg[p.a[i],start:t+1]
        broad=ga[start:t+1].copy()
        current=segment[k,t]
        if current<0 or not np.isfinite(close[k,t]) or current!=segment[k,t-5] or close[k,t-5]<=0:
            counts["no_anchor"]+=1
            continue
        broad[segment[k,start:t+1]!=current]=np.nan
        valid=np.isfinite(member)&np.isfinite(broad)
        if valid.sum()<60 or np.isfinite(broad[-20:]).sum()<15:
            counts["short_overlap"]+=1
            continue
        peers=obs[t]-int(np.isfinite(member[-1]))
        if peers<=0:
            counts["no_other_peer"]+=1
            continue
        y,x=member[valid],broad[valid]
        if min(x.std(),y.std())<1e-12:
            counts["constant"]+=1
            continue
        res,b=proxy._ridge(x[:,None],y)
        vol,dn,_=proxy._ewma([z if np.isfinite(z) else None for z in broad[-20:]])
        rel=p.x[i,original.COLS.index("ret_5d")]-(close[k,t]/close[k,t-5]-1.)
        corr=((x-x.mean())@(y-y.mean()))/(len(x)*x.std()*y.std())
        features[pos]=[vol,dn,rel,corr,b[0],res.std(),(hits[t]-int(member[-1]<=-.05+1.e-12))/peers]
    return features,dict(counts)


def projection(tmp,spec,inventory):
    p=eng.Panel(spec["panel"])
    require(p.seal==spec["panel_digest"],"Parent changed")
    f=parent_path("results","panel",p.key)/"universe.parquet"
    cols=["asset_id","day","rank","eligible_row","sector","next_gap"]
    table=pq.ParquetFile(f).read(columns=cols,use_threads=False).to_pandas()
    require(np.array_equal(table.day,np.repeat(np.arange(len(p.days)),300)),"Unequal calendar")
    mask=table.eligible_row.to_numpy()>=0
    sector,counts=enrich(p,table,spec)
    print("sector",dict(counts),flush=True)
    tags,coverage,blocked=theme_join(p,table,sector,spec)
    print("theme coverage",coverage,flush=True)
    symbols=p.index["symbols"]
    tickers=aliases(p,inventory)
    names=sorted(inventory["spy"]["files"])
    require(symbols[1:]==names,"Changed SPY binding")
    bars=proxy._etf_bars(LAYOUT.data,inventory["spy"],set(p.days),END)
    raw,env=original.etf_arrays(names,p.days,bars)
    next_day=table.day.to_numpy().astype(int)+1
    ok=next_day<len(p.days)
    sg=np.full((len(p.index["assets"]),len(p.days)),np.nan)
    sg[table.asset_id.to_numpy()[ok],next_day[ok]]=table.next_gap.to_numpy()[ok]
    sec=sector[mask]
    output={"sector":sec,"tags":tags[mask],"market":raw[symbols.index("SPY")],
            "etf":raw,"stock_gap":sg[p.a,p.d]}
    # Only rows where new exact-parent inputs are needed have an extra feature payload.
    added=np.flatnonzero((p.sector!=sec)&(sec>0))
    extras=np.full((len(added),9),np.nan)
    etf=np.lib.stride_tricks.sliding_window_view(raw,120,axis=1)
    stock=np.lib.stride_tricks.sliding_window_view(sg,120,axis=1)
    for b in range(0,len(added),2048):
        idx=added[b:b+2048]
        dates=p.d[idx]
        cols=sec[idx]
        beta=original.exposures(stock[p.a[idx],dates-119],etf[cols,dates-119],
                                etf[symbols.index("SPY"),dates-119])
        extras[b:b+len(idx)]=np.column_stack([env[cols,dates],beta])
    output.update(extra_rows=added,extra_values=extras)
    theme=gaps_and_prices(p.days,spec)
    output["fund"]=theme[0]
    omitted={}
    groups={}
    for k,theme_name in enumerate(THEMES):
        ids=np.flatnonzero(output["tags"]&(1<<k))
        feats,missing=leaf_inputs(p,ids,k,theme,sg,table,tags)
        output["features_"+theme_name]=feats
        omitted[theme_name]=missing
        groups["leaf_"+theme_name]=ids
    for name in SECTORS:
        groups["sector_"+name]=np.flatnonzero(sec==symbols.index(name))
    for idx,a in enumerate(p.index["assets"]):
        groups["stock_"+a]=np.flatnonzero(p.a==idx)
    summary={}
    for key,ids in groups.items():
        one=ids[np.isfinite(p.gap[ids])]
        five=ids[np.isfinite(p.y[ids])]
        summary[key]=dict(rows=len(ids),assets=len(np.unique(p.a[ids])),one=len(one),five=len(five),
                          one_dates=len(np.unique(p.d[one])),five_dates=len(np.unique(p.d[five])),
                          positive_windows=int((p.event[five]==1).sum()),
                          first=p.days[p.d[ids[0]]] if len(ids) else None,
                          last=p.days[p.d[ids[-1]]] if len(ids) else None)
    np.savez_compressed(tmp/"context.npz",**output)
    info=dict(panel=p.key,run=spec["run"],groups=summary,sector=dict(counts),funds=coverage,
              blocked=blocked,leaf_reasons=omitted,aliases=tickers,
              universe=len(table),eligibility=len(mask.nonzero()[0]),symbols=symbols)
    storage.write(tmp/"index.json",info)
    print("nonempty", {k:sum(v["rows"]>0 for g,v in summary.items() if g.startswith(k))
          for k in ("sector_","leaf_","stock_")},flush=True)


def prepare(parent):
    meter=JobMeter()
    spec,items=identity(parent)
    key=storage.digest(spec)
    out=path("results","context",key)
    with study.track(register_scope(),"fit",spec) as trial:
        def build(tmp):
            projection(tmp,spec,items)
            storage.write(tmp/"sources.json",spec)
            seal(tmp,dict(key=key,cutoff=END,study=trial.key,resources=meter.snapshot()))
        new=storage.publish(out,build)
        rec=check(out,key=key,cutoff=END)
        trial.result=dict(key=key,digest=rec["digest"],new=new)
    print("context",key,"new",new,"resources",meter.snapshot(),flush=True)
    return key


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent")
    prepare(cli.parse_args().parent)

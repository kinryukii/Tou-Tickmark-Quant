"""Join the saved A2 decision stream, current risk signals and clean daily marks."""
import numpy as np
import pyarrow.parquet as pq
from . import storage, t6_a2_data as a2, t6_a2_sources as sources, t6_a2_fit as fit
from .t6_vintage import _EWMA_WEIGHTS, _EWMA_WEIGHT_SUM
from .t6_bar_protocol import (ancestor, keyed, END, HORIZONS, require, check, seal)


def load_parent(spec):
    run=spec["parent"]
    m,panel,receipt,valid=ancestor(run)
    require((receipt,valid["digest"])==(spec["weight"],spec["panel_seal"]),"Changed parent")
    meta=storage.read(panel/"index.json")
    require(meta["days"][-1]<END and meta["days"]==sorted(set(meta["days"])),"Invalid market calendar")
    collection={k:[] for k in ("row","q_D","q_E","line_D","line_E","p_P","stop_fallback_D")}
    for name,entry in sorted(m["units"].items()):
        if not name.startswith("outer-") or not entry["rows"]:
            continue
        loc=keyed("results","oof",run)/name
        require(check(loc,id=entry["identity"],training=entry["training"])["digest"]==entry["predictions"],
                "Missing or reassigned forecast")
        with np.load(loc/"predictions.npz",allow_pickle=False) as z:
            for k,v in collection.items():
                v.append(z[k])
    out={k:np.concatenate(v) for k,v in collection.items()}
    for tag in ("D","E"):
        expected,_=fit.lines(out["q_"+tag],out["q_E"])
        require(np.allclose(expected,out["line_"+tag],atol=1e-13,rtol=0,equal_nan=True),"Changed price lines")
    tab=pq.ParquetFile(panel/"universe.parquet").read(
        columns=["day","asset_id","eligible_row","next_gap","adverse5","unit","sector"],use_threads=False)
    eligible=tab["eligible_row"].to_numpy()
    active=np.flatnonzero(eligible>=0)
    edge=int(np.searchsorted(meta["days"],"2018-01-01"))
    require(np.array_equal(eligible[active],np.arange(len(active))) and
            np.array_equal(np.flatnonzero(tab["day"].to_numpy()[active]>=edge),out["row"]),"Origin mismatch")
    use=active[out["row"]]
    for k in tab.column_names:
        out[k]=tab[k].to_numpy()[use]
    raw=np.load(panel/"features.npy",mmap_mode="r",allow_pickle=False)
    for k in ("industry_std","spy_std"):
        out[k]=np.array(raw[out["row"],meta["columns"].index(k)],dtype=float)
    require(np.all(np.isfinite(out["p_P"])) and np.all(np.isfinite(out["line_D"])),"Missing primary predictions")
    return meta,out,valid["fields"]["inventory"]


def low_projection(inv,days,assets,by_day):
    # Only the supplemental Q10 needs low prices. Match the exact previously accepted roster.
    lows=np.full((len(assets),len(days)),np.nan)
    pos={v:i for i,v in enumerate(days)}
    for part in inv["files"]:
        old=part["kind"]=="extension"
        ident="holding_cusip" if old else "cusip"
        include="whole_day_membership_proven" if old else "full_session_within_disclosure_window"
        frame=sources.projection(part,["date",ident,include,"low"])
        t=frame.date.astype(str).str[:10]
        keep=frame[include].eq(True)&t.map(by_day).eq(part["q"])
        sample=frame[keep]
        lows[sample[ident].map(assets).to_numpy(dtype=int),t[keep].map(pos).to_numpy(dtype=int)]=sample.low
    return lows


def backward(c,l):
    """c,l are aligned 65-session windows ending today. No forward target can enter here."""
    require(c.shape==l.shape and c.shape[1]==65 and np.isfinite(c).all() and (c>0).all(),"History broken")
    daily_return=c[:,-20:]/c[:,-21:-1]-1.
    rms=np.sqrt((daily_return**2)@np.array(_EWMA_WEIGHTS)/_EWMA_WEIGHT_SUM)
    low5=np.min(np.lib.stride_tricks.sliding_window_view(l[:,1:],5,axis=1),axis=-1)
    sample=np.minimum(0.,low5/c[:,:60]-1.)
    sample[~(low5>0)]=np.nan
    ok=np.isfinite(sample).sum(1)>=20
    base=np.full(len(c),np.nan)
    base[ok]=np.nanquantile(sample[ok],.1,axis=1)
    return rms,base


def project(folder,spec):
    meta,out,inv_hash=load_parent(spec)
    inv=sources.inventory()
    require(storage.digest(inv)==inv_hash and inv["calendar_id"]==spec["source"]["id"],
            "Daily or minute inventory changed; rebind the sources")
    days=meta["days"]
    require(days==sorted(inv["calendar"]) and max(days)<END,"Invalid cutoff")
    assets={x:k for k,x in enumerate(meta["assets"])}
    ranks,by_day=sources.memberships(inv,days)
    require([by_day[d] for d in days]==meta["rosters"],"Changed disclosure windows")
    stock=sources.stock_panel(inv,days,assets,ranks,by_day)
    require(stock["vendors"]==meta["units"],"Different price denominations")
    cl=stock["cl"]
    op=stock["op"]
    bridge,gap=a2.gap_series(stock)
    t=out["day"].astype(int)
    a=out["asset_id"].astype(int)
    require(np.array_equal(stock["unit"][a,t],out["unit"]) and np.min(t)>=64,"Changed day units")
    y,y5,_=a2.labels(gap,a,t)
    require(np.allclose(y,out["next_gap"],equal_nan=True,rtol=0,atol=1e-12) and
            np.allclose(y5,out["adverse5"],equal_nan=True,rtol=0,atol=1e-12),"Gap replay not aligned")
    low=low_projection(inv,days,assets,by_day)
    low[(low>cl*(1+1e-7))|(low>op*(1+1e-7))]=np.nan
    rms=np.empty(len(t));q10=np.empty(len(t))
    for start in range(0,len(t),2048):
        sl=slice(start,start+2048)
        r=a[sl,None];j=t[sl,None]+np.arange(-64,1)
        rms[sl],q10[sl]=backward(cl[r,j],low[r,j])
    terminals=np.full((len(t),len(HORIZONS)),np.nan)
    ok=np.ones(len(t),bool)
    for h in range(1,max(HORIZONS)+1):
        j=np.minimum(t+h,len(days)-1)
        ok&=(t+h<len(days))&bridge[a,j]&np.isfinite(gap[a,j])
        if h in HORIZONS:
            terminals[ok,HORIZONS.index(h)]=cl[a[ok],j[ok]]/cl[a[ok],t[ok]]
    require(np.array_equal(np.isfinite(terminals[:,2]),np.isfinite(y5)),"Five-session endpoint mismatch")
    known=np.isfinite(y)
    signal=known&(y<=out["line_D"][:,0])
    high=known&(y>out["line_D"][:,1])
    basis=np.isin(out["unit"],[j for j,v in enumerate(meta["units"],1) if v[1]=="as_traded"])
    out.update(rms=rms,q10=q10,term=terminals,basis=basis)
    out.pop("adverse5")
    for k in ("q_D","q_E"):
        del out[k]
    np.savez_compressed(folder/"linked.npz",**out)
    stats=dict(rows=len(t),assets=len(np.unique(a)),known=int(known.sum()),stop=int(signal.sum()),
               high=int(high.sum()),last=int((t+1>=len(days)).sum()),q10=int(np.isfinite(q10).sum()),
               start=days[t[0]],end=days[t[-1]],as_traded=int((known&basis).sum()))
    seal(folder,dict(identity=storage.digest(spec),cutoff=END,stats=stats))


def inputs(folder,key):
    receipt=check(folder,identity=key,cutoff=END)
    with np.load(folder/"linked.npz",allow_pickle=False) as v:
        data=dict(v)
    require(receipt["fields"]["stats"]["rows"]==len(data["row"]),"Incomplete path projection")
    return data,receipt

"""One-sector, one-clock review. Preselect by score before looking at either outcome."""
import numpy as np

from . import t3_long_metrics as mt


def selection(d,g,a,b,mask):
    n=len(d.days)
    shared=mask&np.isfinite(a)&np.isfinite(b)
    count=np.bincount(g.day[shared],minlength=n)
    ix=np.flatnonzero(shared&(count[g.day]>=2))
    slots=int(np.count_nonzero(count>=2))
    # Preserve the original tie breaker even if constituents arrive out of order.
    ix=ix[np.lexsort((g.asset[ix],g.day[ix]))]
    day=g.day[ix]
    asset=g.asset[ix]
    if np.any((day[1:]==day[:-1])&(asset[1:]==asset[:-1])):
        return mt.selection(d,g,a,b,mask)

    def winners(score):
        best=np.full(n,-np.inf)
        np.maximum.at(best,day,score[ix])
        tied=ix[score[ix]==best[day]]
        picks=tied[np.r_[True,np.diff(g.day[tied])!=0]] if slots else tied
        panel={}
        for i in picks:
            symbol=str(g.asset[i])
            candidate=mt.cm.Candidate(symbol,int(g.rank[i]),g.target,float(score[i]),None,None,
                                      mt.number(g.own[i]),mt.number(g.y[i]))
            panel[d.days[g.day[i]]]={(g.target,symbol):candidate}
        if len(panel)!=slots:
            raise ValueError('Incomplete selection calendar')
        return panel

    # Keep the complete trading calendar and both t-5 histories, including unobserved picks.
    _,path=mt.ab.compare(d.days,winners(b),winners(a))
    paired=[r for r in path if r['gross_bps'] is not None]
    result=mt.cm.stats(paired,slots)
    indices=np.flatnonzero(count>=2)
    possible=int(np.count_nonzero(np.bincount(g.day[mask])>=2))
    result.update(names=len(ix),missing=slots-len(paired),first=d.days[indices[0]] if slots else None,
                  last=d.days[indices[-1]] if slots else None,possible=possible,
                  coverage=slots/possible if possible else None)
    series=np.full(n,np.nan)
    for i,r in enumerate(path):
        if r['gross_bps'] is not None:
            series[i]=r['net_bps']['high']
    if int(np.isfinite(series).sum())!=len(paired) or (paired and
        not np.isclose(result['high'],mt.average(series),atol=1e-10)):
        raise ValueError('Turnover reconciliation mismatch')
    return result,series,[]

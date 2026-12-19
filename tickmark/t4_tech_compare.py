"""Paired parent/subgroup comparisons for T4, with shared controls and explicit overlap."""
from collections import Counter
from datetime import datetime,timedelta
import numpy as np
import pyarrow.parquet as pq
from . import (t4_tech_inputs as groups,t4_wide as w,t4_wide_book as book,
               t4_wide_stats as stats,t4_wide_report as report)

PARENT=groups.PARENT
THEMES=groups.THEMES
COMPARE=(stats.ADAPT,stats.FULL)
LABEL='unique_plan_mean'
RULE=dict(methods=COMPARE,reference='same original XLK model family and untouched OOF action',
          keys='prior row id + side + exact quantity; validate membership, clocks, mark, rank, controls',
          match='both policies and both fixed reference actions must have cost and fill in both scenarios',
          aggregation='one plan in a theme; control estimate by first averaging available tags within original plan only if ALL its tags have joint support, then day equal. No trade or picking a tag.',
          size='include 10 and 1000 separately and buy/sell; no account claims',
          time='action shares and quantiles by plan, never infer actual fills from start time',
          inference='same 5-session, 400 draw calendar blocks as parent. Adjusted primary joint gate only on original adaptive vs now and ten across 9 themes. Parent contrasts exploratory.',
          safeguard='no scoring or selection of terminal weights, no use of 2026 observations or later disclosures')


def verify_order_keys(parent_ids,child_ids):
    """Match by immutable input row, not the position in a filtered month's array."""
    if (len(np.unique(parent_ids))!=len(parent_ids) or len(np.unique(child_ids))!=len(child_ids)
        or not len(child_ids)):
        raise ValueError('Duplicate or empty plan identity')
    idx=np.argsort(parent_ids)
    where=np.searchsorted(parent_ids[idx],child_ids)
    if np.any(where>=len(idx)) or not np.array_equal(parent_ids[idx[where]],child_ids):
        raise ValueError('Unknown technology plan')
    return idx[where]


def stockdays(ledger):
    cols=['day','day_index','row_id','asset','width','rank','sector','published','prior_at','prior34',
          'decision_from','earliest_execution','deadline','terminal','mature_by','reference','terminal_price']
    tab=pq.read_table(ledger.root/'stock_days.parquet',columns=cols,use_threads=False)
    if len(tab)*4!=ledger.size or ledger.dates[-1]>=w.END:
        raise ValueError('Unregistered ledger scope')
    return {k:tab[k].to_numpy() for k in cols}


def clocks(table,ref):
    days=table['day']
    if not len(days) or max(days)>=w.END or set(table['sector'])!={PARENT}:
        raise ValueError('Unexpected parent classification')
    if np.any((table['rank']<1)|(table['rank']>150)):
        raise ValueError('Non-scoreable rank')
    first=getattr(ref,'first_minute',60)
    expected={}
    for day in set(days):
        opened,closed,_=ref.calendar[day]
        op,end=map(datetime.fromisoformat,(opened,closed))
        expected[day]=((op+timedelta(minutes=first)).isoformat(),(op+timedelta(minutes=first+1)).isoformat(),
                      (end-timedelta(minutes=7)).isoformat(),closed,(end+timedelta(minutes=1)).isoformat())
    for v in zip(*(table[x] for x in ('day','decision_from','earliest_execution','deadline','terminal',
                  'mature_by','published','prior_at','prior34','day_index','width'))):
        d,begin,earliest,last,end,ready,pub,prior,good,day_idx,width=v
        if (expected[d]!=(begin,earliest,last,end,ready) or not pub<=begin<=last<ready<w.END or
            (good and (not prior or prior>=begin)) or ref.days[day_idx]!=d or
            int((datetime.fromisoformat(last)-datetime.fromisoformat(begin)).total_seconds())!=(int(width)-1)*60):
            raise ValueError('Broken market, publication or execution clock')


def pair_index(child,table,expected,parent,base):
    if child.dates!=parent.dates:
        raise ValueError('Incompatible parent development calendar')
    slots=verify_order_keys(base['row_id'],table['row_id'])
    if not np.array_equal(slots,np.flatnonzero(expected)):
        raise ValueError('Lost or duplicated cohort orders')
    for k,v in table.items():
        if not np.array_equal(v,base[k][slots],equal_nan=v.dtype.kind in 'fc'):
            raise ValueError('Changed original plan metadata '+k)
    mapped=(slots[:,None]*4+np.arange(4)).ravel()
    for k in ('side','qty','day','dead','has34'):
        if not np.array_equal(getattr(child,k),getattr(parent,k)[mapped]):
            raise ValueError('Plan dimension changed '+k)
    for arm in stats.BOTH:
        a=child.get(arm)
        p=parent.get(arm)
        for k in ('start','cost','fill','complete'):
            if not np.array_equal(getattr(a,k),getattr(p,k)[mapped],equal_nan=True):
                raise ValueError('Baseline path changed '+arm+'/'+k)
    return mapped


def action_rows(ledger,name,first=60):
    a=ledger.get(stats.ADAPT)
    for (side,q),use in ledger.views.items():
        taken=use & a.admit
        start=a.start[taken]
        if np.any(start<0) or np.any(start>ledger.dead[taken]) or not len(start):
            raise ValueError('Invalid T4 time')
        p,q50,q90=np.quantile(start,[.1,.5,.9],method='higher')
        yield dict(theme=name,side=side,quantity=q,orders=int(taken.sum()),first=int((start==0).sum()),
              first_decision_offset=first,pre_1030_decisions=int((start+first<60).sum()),
              first10=int((start<=10).sum()),over60=int((start>60).sum()),deadline=int((start==ledger.dead[taken]).sum()),
              earlier_than_10=int((start<10).sum()),exactly_10=int((start==10).sum()),
              p10_min=int(p),p50_min=int(q50),p90_min=int(q90),mean_min=float(start.mean()),
              candidate_direct=int((taken&a.direct).sum()),trigger=int((taken&(a.reason==0)).sum()),
              basic_model_fallback=int((taken&(a.reason==4)).sum()),
              capacity=int((taken&np.isin(a.reason,(2,3))).sum()))


def matched(child,parent,slots,arm):
    a=child.get(arm)
    ref=parent.get(arm)
    ok=a.complete & ref.complete[slots]
    for baseline in stats.BOTH:
        ok &= child.get(baseline).complete
    local=np.flatnonzero(ok)
    p=slots[local]
    y=np.column_stack((ref.cost[p]-a.cost[local], a.fill[local]-ref.fill[p]))
    if not np.isfinite(y).all():
        raise ValueError('Non-finite matched action')
    changed=a.start[local]!=ref.start[p]
    same=~changed
    if np.any(np.abs(y[same])>1.e-10):
        raise ValueError('Identical decisions produced different outcomes')
    return local,p,y,changed.astype(float)


def measures(ledger,name,arm,ids,delta,changes,weights,denominator,output):
    for (side,q),stratum in ledger.views.items():
        use=stratum[ids]
        counts,sums=stats.combine(ledger.day[ids[use]],delta[use],ledger.nd)
        fields=dict(theme=name,arm=arm,side=side,quantity=q,pool=int((stratum & denominator).sum()))
        r=dict(**fields,**stats.paired_measures(counts,sums),
               changed_share=float(changes[use].mean()) if use.any() else None)
        values=np.vstack((counts,sums))[None]
        _,draw=stats.bootstrap(values,weights)
        stats.bounds(r,draw[0])
        output['vs_xlk'].append(r)
        if q=='all':
            for year in np.unique(ledger.years[counts>0]):
                keep=ledger.years==year
                output['vs_xlk_years'].append(dict(**fields,year=int(year),
                       **stats.paired_measures(counts[keep],sums[:,keep])))


class MultiTag:
    """Require every assigned arm in the descriptive equal-tag diagnostic. Never cherry-pick."""
    def __init__(self,multiplicity):
        self.want=multiplicity
        self.seen=np.zeros(len(multiplicity),np.int16)
        self.total=np.zeros((len(multiplicity),5))
    def add(self,ids,values,changes):
        if len(np.unique(ids))!=len(ids):
            raise ValueError('Repeated tag')
        self.seen[ids]+=1
        self.total[ids,:4]+=values
        self.total[ids,4]+=changes
    def finish(self):
        if np.any(self.seen>self.want):
            raise ValueError('Unexpected theme membership')
        ids=np.flatnonzero((self.want>0)&(self.seen==self.want))
        x=self.total[ids]/self.want[ids,None]
        return ids,x[:,:4],x[:,4]


class ParentComparison:
    def __init__(self,key,cat):
        self.first=getattr(cat.ref,"first_minute",60)
        self.parent=stats.Ledger(cat,PARENT)
        self.base=stockdays(self.parent)
        clocks(self.base,cat.ref)
        with np.load(groups.root(key)/'membership.npz',allow_pickle=False) as v:
            slots=verify_order_keys(v['row'],self.base['row_id'])
            self.codes=v['groups'][slots]
        self.mult=np.repeat([int(x).bit_count() for x in self.codes],4)
        self.weights=stats.blocks(self.parent.nd)
        self.overlap={a:MultiTag(self.mult) for a in COMPARE}
        self.seen=set()

    def check(self,cat,theme,output):
        if theme in self.seen:
            raise ValueError('Repeated assignment')
        child=stats.Ledger(cat,PARENT)
        src=stockdays(child)
        expected=(self.codes & (1<<THEMES.index(theme)))>0
        slots=pair_index(child,src,expected,self.parent,self.base)
        for a in child.order:
            child.read(a)
        report.check(child.root,cat)
        output['decision_times']+=list(action_rows(child,theme,self.first))
        for arm in COMPARE:
            local,parent,delta,changed=matched(child,self.parent,slots,arm)
            measures(child,theme,arm,local,delta,changed,self.weights,np.ones(child.size,bool),output)
            self.overlap[arm].add(parent,delta,changed)
        self.seen.add(theme)
        child.release()
        return dict(stock_days=len(src['day']),plans=child.size,pointers=child.size*len(child.order),
                    events=len(child.plan),verified_controls=2*child.size)

    def finish(self,output):
        if self.seen!=set(THEMES):
            raise ValueError('Partial themes')
        output['decision_times']+=list(action_rows(self.parent,PARENT,self.first))
        for arm in COMPARE:
            ids,delta,changed=self.overlap[arm].finish()
            measures(self.parent,LABEL,arm,ids,delta,changed,self.weights,self.mult>0,output)
        self.parent.release()
        return dict(unique=int((self.mult>0).sum()),multiple=int((self.mult>1).sum()),
                    theme_plans=int(self.mult.sum()),distribution=dict(Counter(map(str,self.mult.tolist()))))

"""Use the compact reader and preselection for the continuous minute evaluation only."""
from collections import Counter,defaultdict
from copy import copy
import gc

import numpy as np

from . import (t3_continuous_compare as base,t3_long_intraday_metrics as minutes,
               t3_long_metrics as mt,t3_review_selection as top,t3_fold_projection as columns)


def predictions(d,g,inputs):
    def read(tag,part,group,fields=None):
        k,r,m=inputs[tag]
        proof=m['groups'][g.name][part]['manifest']
        return columns.stage(d,group,k,r,fields,expected=proof,weights=True)

    primary=read('replay','baseline',g)
    values=primary.values
    warning=primary.warning
    short=g.parent==base.plan.SHORT
    if not short:
        c=copy(g)
        c.name+='_minute'
        c.decision=g.entry
        correction=read('replay','correction',c)
        values.update(correction.values)
        warning.update(correction.warning)
        for arm,(reference,view) in minutes.replay.CORRECTIONS.items():
            use=np.isfinite(values[arm])
            if np.any(use&(~np.isfinite(values[reference])|~g.ok[view])):
                raise ValueError('Invented residual correction')
    field='Short' if short else 'AB34'
    values['native']=read('original','baseline',g,[field]).values[field]
    return values,dict(warning)


def clock(d,g,values):
    mask=mt.eligible(d,g)
    observed=np.isfinite(g.y)
    full=g.coverage==1.
    use=mask&g.ok['minute']
    counts=dict(possible=g.eligible_original,removed_before_score=g.excluded,
        forward=int(mask.sum()),target=int((mask&observed).sum()),minute=int(use.sum()),
        matched=int((use&observed).sum()),complete_path=int((use&observed&full).sum()),
        last_print_age_at_most_one=int((use&(g.lag<=1)).sum()),
        reasons=dict(Counter(str(v or 'ok') for v in g.reason[mask])))
    points={k:mt.point(d,g,v,g.y,mask) for k,v in values.items()}
    pairs=(('Short','native'),) if g.parent==base.plan.SHORT else (*minutes.PAIRS,('AB34','native'))
    contrasts,paths={},{}
    for a,b in pairs:
        key=a+'-'+b
        error,paths[key+'/mae']=mt.errors(d,g,values[a],values[b],g.y,mask)
        q=contrasts[key]=dict(error=error)
        if key in minutes.PRIMARY or key=='AB34-AB8':
            q['top'],paths[key+'/top'],_=top.selection(d,g,values[a],values[b],mask)
        if key in minutes.PRIMARY:
            q['dense_error'],paths[key+'/dense_mae']=mt.errors(d,g,values[a],values[b],g.y,mask&full)
    return dict(coverage=counts,points=points,contrasts=contrasts),paths


def sector(d,name,slots,clocks,ranks,inputs):
    replay=base.intraday.replay
    raw=d.broad(name)
    flags=replay.select_flags(ranks,raw)
    results,paths={},defaultdict(list)
    for slot in slots:
        g=replay.group(raw,'sector',clocks,flags,slot)
        values,warning=predictions(d,g,inputs)
        rec,by_day=clock(d,g,values)
        results[str(slot)]=dict(rec,warnings=warning)
        for field,v in by_day.items():
            paths[field].append(v)
        del g,values
    combined,daily=minutes.aggregate(paths,d)
    return dict(slots=results,paired=combined,anchor=raw.target),daily


def execute(layout,b,inputs,prepared):
    key,spec,clocks,ready=prepared
    if key!=inputs['replay'][0] or spec['inputs']['original_design']!=inputs['original'][0]:
        raise ValueError('Stale intraday input')
    ranks=base.intraday.replay.ranks(clocks)
    groups,series={},{}
    slots=spec['protocol']['slots']
    for name in spec['protocol']['groups']:
        d=base.deep.Extended(layout,b,ready,name)
        groups[name],series[name]=sector(d,name,slots,clocks,ranks,inputs)
        print('paired minutes',name,len(slots),flush=True)
        del d
        gc.collect()
    minutes.periods('sector',groups,series)
    return dict(scope='sector',slots=slots,groups=groups)

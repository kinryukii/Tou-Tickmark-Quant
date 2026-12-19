"""Opening alignment around unchanged T4 estimators. Only installed inside an isolated open30 worker."""
from contextlib import contextmanager,ExitStack
from functools import wraps
import numpy as np

from . import (storage,t4_tech_clock as clock,t4_wide as w,t4_wide_bank as bank,t4_wide_run as run,
               t4_wide_two as two,t4_wide_four as four,t4_wide_backward as backward,
               t4_wide_candidates as candidates,t4_wide_classic as classic,
               t4_wide_book as book,t4_wide_stats as stats)
from .t4_research_ten_hooks import temporary

H=clock.WARM
WIDTH=clock.width(390)
SHORT=clock.width(210)


def with_time(original):
    @wraps(original)
    def encode(block,n,side):
        out=original(block,n,side)
        out[:,:,1]=clock.FIRST+block.get('warm_offset',0)+np.arange(n)
        return out
    return encode


def with_remaining_time(original):
    @wraps(original)
    def matrix(records,minute,remaining):
        x=original(records,minute,remaining)
        x[:,1]=np.repeat(clock.FIRST+minute,4)
        return x
    return matrix


def paths_width(original):
    @wraps(original)
    def paths(a,side,stress=0,n=None):
        return original(a,side,stress,bank.WIDTH if n is None else n)
    return paths


class AwaitFullWindow(np.ndarray):
    """The first two intervals have no 30-minute input even in a gap-free market."""


def two_signals(original):
    @wraps(original)
    def predict(model,x):
        y=original(model,x)
        if model is not None and x.shape[-1]==len(bank.orders.REALTIME_FEATURES):
            if np.isfinite(y[:,:H]).any():
                raise ValueError('Unreleased 30-minute input')
            y=y.view(AwaitFullWindow)
        return y
    return predict


def aligned_choice(original):
    @wraps(original)
    def choose(values,schedule,ends,*,waits=False):
        if not isinstance(values,AwaitFullWindow):
            return original(values,schedule,ends,waits=waits)
        # Select on the first theoretically possible complete window. No look-forward for the first good quote.
        release=values[:,H:].view(np.ndarray)
        residual=schedule[:,H:]-H
        start,why,_,final=original(release,residual,ends-H)
        if waits:
            later=original(release,residual,ends-H,waits=True)
            return np.concatenate((np.broadcast_to(start[:,None],(len(start),H)),later),axis=1)+H
        return start+H,why,np.full(len(start),np.nan),final
    return choose


def trim(a):
    """Shrink only the inference view of models that require a full 30-bar window."""
    result=dict(a,width=a['width']-H,warm_offset=H)
    for name in ('anchor','live'):
        if name in a:
            result[name]=a[name][:,H:]
    for name in ('history','schedule'):
        if name in a:
            result[name]=a[name][:,:,H:]
    if 'schedule' in a:
        result['schedule']=result['schedule']-H
    if 'paths' in a:
        raise ValueError('Prediction cannot request forward labels')
    return result


def restore(out,original_schedule):
    valid=out.start>=0
    out.start[valid]+=H
    nofit=out.reason==3
    out.start[:]=np.where(nofit,original_schedule[:,:,None,None],out.start)
    # The timestamp of an initial score stays the true initial time. There is no score at t=0.
    out.extra['first_full_window_score']=out.initial.copy()
    out.initial.fill(np.nan)
    for key in list(out.extra):
        if not key.startswith('wait_'):
            continue
        old=out.extra[key]
        present=old[...,0]>=0
        first=out.start[:,:,:,out.where['r1_'+key[5:]]]
        initial=np.where(present,first,-1)
        prefix=np.broadcast_to(initial[...,None],(*initial.shape,H))
        out.extra[key]=np.concatenate([prefix,np.where(old>=0,old+H,old)],axis=-1).astype(np.int16)
        if out.extra[key].shape[-1]!=WIDTH or (initial[present]<H).any():
            raise ValueError('Incorrect real-time teacher alignment')


def complete_window(original):
    @wraps(original)
    def predict(engine,models,details,out):
        parent=engine.bk.load
        def load(rows,*args,**kw):
            return trim(parent(rows,*args,**kw))
        with (temporary(engine.bk,'load',load),temporary(bank,'WIDTH',WIDTH-H),
              temporary(bank,'SHORT',SHORT-H)):
            original(engine,models,details,out)
        if (out.reason==3).any():
            default=parent(out.rows,fields=('schedule',))['schedule'][:,:,0]
        else:
            default=np.zeros((len(out.rows),2),np.int16)
        restore(out,default)
    return predict


def legacy_actions(original):
    @wraps(original)
    def predict(engine,models,out):
        original(engine,models,out)
        ok=out.start>=0
        if not np.isin(out.start[ok],[0,10]).all():
            raise ValueError('Wrong legacy action')
        out.start[ok]+=clock.OFFSET
        out.extra['legacy_decision_score']=out.initial.copy()
        out.initial.fill(np.nan)
    return predict


def legacy_protocol(original):
    def protocol(group):
        rule=original(group)
        if group=='legacy':
            rule['overlap']=clock.POLICY['legacy']
        return rule
    return protocol


def label_times(bk,day):
    return clock.clocks(*bk.ref.calendar[bk.name(int(day))][:2])


def score_specification(original):
    def configure(cat):
        spec,_,pairs=original(cat)
        metrics=spec['protocol']['config']
        metrics['units']='bp; fill fractions; time in minutes from first decision at open+29'
        spec['protocol_id']=storage.digest(metrics)
        return spec,storage.digest(dict(stage='evaluation',spec=spec)),pairs
    return configure


@contextmanager
def activate():
    if (bank.WIDTH,bank.SHORT)!=(324,144) or w.PROTOCOL['orders']['first_minute']!=clock.OLD_DECISION:
        raise ValueError('Wrong or already nested T4 process version')
    with ExitStack() as stack:
        put=lambda mod,k,value:stack.enter_context(temporary(mod,k,value))
        put(w,'PROTOCOL',clock.protocol(w.PROTOCOL))
        put(bank,'WIDTH',WIDTH)
        put(bank,'SHORT',SHORT)
        put(bank,'fixed',with_time(bank.fixed))
        put(bank,'paths',paths_width(bank.paths))
        put(bank,'choose',aligned_choice(bank.choose))
        put(backward,'matrix',with_remaining_time(backward.matrix))
        put(two,'score',two_signals(two.score))
        put(four,'predict',complete_window(four.predict))
        put(candidates,'predict',complete_window(candidates.predict))
        put(classic,'legacy_predict',legacy_actions(classic.legacy_predict))
        put(classic,'protocol',legacy_protocol(classic.protocol))
        put(run,'CONTRACT',dict(run.CONTRACT,lag='decision open+29; normal execution open+30, stress +31; deadline close-7; reference at the initial decision',opening=clock.POLICY))
        put(book,'METRICS',dict(book.METRICS,rows='t=0 at open+29. Original stock, side and quantity. Normal fill t+1, stress t+2, cutoff at close.',opening=clock.POLICY))
        put(book,'label_times',label_times)
        put(stats,'specification',score_specification(stats.specification))
        yield

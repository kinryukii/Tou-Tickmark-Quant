"""Resume the original V3 estimator with independent buy and sell support where proof differs.

The shared prefix is identical. Fork sufficient statistics before the first asymmetric
mature interval. No choice of features, weights, sample dates or targets is changed.
"""
from contextlib import contextmanager, closing
from copy import deepcopy
from types import SimpleNamespace
import json, sqlite3, sys
import numpy as np
from . import (study, storage, t4_wide as w, t4_v3 as v, t4_v3_history as history,
               t4_v3_features as f, t4_v3_learning as learn, t4_v3_handoff as recover,
               t4_v3_store as disk, t4_v3_size as size)
from .t4_research_ten_hooks import temporary

def split(block,counts):
    a=f.compact.anchors(block.day,block.width)
    take=f.compact.positions(a,block.width)
    target=block.target(take)
    z=np.isfinite(target[...,:-1:3,0])&np.isfinite(target[...,2:-1:3,0])&(a[:,None,None,:]>=0)
    buy,sell=z[:,:,0],z[:,:,1]
    counts['buy_only']+=int(np.count_nonzero(buy&~sell))
    counts['sell_only']+=int(np.count_nonzero(sell&~buy))
    # Let the original sampler choose anchors and normalize each supported
    # order to one vote. No invalid response is imputed. For an unequal mask
    # the second column is merely a duplicate RHS for the fixed-width kernel.
    def project(side):
        def view(pick):
            if not np.array_equal(take,pick):
                raise ValueError('Unexpected order grid')
            if side is None:
                return target
            return np.broadcast_to(target[:,:,side:side+1],target.shape)
        proxy=SimpleNamespace(day=block.day,width=block.width,info=block.info,minute=block.minute,target=view)
        samples=f.Block.samples(proxy)
        return SimpleNamespace(day=block.day,ids=block.ids,daily=block.daily,samples=lambda:samples)
    if np.array_equal(buy,sell):
        shared=project(None)
        return shared,shared
    counts['separate']+=1
    return project(0),project(1)

def columns(a,b):
    if a.shape!=b.shape or a.shape[-1]!=2:
        raise ValueError('Wrong directional columns')
    out=a.copy()
    out[...,1]=b[...,1]
    return out

def combine(fits):
    (a,p,n,x),(b,q,m,y)=fits
    if a is None or b is None or a['until']!=b['until'] or p['end']!=q['end']:
        raise ValueError('Expected two mature, aligned estimators')
    if (tuple(a['coef'])!=tuple(b['coef']) or x['support'].keys()!=y['support'].keys() or
            (a['selection'] is None)!=(b['selection'] is None) or n!=m):
        raise ValueError('Different arm availability needs side-specific capacity fallback')
    coef=type(a['coef'])((k,columns(u,b['coef'][k])) for k,u in a['coef'].items())
    trees=[a['trees'][0],b['trees'][1]]
    select=None
    if a['selection'] is not None:
        g,h=a['selection'],b['selection']
        if any(g[k]!=h[k] for k in ('first','end','dates')):
            raise ValueError('Differing inner periods')
        select=dict(g,orders=[g['orders'][0],h['orders'][1]],
                    score=columns(g['score'],h['score']),stability=columns(g['stability'],h['stability']),
                    components=tuple(columns(c,d) for c,d in zip(g['components'],h['components'],strict=True)))
    model=dict(coef=coef,trees=trees,temporal=columns(a['temporal'],b['temporal']),
               selection=select,until=a['until'])
    prior=dict(end=p['end'],ridge=coef['F12'],elastic=coef['elastic'],trees=tuple(t[0] for t in trees))
    notes=dict(x,owner={k:[z[0],y['owner'][k][1]] for k,z in x['owner'].items()},
               iterations=[x['iterations'][0],y['iterations'][1]],
               by_side={s:{k:t[k] for k in ('plans','dates','rows','support')} for s,t in zip(w.SIDES,(x,y),strict=True)})
    return model,prior,(n+m)//2,notes

@contextmanager
def directional(first):
    base=history.History
    fit=learn.fit
    counts=dict(buy_only=0,sell_only=0,separate=0,separate_folds=0)
    class Fork(base):
        second=None
        def ingest(self,blocks,low,high,*,reuse=True,consume=None):
            if high<=first:
                return super().ingest(blocks,low,high,reuse=reuse,consume=consume)
            if not reuse or low<first:
                raise ValueError('Expected chronological boundary')
            if self.second is None:
                if low!=first:
                    raise ValueError('Missing branch start')
                self.second=deepcopy(self)
            other=[]
            def produce():
                for b in blocks:
                    if consume is not None:
                        consume(b)
                    left,right=split(b,counts)
                    other.append(right)
                    yield left
            super().ingest(produce(),low,high)
            base.ingest(self.second,iter(other),low,high)
            if self.second.at!=self.at:
                raise ValueError('Different as-of times')
    def independent(hist,prior):
        if hist.second is None:
            return fit(hist,prior)
        # Ranks use each column independently. Restore prior scores for
        # both histories before recombining the selected side columns.
        hist.second.scores=list(hist.scores)
        fits=[]
        nonlinear=learn.nonlinear
        for side,branch in enumerate((hist,hist.second)):
            def single(z,y,weight):
                # Keep the passed-through binning and weighted-tree implementations.
                with temporary(learn,'SIDE',(side,)):
                    only,=nonlinear(z,y,weight)
                return [only,only]
            with temporary(learn,'nonlinear',single):
                fits.append(fit(branch,prior))
        hist.scores=[columns(a,b) for a,b in zip(hist.scores,hist.second.scores,strict=True)]
        counts['separate_folds']+=1
        return combine(fits)
    with temporary(history,'History',Fork),temporary(learn,'fit',independent):
        yield counts

def resume(attempt,check):
    label,key=recover.failed(attempt)
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        row=db.execute("""select a.result from attempts a join designs d on d.id=a.design_id
            where a.id=? and a.status='completed' and json_extract(d.spec,'$.protocol.target')='T4'
            and json_extract(d.spec,'$.protocol.design')=? and json_extract(d.spec,'$.protocol.cutoff_exclusive')=?
            and json_extract(d.spec,'$.protocol.stage')='Check V3 directional support after a failed conditional fold'
            and json_extract(d.spec,'$.protocol.failed')=? and json_extract(d.spec,'$.protocol.source')=?""",
            (check,v.NAME,w.END,attempt,key)).fetchone()
    if row is None:
        raise ValueError('Need completed independent proof check')
    evidence=json.loads(row[0])
    if not evidence['verified'] or evidence['label']!=label:
        raise ValueError('Missing support difference')
    first=evidence['first']
    spec=v.register('Conditional continuation with independent directional support',
        ['t4_v3_sides','t4_v3_supportcheck','t4_v3_handoff','t4_v3_size','t4_v3_history','t4_v3_learning'],
        cohort=label,source=key,failed=attempt,proof_trial=check,begin=first,
        rule='Continue the original objective, one vote per supported order, all and only verified labels of its own direction. Fork moment tables after scoring. No change to arms, prior, cutoffs, history or validation.')
    with study.track(w.scope(),'fit',spec) as t,directional(first) as counts:
        recover.recover(attempt)
        with disk.open_release(label,size.GROUP) as chain:
            if not counts['separate'] or chain.key!=key:
                raise ValueError('No verified branch')
            known=evidence['both_buyOnly_sellOnly'].values()
            if counts['buy_only']<sum(item[1] for item in known) or counts['sell_only']<sum(item[2] for item in known):
                raise ValueError('Lost directional proof')
            t.result=dict(label=label,trial=t.attempt,source=key,origins=len(chain.items),new_fits=0,
                          restored_first=first,verified=check,counts=counts,head=chain.last)
            w.emit('directional_complete',**t.result)

if __name__=='__main__':
    resume(*map(int,sys.argv[1:]))

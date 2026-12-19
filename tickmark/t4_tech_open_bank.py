"""Causal projection reference and the original chronological T4 splits at the earlier clock."""
from argparse import ArgumentParser
from contextlib import contextmanager
from types import SimpleNamespace
import numpy as np

from . import (storage,study,t4_tech_clock as clock,t4_tech_inputs as groups,t4_tech_prior as earlier,
               t4_tech_scope as scope,t4_tech_project as project,t4_tech_sources as sources,
               t4_wide as w,t4_wide_frames as frames,t4_wide_bank as bank,t4_wide_daily as daily,
               t4_wide_bars as bars)
from .resources import JobMeter
from .t4_research_ten_hooks import temporary
from .t4_sector import single_writer

PARENT=groups.PARENT
UNIVERSES=(PARENT,*groups.THEMES)


def reference(projection):
    if len(projection)!=64 or set(projection)-set('0123456789abcdef'):
        raise ValueError('Missing earlier projection')
    _,m=frames.source(projection)
    spec=m['configuration']
    if (storage.digest(spec)!=projection or m['clock']!=clock.POLICY
        or spec['code']!=w.pipeline._implementation(*spec['code'])):
        raise ValueError('Stale opening clock or projection')
    src=spec['input']
    prior,meta=earlier.source(src['binding'])
    ready=w.verify(sources.location(src['sources'],'ready'),src['sources'])
    tape=bars.verified(w.path('training','tapes',src['tape']))
    if (prior.name!=src['daily'] or max(meta['calendar'])>=w.END or
        storage.digest(meta['calendar'])!=src['calendar'] or set(m['months'])!=set(tape['months'])
        or storage.digest(ready['source'])!=src['sources'] or ready['source']['input']['daily']!=prior.name):
        raise ValueError('Opening timeline changed')
    ref=SimpleNamespace(id=projection,tape=dict(tape,daily=prior.name),calendar=meta['calendar'],
                hashes=m['months'],days=tuple(sorted(meta['calendar'])),months=sorted(m['months']),
                sources=src['sources'],ready=ready,prior=(prior,meta),first_minute=clock.FIRST)
    return ref,src


def prepare(projection):
    ref,src=reference(projection)
    _,old=groups.verify(src['binding'])
    upstream=dict(old['input'],projection=projection,daily=src['daily'],sources=src['sources'],
                  blocks=storage.digest(ref.hashes),reference_binding=src['binding'])
    spec=w.register('XLK and theme views for 30-minute earliest execution',upstream,
                    ('t4_tech_open_bank','t4_tech_clock','t4_tech_inputs','t4_tech_scope','t4_tech_project',
                     't4_wide_bank','t3_peer_inputs','t3_peer_groups'),
                    subdivision=groups.PLAN,terminal=old['protocol']['terminal'],
                    original_family_rules=old['protocol']['plans'],comparison='matched +29 parent and separate +60 starts on the +29 counterfactual tape')
    spec['protocol']=clock.protocol(spec['protocol'])
    key=storage.digest(spec)
    dest=groups.root(key)
    meter=JobMeter()
    with study.track(w.scope(),'fit',spec) as trial,single_writer(dest.parent/('lock-'+key)):
        w.emit('earlier_membership',attempt=trial.attempt,binding=key)
        def build(tmp):
            with temporary(groups,'timedelta',earlier.at_first),temporary(daily,'source',lambda:ref.prior):
                groups.build(tmp,key,spec,ref,meter)
        added=storage.tree_bytes(dest) if storage.publish(dest,build) else 0
        m,_=groups.verify(key)
        if m['coverage']['parent']['train_stock_days']!=ref.ready['coverage']['eligible_at_decision']:
            raise ValueError('Bad opening denominator')
        trial.result=dict(coverage=m['coverage'],fit=trial.key,identity=key,new_fits=0,new_bytes=added,resources=w.guard(meter))
        w.emit('earlier_bound',attempt=trial.attempt,binding=key,added=added,
               coverage={k:[v['train_stock_days'],v['oof_plans'],v['oof34']] for k,v in m['coverage'].items()})


class OpeningBank(scope.ParentBank):
    """Raw 30-bar sequences must come from the vendor actually selected by minute 29."""
    def __init__(self,ref):
        super().__init__(ref,PARENT)
        self.origins=self.origins-(30-clock.FIRST)*60*10**9
        if (np.any(self.clocks[:-1]>=self.origins[1:]) or
            not np.isin(self.meta['width'],[project.WIDTH,project.SHORT]).all()):
            raise ValueError('Unusable opening grid')

    def raw(self,rows):
        rows=scope.rows_for(rows,len(self.meta['day']))
        raw=np.full((len(rows),390,5),np.nan)
        ix=np.searchsorted(self.offsets[1:],rows,side='right')
        for j in np.unique(ix):
            month=self.files[j][1]
            if month not in self.cache:
                part=range(self.offsets[j],self.offsets[j+1])
                names={int(self.meta['row'][i]):dict(day=self.name(int(self.meta['day'][i])),
                        asset=str(self.meta['asset'][i]),vendor=int(self.meta['feed'][i])) for i in part}
                records={}
                for x in project.archive(self.ref.tape,self.ref.sources,self.ref.ready,month,names):
                    if names[x['row']]['vendor']!=x['vendor']:
                        raise ValueError('Sequence feed differs from the projected feed')
                    records[x['row']]=np.frombuffer(x['tape'],dtype='<f8').reshape(-1,5)
                if set(records)!=set(names):
                    raise ValueError('Missing opening sequence')
                self.cache[month]=records
                if len(self.cache)>4:
                    self.cache.popitem(last=False)
            for k in np.flatnonzero(ix==j):
                x=self.cache[month][int(self.meta['row'][rows[k]])]
                raw[k,:len(x)]=x
        zero=raw[:,:,4]==0
        raw[:,:,:4][zero]=raw[:,:,3][zero,None]
        return raw


def bind(key,theme):
    if theme not in UNIVERSES:
        raise ValueError('Unknown opening theme')
    m,spec=groups.verify(key)
    if spec['protocol'].get('opening')!=clock.POLICY:
        raise ValueError('Original 60-minute study cannot be used for the earlier clock')
    base,src=reference(m['parent'])
    if storage.digest(base.hashes)!=spec['input']['blocks'] or base.sources!=spec['input']['sources']:
        raise ValueError('Opening binding changed')
    ident=dict(binding=key,theme=theme,scope=clock.NAME,sector=PARENT,parent=base.id,
               profile=m['profile'],membership=m['files']['membership.npz'],
               code=w.pipeline._implementation('t4_tech_clock','t4_tech_open_bank','t4_tech_time_rules',
                                             't4_tech_scope','t4_tech_open'))
    ref=SimpleNamespace(**{**vars(base),'id':ident})
    def frames_for(tape_key,partial=None):
        if tape_key!=m['tape'] or partial is not None:
            raise ValueError('Only full opening refits are admitted')
        return ref
    def load(frame,sector_id):
        if frame is not ref or sector_id!=PARENT:
            raise ValueError('Expected admitted XLK tape')
        obj=OpeningBank(base)
        if storage.digest(obj.commits)!=m['source']:
            raise ValueError('Different earlier commitment')
        with np.load(groups.root(key)/'membership.npz',allow_pickle=False) as f:
            if not np.array_equal(obj.meta['row'],f['row']):
                raise ValueError('Changed membership projection')
            mask=(np.ones(len(f['row']),bool) if theme==PARENT else (f['groups']&(1<<groups.THEMES.index(theme)))>0)
        label='parent' if theme==PARENT else theme
        if int(mask.sum())!=m['coverage'][label]['train_stock_days']:
            raise ValueError('Incomplete early cohort')
        return scope.ThemeBank(obj,ref,mask)
    return m['tape'],ref,spec['input'],frames_for,load


@contextmanager
def provider(key,theme):
    from . import t4_tech_time_rules as rules
    tape,ref,shared,get_ref,get_bank=bind(key,theme)
    with (temporary(bank,'frames_for',get_ref),temporary(bank,'Bank',get_bank),
          temporary(daily,'source',lambda:ref.prior),rules.activate()):
        yield tape,ref,shared


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('projection')
    prepare(p.parse_args().projection)

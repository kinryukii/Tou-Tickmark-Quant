"""Original 116 open+29 arms against newly reconstructed labels, with transactional fold storage."""
from argparse import ArgumentParser
from contextlib import ExitStack,contextmanager,closing
from collections import Counter
from pathlib import Path
from time import perf_counter
import gc,json,os,sqlite3,sys
import numpy as np
from threadpoolctl import threadpool_limits
from . import (t4_v3 as v,t4_v3_bank as bank,t4_v3_store as disk,storage,study,t4_wide as w,
    t4_tech_time_rules as rules,t4_tech_universe as universe,t4_tech_stock as individual,
    t4_wide_run as run,t4_wide_candidates as candidates,t4_wide_final as final,
    t4_tech_compute as compute,t4_tech_rounds as rounds,t4_tech_runtime as runtime,t4_tech_sampled as sampled,
    t4_tech_bins as bins,t4_wide_classic as classic)
from .t4_sector import single_writer
from .resources import JobMeter
from .t4_research_ten_hooks import temporary
from tools.t4_wide_batch import TABLE

PHASES=(*universe.FAMILIES,'terminal','individual')
PREVIOUS=dict(densepairedseq=3383,pairedseq=3339,sequence=3263,candidates=3150,window=3068,
    densesequence=3067,backward=2992,paired=3000,smooth=2931,denseforest=2923,forest=2785)
BASE=['t4_v3_bank','t4_v3_store','t4_v3_classic','t4_wide_run','t4_wide_bank','t4_tech_fast',
      't4_tech_time_rules','t4_tech_sampled','t4_tech_bins','t4_tech_runtime','t4_wide_accel']
def module(name):
    if name=='individual':
        return individual
    if name=='terminal':
        return final
    return run.family_module(TABLE[name][0])

def optimizers():
    rounds.register()
    choices={}
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        for phase,num in PREVIOUS.items():
            raw=db.execute("""SELECT json_extract(d.spec,'$.input.runtime_checks'),json_extract(d.spec,'$.input.projection.optimizer')
                FROM designs d JOIN attempts a ON a.design_id=d.id WHERE a.id=? AND a.status='completed'
                AND json_extract(d.spec,'$.protocol.target')='T4' AND json_extract(d.spec,'$.protocol.family')=?
                AND json_extract(d.spec,'$.protocol.opening.version')='technology-open30-v1'
                AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=?""",(num,phase,w.END)).fetchone()
            if not raw:
                raise ValueError('Missing reference implementation '+phase)
            steps=[int(k) for k,_ in json.loads(raw[0]) if int(k)!=26]
            compute.components(steps,phase)
            choices[phase]=steps
            if phase=='smooth':
                config=json.loads(raw[1])
    return dict(steps=choices,original=config['compute'],operations=config['efficiency']['choices'],
                use_bins=config['storage']['use_bins'],references=PREVIOUS)

@contextmanager
def active(bk,k,settings):
    phases=settings['steps'].get(k,[])
    codes=tuple(bk.common.m.plan['input']['sectors'])
    local=codes if bk.sector in codes else (bk.sector,)
    with (rules.activate(),temporary(w,'SECTORS',local),sampled.apply(settings['original'],k),
          bins.activate(k=='context' and settings['use_bins']),runtime.enabled(settings['operations'],k),
          compute.apply(compute.components(phases,k))):
        yield

def rule(bk,k):
    saved=bk.common.m.plan['protocol']
    if k=='terminal':
        return saved['terminal']
    mod=module(k)
    expected=saved['stock_model'] if k=='individual' else saved['families'][k]
    actual=mod.protocol(k)
    if storage.digest(actual)!=storage.digest(expected):
        raise ValueError('Earlier model protocol changed '+k)
    return actual

def design(bk,k,config):
    model=module(k)
    dep=[compute.module_name(i) for i in config['steps'].get(k,[])]
    required=list(dict.fromkeys([*BASE,model.__name__.split('.')[-1],*getattr(model,'DEPENDENCIES',()),*dep]))
    spec=v.register('V3 compatibility forward training',required,family=k,rule=rule(bk,k),
        order_sizes=w.SHARES,sides=w.SIDES,opening=v.clock.POLICY,group=bk.sector,cohort=bk.label,
        optimizer=config,fold_policy='chronological. Refit only after previous labels mature. Terminal never scored.',
        verified=bk.common.choices,storage='separate paired databases, original teachers, rolling checkpoint and final parameters')
    spec['input']=dict(projection=bk.common.key,source=storage.digest(bk.commits),scope='full',
                       first=bk.day0,stop=bk.stop,cohort=bk.label)
    if k in ('candidates','terminal'):
        parent=disk.complete(bk.label,'intraday')
        if not parent or parent['source']!=spec['input']['source']:
            raise ValueError('An aligned intraday release is required')
        spec['input']['teacher']=[parent['design'],parent['head']]
    return spec

class Engine(run.Engine):
    def __init__(self,bk,spec,model,meter,chain):
        super().__init__(bk,spec,model,meter)
        self.training=chain.t
        self.result=chain.r
        self.chain=chain
        self.latest=None
        self.teacher=None
        self.checkpoint=chain.group in ('context','window','individual','intraday')
        self.counts=Counter()

    def get_model(self,path,meta=None):
        if path.parent==self.training:
            if self.latest and self.latest[0]==path.name:
                return self.latest[1]
            return self.chain.model(path.name)
        if self.teacher and path.parent==self.teacher.t:
            return self.teacher.model(path.name)
        raise ValueError('Unrecognized V3 teacher model')

    def get_output(self,path,fields=None):
        if path.parent==self.result:
            return self.chain.output(path.name,fields)
        if self.teacher and path.parent==self.teacher.r:
            return self.teacher.output(path.name,fields)
        raise ValueError('Unrecognized V3 teacher output')

    def parent(self,engine):
        if engine is not self or not self.teacher:
            raise ValueError('Unaligned parent')
        if self.teacher.items[self.number]['name']!=self.name or self.teacher.items[self.number]['origin']!=self.origin:
            raise ValueError('Later forecast used as parent')
        return dict(train=self.teacher.t,result=self.teacher.r,parent_key=self.teacher.key,
                    folds=[(s['name'],s['model'],s['oof']) for s in self.teacher.items])

    def process(self,progress,limit=None):
        chain=self.chain
        chain.validate()
        until=min(limit or len(self.origins),len(self.origins))
        with ExitStack() as scope:
            scope.enter_context(temporary(run,'read_model',self.get_model))
            scope.enter_context(temporary(run,'read_output',self.get_output))
            if self.group=='candidates':
                self.teacher=scope.enter_context(disk.open_release(self.bk.label,'intraday'))
                if [self.teacher.key,self.teacher.last]!=self.spec['input']['teacher']:
                    raise ValueError('Different parent chain')
                scope.enter_context(temporary(candidates,'source',self.parent))
            for i,o in enumerate(self.origins[:until]):
                self.number,self.origin=i,o
                self.end=self.origins[i+1] if i+1<len(self.origins) else o
                terminal=o==self.bk.stop
                self.name='terminal' if terminal else self.bk.name(o)
                self.forward=self.bk.dates(o,self.end)
                desc=dict(origin=int(o),stop=int(self.end),cutoff_ns=int(self.bk.cutoff(o)),
                          forward=len(self.forward),label=self.bk.label,terminal=terminal)
                if i<len(chain.items):
                    item=chain.items[i]
                    if item['name']!=self.name or any(item[k]!=y for k,y in desc.items()):
                        raise ValueError('Origin changed on resume')
                else:
                    self.guard()
                    t=perf_counter()
                    models,details,count=self.module.train(self)
                    output=None if terminal else self.predict(models,details,self.forward)
                    if output is not None and not np.array_equal(output['row'],self.bk.meta['row'][self.forward]):
                        raise ValueError('Mismatched OOF orders')
                    info=dict(desc,details=details,fits=int(count),seconds=round(perf_counter()-t,5))
                    # Each non-terminal model feeds only its lawful next fold, except the old R2 parent teacher.
                    item=chain.add(self.name,info,models,output,keep=self.checkpoint or terminal)
                    self.latest=(self.name,models) if self.group in ('context','window','individual') else None
                    self.counts.update(new_fits=int(count),new_origins=1)
                    del models,output
                    if i%10==0 or terminal or i+1==until:
                        progress(self.name,i+1,len(self.origins),self.counts)
                    if i%20==0:
                        gc.collect()
                self.counts.update(fits=item['fits'],rows=item['forward'])
                self.completed.append((item['name'],item['model'],item['oof']))
            if until==len(self.origins):
                if self.counts['rows']!=len(self.bk.dates(self.origins[0],self.bk.stop)):
                    raise ValueError('Incomplete OOF dates')
                chain.validate()
                chain.model('terminal')
                chain.seal(arms=self.arms,source=self.source,rows=self.counts['rows'],fits=self.counts['fits'])
        return self.counts

def terminal(bk,chain,meter,spec,progress):
    total=Counter()
    def guard():
        return w.guard(meter,final.LIMIT)
    with disk.open_release(bk.label,'intraday') as teacher:
        if [teacher.key,teacher.last]!=spec['input']['teacher']:
            raise ValueError('Wrong final teacher')
        series=dict(folds=[(x['name'],x['model'],x['oof']) for x in teacher.items])
        def read(path,fields=None):
            if path.parent!=teacher.r:
                raise ValueError('Teacher path changed')
            return teacher.output(path.name,fields)
        with temporary(run,'read_output',read):
            for k in range(4):
                round_id,side=k//2+1,k%2
                name='r'+str(round_id)+'_'+w.SIDES[side]
                if k>=len(chain.items):
                    models,details=final.measure_fit(chain.t,bk,teacher.r,series,round_id,side,guard)
                    info=dict(details=details,fits=len(models)*2,terminal=True,origin=bk.stop,forward=0)
                    chain.add(name,info,models,None)
                    total.update(new_fits=info['fits'],new_origins=1)
                    progress(name,k+1,4,total)
                    del models
                    gc.collect()
                total.update(fits=chain.items[k]['fits'])
                if len(chain.model(name))*2!=chain.items[k]['fits']:
                    raise ValueError('Invalid 108 model')
    chain.seal(arms=[],source=storage.digest(bk.commits),rows=0,fits=total['fits'])
    return total
def execute(bk,k,settings,meter,*,limit=None,worker='single'):
    if (bk.sector=='per_security')!=(k=='individual') or k not in PHASES:
        raise ValueError('Incompatible T4 worker')
    t0=perf_counter()
    ident=bk.label+'-'+k
    out=v.path('training','progress','worker-'+worker+'.json')
    with active(bk,k,settings),threadpool_limits(limits=1):
        spec=design(bk,k,settings)
        with study.track(w.scope(),'fit',spec) as t,single_writer(v.path('training','locks',ident)):
            def progress(name,i,n,counts):
                state=dict(phase=k,label=bk.label,attempt=t.attempt,key=t.key,position=name,fold=i,total=n,
                     seconds=round(perf_counter()-t0,3),counts=dict(counts),pid=os.getpid(),resources=meter.snapshot())
                storage.atomic_write(out,state)
                if worker=='single':
                    w.emit('fold',cohort=bk.label,phase=k,i=i,n=n,seconds=state['seconds'],fits=counts['new_fits'])
            progress('start',0,0,Counter())
            if bk.n==0:
                folder=disk.base('training',bk.label,k)
                record=dict(design=t.key,source=storage.digest(bk.commits),cutoff=w.END,reason='no eligible data',
                            label=bk.label,group=k,origins=0,fits=0,rows=0)
                storage.atomic_write(folder/'complete.json',record)
                t.result=dict(new_fits=0,reason=record['reason'],new_bytes=0)
                return t.result
            with disk.Chain(bk.label,k,t.key) as chain:
                start=chain.size_on_disk()
                if k=='terminal':
                    counts=terminal(bk,chain,meter,spec,progress)
                else:
                    e=Engine(bk,spec,module(k),meter,chain)
                    try:
                        counts=e.process(progress,limit)
                    finally:
                        e.cache.clear()
                        del e
                finished=(chain.t/'complete.json').is_file()
                t.result=dict(attempt=t.attempt,key=t.key,label=bk.label,phase=k,new_fits=counts['new_fits'],
                     fits=counts['fits'],rows=counts['rows'],origins=len(chain.items),complete=finished,
                     new_bytes=chain.size_on_disk()-start,elapsed_s=round(perf_counter()-t0,4),resources=meter.snapshot())
                if worker=='single':
                    w.emit('compatibility',**t.result)
    return t.result

def run_one(label,phases,limit=None):
    meter=JobMeter()
    config=optimizers()
    common=bank.Shared()
    bk=bank.Bank(common,label)
    w.emit('attached',label=label,rows=bk.n,info=meter.snapshot())
    for phase in phases:
        execute(bk,phase,config,meter,limit=limit)
        gc.collect()

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('cohort')
    p.add_argument('phases',choices=PHASES,nargs='+')
    p.add_argument('--limit',type=int)
    a=p.parse_args()
    run_one(a.cohort,a.phases,a.limit)

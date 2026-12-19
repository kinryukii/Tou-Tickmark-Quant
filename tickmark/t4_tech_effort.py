"""Decision record for one T4 performance intervention. Isolated, full-fold trials only."""
from argparse import ArgumentParser
from contextlib import closing
import json,sqlite3
from statistics import median
from . import (storage,study,t4_tech_compute as compute,t4_tech_runtime_fold as fold,
               t4_tech_runtime_scope as scope,t4_wide as w,t4_tech_clock as clock,t4_wide_run as run)
from .t4_sector import single_writer

MIB=2**20
CODE=('t4_tech_effort','t4_tech_compute','t4_tech_runtime_fold')
RULE=dict(target='T4',stage='opening runtime full-cycle cost gate for one intervention',
          opening=clock.POLICY,cutoff_exclusive=w.END,orders='No changes of calendar, rows, targets, teachers or policy.',
          repeat='At least two fresh unprofiled processes per side. Multiple comparison subjects must have balanced coverage.',
          proof='Every model count, training detail digest and full output array hash must match the stored reference.',
          choice='At least 5% lower median CPU time without over 3% longer wall time or 16 MiB extra peak. Alternatively save 16 MiB of process peak or job commit while neither grows more than 4 MiB and both times grow at most 2%. Apply per case.',
          baseline='For backward, also require gains over the original pre-16 engine because the first two superseding checks regressed.')


def compare(left,right):
    if min(len(left),len(right))<2:
        raise ValueError('Use at least two timings for each side')
    def metrics(rows):
        return dict(wall=median(r['wall'] for r in rows),cpu=median(r['cpu'] for r in rows),
                    peak=median(r['resources']['process_peak_working_set_bytes']/MIB for r in rows),
                    commit=median(r['resources']['job_peak_commit_bytes']/MIB for r in rows))
    before,after=map(metrics,(left,right))
    elapsed=after['wall']/before['wall']
    cpu=after['cpu']/before['cpu']
    mem=[after[k]-before[k] for k in ('peak','commit')]
    speed=cpu<=.95 and elapsed<=1.03 and max(mem)<=16
    memory=min(mem)<=-16 and max(mem)<=4 and max(cpu,elapsed)<=1.02
    return dict(before=before,after=after,wall_ratio=elapsed,cpu_ratio=cpu,peak_mib=mem[0],
                commit_mib=mem[1],approved=speed or memory)


def read(db,number,mode):
    row=db.execute("""SELECT d.id,d.spec,a.result FROM attempts a JOIN designs d ON d.id=a.design_id
       WHERE a.id=? AND a.status='completed' AND d.stage='fit' AND json_extract(d.spec,'$.protocol.target')='T4'
       AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=? AND json_extract(d.spec,'$.protocol.session')=?
       AND json_extract(d.spec,'$.protocol.opening.first_decision')=29""",(number,w.END,fold.DAY)).fetchone()
    if not row:
        raise ValueError('Missing resource proof '+str(number))
    key,raw,result=row
    spec,r=json.loads(raw),json.loads(result)
    source=dict(spec['input'])
    keys=source.pop('keys',None)
    if keys is not None:
        name,method=spec['subject'],spec['method']
        sequence=tuple(sorted(map(int,spec['operations'])))
        expected=compute.design(dict(input=source),name,method,compute.components(sequence,method),False,keys)
        if mode=='original':
            raise ValueError('Need pre-16 reference')
    else:
        name,method=source['subject'],source['method']
        sequence=()
        expected=dict(protocol=fold.RULE,code=w.pipeline._implementation(*fold.CODE),input=source,
                      mode='before' if mode=='original' else 'after')
    if (key!=run.key_for(spec) or key!=run.key_for(expected) or r.get('costs') or
        r['new_fits']<=0 or r['new_bytes']!=0 or not r['rows'] or not r['proof']['values']
        or not source['info']['label']<=fold.DAY<source['info']['end_exclusive']<w.END):
        raise ValueError('Ineligible trial, changed source or diagnostic timing')
    signature=storage.digest([source,r['new_fits'],r['rows'],r['proof'],r['details']])
    return (name,method),sequence,keys,signature,r


def rows_for(numbers):
    if len(set(numbers))!=len(numbers):
        raise ValueError('Repeated attempt')


def assess(step,before,after,original):
    batches={'before':before,'after':after,'original':original}
    rows_for(before+after+original)
    groups={}
    predecessor=None
    route=None
    receipts={}
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True,timeout=45)) as db:
        for side,numbers in batches.items():
            for n in numbers:
                case,steps,keys,proof,trial=read(db,n,side)
                if side=='after':
                    if not steps or steps[-1]!=step or not keys:
                        raise ValueError('Mismatched treatment')
                    steps=steps[:-1]
                if side!='original':
                    if predecessor is None:
                        predecessor=steps
                    elif steps!=predecessor or step in steps:
                        raise ValueError('Several changes in one comparison')
                if keys:
                    if route and keys!=route:
                        raise ValueError('Changed resource profile')
                    route=keys
                trace=groups.setdefault(case,dict(before=[],after=[],original=[],proof=proof))
                if trace['proof']!=proof:
                    raise ValueError('Observed a different training or forecast result')
                trace[side].append(trial)
                receipts[str(n)]=storage.digest(trial)
    if not route or not groups:
        raise ValueError('No complete paired evidence')
    decisions={}
    for (subject,method),data in groups.items():
        key=subject+'/'+method
        checks=decisions[key]=dict(current=compare(data['before'],data['after']),proof=data['proof'])
        if method=='backward' or data['original']:
            checks['original']=compare(data['original'],data['after'])
    passed=all(x['approved'] for case in decisions.values() for name,x in case.items() if name!='proof')
    policy=scope.roster(*route)
    lib=compute.components([step],next(iter(groups))[1])[step]
    return dict(step=step,prefix=list(predecessor),keys=route,attempts=batches,decisions=decisions,
                methods=sorted({k[1] for k in groups}),purpose=lib.PURPOSE,approved=passed,hashes=receipts,
                source=storage.digest(policy),protocol=RULE,code=w.pipeline._implementation(*CODE,
                            *(compute.module_name(i) for i in (*predecessor,step))))


def verify(key,keys=None,*,recheck=False):
    if len(key)!=64 or set(key)-set('0123456789abcdef'):
        raise ValueError('Invalid performance record key')
    folder=w.path('training','profiles','open30',key)
    w.verify(folder,key)
    proof=storage.read(folder/'profile.json')
    if (storage.digest(proof)!=key or proof['protocol']!=json.loads(storage.encode(RULE)) or
        keys is not None and list(keys)!=proof['keys'] or
        proof['code']!=w.pipeline._implementation(*proof['code'])):
        raise ValueError('Different cost proof or implementation')
    if recheck and storage.digest(assess(proof['step'],**proof['attempts']))!=key:
        raise ValueError('Paired measurements no longer reproduce')
    return proof


def execute(step,before,after,original):
    record=assess(step,before,after,original)
    key=storage.digest(record)
    folder=w.path('training','profiles','open30',key)
    with study.track(w.scope(),'fit',dict(protocol=RULE,record=record)) as trial,single_writer(folder.parent/('lock-'+key)):
        def build(tmp):
            storage.write(tmp/'profile.json',record)
            w.seal(tmp,key)
        new=storage.publish(folder,build)
        saved=verify(key,record['keys'])
        trial.result=dict(profile=key,approved=saved['approved'],new_fits=0,
                          new_bytes=storage.tree_bytes(folder) if new else 0)
        w.emit('measured_step',attempt=trial.attempt,step=step,**trial.result,decisions=record['decisions'])


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('step',type=int,choices=compute.BUDGET)
    for k in ('before','after','original'):
        p.add_argument('--'+k,type=int,nargs='+',required=k!='original',default=[])
    a=p.parse_args()
    execute(a.step,a.before,a.after,a.original)

"""Measure a released operation on the earlier stock implementation, without changing its base profile."""
from argparse import ArgumentParser
from contextlib import ExitStack
import json
from tempfile import TemporaryDirectory
from threadpoolctl import threadpool_limits
from . import (storage,study,t4_tech_compute as compute,t4_tech_dispatch as dispatch,
               t4_tech_effort as gate,t4_tech_runtime_scope as scope,t4_tech_runtime_fold as fold,
               t4_tech_train as train,t4_wide as w,t4_wide_run as run,t4_wide_bank as bank)
from .resources import JobMeter

CODE=('t4_tech_plain',*compute.CODE,'t4_tech_dispatch')
ALLOWED=('backward','forest','denseforest')
RULE=dict(compute.RULE,stage='full fold transfer check on the original stock implementation',
          baseline='No 13-17 operations. Original projection and serialization. Match the registered pre-13 timings when available.',
          treatment='Only the listed previously released low-level operations, without changing the original stock profile.',
          eligibility='Restrict to stock methods with a full training archive. Do not consume any economic outcome.')
APPROVAL=dict(dispatch.RULE,stage='transfer a proven implementation to wholly unstarted methods in older stock groups',
              policy='Keep the original whole-group projection, prior implementation and all existing fit IDs. Never modify a started job. No activation of steps 13-17.')


def older(keys,policy):
    spec=storage.read(train.views.index_location(keys[0])/'spec.json')
    full=set(train.views.SECTORS)-{train.views.P}
    full.update(train.views.HOLD+s for s in spec['input']['symbols'])
    if storage.digest(spec)!=keys[0] or not set(policy['subjects']).issubset(full):
        raise ValueError('Missing original stock cohort')
    return sorted(full-set(policy['subjects']))


def released(db,keys,method,steps):
    if method not in ALLOWED:
        raise ValueError('Unexpected transfer phase')
    known=dispatch.published(db,keys).get(method,{})
    if not steps or list(known)[:len(steps)]!=list(steps):
        raise ValueError('Require an explicitly released stack')
    return {i:known[i] for i in steps}


def design(keys,source,checks):
    return dict(protocol=RULE,input=source,keys=list(keys),checks=list(checks.items()),
                code=w.pipeline._implementation(*CODE,*(compute.module_name(i) for i in checks)))


def measure(keys,name,method,steps):
    if method not in ALLOWED:
        raise ValueError('Only separately proven tree and backward methods')
    policy=scope.roster(*keys)
    # Capture the original execution path before entering the optional archive projection.
    base=train.sampled.apply
    meter=JobMeter()
    with dispatch._read() as db:
        checks=released(db,keys,method,steps) if steps else {}
    parts=compute.components(steps,method)
    with ExitStack() as contexts,threadpool_limits(limits=1):
        if name in policy['subjects']:
            if (name,method) not in fold.CASES:
                raise ValueError('Use a registered baseline case')
            contexts.enter_context(scope.resource(*keys,name,method))
        elif name not in older(keys,policy):
            raise ValueError('Not a stock projection')
        _,ref,conf,io=contexts.enter_context(train.model_scope(*keys[:3],name))
        contexts.enter_context(base(conf,method))
        contexts.enter_context(train.binary.enable(io,method))
        if max(ref.days)>=w.END or ref.first_minute!=29:
            raise ValueError('Stale opening scope')
        module=run.family_module(train.TABLE[method][0])
        engine=run.Engine(bank.Bank(ref,name),run.design(module,method,ref,False),module,meter)
        template,meta,outputs=fold.define(engine,policy,'before')
        spec=design(keys,template['input'],checks)
        with (study.track(w.scope(),'fit',spec) as trial,compute.apply(parts),
              TemporaryDirectory(dir=w.path('training','progress'),prefix='.t4-transfer-') as where):
            w.emit('transfer_check',subject=name,method=method,attempt=trial.attempt,steps=steps)
            trial.result=r=fold.perform(engine,meta,outputs,trial,where)
            w.emit('transfer_measured',subject=name,method=method,attempt=trial.attempt,steps=steps,
                   rows=r['rows'],proof=r['proof']['hash'][:12],fits=r['new_fits'],wall=r['wall'],cpu=r['cpu'],
                   peak=r['resources']['process_peak_working_set_bytes']/gate.MIB,
                   commit=r['resources']['job_peak_commit_bytes']/gate.MIB)


def evidence(db,keys,attempt):
    row=db.execute("""SELECT d.id,d.spec,a.result FROM attempts a JOIN designs d ON d.id=a.design_id
        WHERE a.id=? AND d.stage='fit' AND a.status='completed'
        AND json_extract(d.spec,'$.protocol.target')='T4' AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=?
        AND json_extract(d.spec,'$.protocol.opening.first_decision')=29 AND json_extract(d.spec,'$.protocol.session')=?
        AND json_extract(d.spec,'$.protocol.stage') IN (?,?)""",
        (attempt,w.END,fold.DAY,RULE['stage'],fold.RULE['stage'])).fetchone()
    if not row:
        raise ValueError('Missing completed original-stock fold')
    uid,raw,data=row
    spec=json.loads(raw)
    if spec['protocol']['stage']==fold.RULE['stage']:
        case,_,_,proof,result=gate.read(db,attempt,'original')
        if case not in fold.CASES or spec['input']['profile']!=keys[3]:
            raise ValueError('Wrong earlier reference')
        return case,{},proof,result
    ref=spec['input']
    checks={int(i):v for i,v in spec['checks']}
    r=json.loads(data)
    if (run.key_for(spec)!=uid or uid!=run.key_for(design(keys,ref,checks)) or
        ref['profile']!=keys[3] or r.get('costs') or r['new_fits']<=0 or r['new_bytes']!=0
        or not r['rows'] or not r['proof']['values'] or
        not ref['info']['label']<=fold.DAY<ref['info']['end_exclusive']<w.END):
        raise ValueError('Unverified transfer measurement')
    proof=storage.digest([ref,r['new_fits'],r['rows'],r['proof'],r['details']])
    return (ref['subject'],ref['method']),checks,proof,r


def compare(keys,before,after):
    gate.rows_for(before+after)
    if min(len(before),len(after))<2:
        raise ValueError('Two unprofiled runs required per side')
    with dispatch._read() as db:
        items=[evidence(db,keys,i) for i in before+after]
        case,stack,proof,_=items[-1]
        if (stack!=released(db,keys,case[1],list(stack)) or any(
                (s,p)!=(case,proof) or list(ops.items())!=list(({} if i<len(before) else stack).items())
                for i,(s,ops,p,_) in enumerate(items))):
            raise ValueError('Mismatched registered operations or training result')
    values=[r[-1] for r in items]
    check=gate.compare(values[:len(before)],values[len(before):])
    return dict(protocol=APPROVAL,input=dict(keys=list(keys),before=before,after=after,
                hashes=[storage.digest(z) for z in values],proof=proof),method=case[1],subject=case[0],
                steps=list(stack.items()),decision=check,code=w.pipeline._implementation(*CODE,
                *(compute.module_name(i) for i in stack)))


def approvals(db,keys):
    rows=db.execute("""SELECT d.id,d.spec,min(a.id) FROM designs d JOIN attempts a ON a.design_id=d.id
        WHERE d.stage='fit' AND a.status='completed' AND json_extract(d.spec,'$.protocol.target')='T4'
        AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=? AND json_extract(d.spec,'$.protocol.opening.first_decision')=29
        AND json_extract(d.spec,'$.protocol.stage')=? AND json_extract(d.spec,'$.input.keys[0]')=?
        AND json_extract(d.spec,'$.input.keys[3]')=? GROUP BY d.id ORDER BY min(a.id)""",
        (w.END,APPROVAL['stage'],keys[0],keys[3])).fetchall()
    table={}
    for key,raw,_ in rows:
        p=json.loads(raw)
        if not p['decision']['approved']:
            continue
        steps={int(i):v for i,v in p['steps']}
        phase=p['method']
        if (p['input']['keys']!=list(keys) or key!=run.key_for(p) or
            p['protocol']!=json.loads(storage.encode(APPROVAL)) or
            p['code']!=w.pipeline._implementation(*CODE,*(compute.module_name(i) for i in steps)) or
            steps!=released(db,keys,phase,list(steps))):
            raise ValueError('Unverified earlier-profile approval')
        if phase in table and table[phase]!=(key,steps):
            raise ValueError('A transfer is already frozen for this method')
        table[phase]=(key,steps)
    return table


def transfer(keys,before,after):
    spec=compare(keys,before,after)
    phase=spec['method']
    passed=spec['decision']['approved']
    with dispatch._read() as db:
        old=approvals(db,keys)
    if passed and phase in old and old[phase][0]!=run.key_for(spec):
        raise ValueError('A different transfer is already registered')
    with study.track(w.scope(),'fit',spec) as trial:
        trial.result=dict(approved=passed,method=phase,receipt=trial.key,new_fits=0,new_bytes=0)
    with dispatch._read() as db:
        if passed and approvals(db,keys)[phase][0]!=trial.key:
            raise ValueError('Transfer did not reproduce')
    w.emit('transfer_result',attempt=trial.attempt,decision=spec['decision'],**trial.result)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('keys',nargs=4)
    p.add_argument('subject')
    p.add_argument('method',nargs='?',choices=ALLOWED)
    p.add_argument('--steps',nargs='+',type=int,choices=compute.BUDGET,default=[])
    p.add_argument('--before',nargs='+',type=int,default=[])
    p.add_argument('--after',nargs='+',type=int,default=[])
    a=p.parse_args()
    if a.subject=='transfer' and not a.method and not a.steps:
        transfer(a.keys,a.before,a.after)
    elif a.method and not a.before and not a.after:
        measure(a.keys,a.subject,a.method,a.steps)
    else:
        p.error('Expected a registered method or two groups of measurement IDs')

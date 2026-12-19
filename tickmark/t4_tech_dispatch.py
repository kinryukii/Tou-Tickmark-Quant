"""Roll out an accepted resource check only at the first registration of a new T4 stock fit."""
from argparse import ArgumentParser
from contextlib import closing,contextmanager
import json,sqlite3
from . import (storage,study,t4_wide as w,t4_wide_run as run,t4_tech_runtime_run as rt,
               t4_tech_effort as gate,t4_tech_compute as compute,t4_tech_runtime_scope as scope,
               t4_tech_train as train,t4_tech_clock as clock)
from .t4_research_ten_hooks import temporary

MODULE='tickmark.t4_tech_dispatch'
CODE=('t4_tech_dispatch','t4_tech_runtime_run',*gate.CODE)
RULE=dict(target='T4',cutoff_exclusive=w.END,opening=clock.POLICY,
          stage='release one measured full-cycle optimization for unopened opening methods',
          subjects=scope.ORDER,registration='No change to a started family. Reopen with its first recorded fit identity.',
          order='Only explicit, completed releases with their full verified prefix for the same phase. No economic inputs.')
FIT_STAGE='fit and emit precommitted T4 policy forecasts'


def _read():
    return closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True,timeout=45))


def release_spec(keys,profile,record):
    return dict(protocol=RULE,input=dict(keys=list(keys),evidence=profile),
                step=record['step'],prefix=record['prefix'],methods=record['methods'],
                code=w.pipeline._implementation(*CODE))


def published(db,keys):
    """Use the existing study log. A measured candidate alone never turns on an optimization."""
    sql="""SELECT d.id,d.spec,min(a.id) FROM designs d JOIN attempts a ON a.design_id=d.id
        WHERE d.stage='fit' AND a.status='completed' AND json_extract(d.spec,'$.protocol.target')='T4'
        AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=? AND json_extract(d.spec,'$.protocol.opening.first_decision')=29
        AND json_extract(d.spec,'$.protocol.stage')=? AND json_extract(d.spec,'$.input.keys[0]')=?
        AND json_extract(d.spec,'$.input.keys[3]')=? GROUP BY d.id ORDER BY min(a.id)"""
    releases={}
    for design,raw,_ in db.execute(sql,(w.END,RULE['stage'],keys[0],keys[3])):
        spec=json.loads(raw)
        evidence=spec['input']['evidence']
        record=gate.verify(evidence,keys)
        if not record['approved'] or design!=run.key_for(release_spec(keys,evidence,record)):
            raise ValueError('Unverified optimization release')
        add(releases,record,evidence)
    return releases


def add(releases,record,evidence):
    if not record['approved'] or not record['methods']:
        raise ValueError('Only approved phases can be released')
    for phase in record['methods']:
        stack=releases.setdefault(phase,{})
        step=record['step']
        if step in stack:
            if stack[step]!=evidence:
                raise ValueError('Ambiguous phase evidence')
            continue
        if list(stack)!=record['prefix'] or step not in compute.BUDGET or (stack and max(stack)>=step):
            raise ValueError('Missing approved prefix or conflicting release')
        stack[step]=evidence


def release(keys,evidence):
    record=gate.verify(evidence,keys,recheck=True)
    if storage.digest(scope.roster(*keys))!=record['source']:
        raise ValueError('Incompatible cohort')
    with _read() as db:
        current=published(db,keys)
    add(current,record,evidence)
    with study.track(w.scope(),'fit',release_spec(keys,evidence,record)) as trial:
        trial.result=dict(evidence=evidence,step=record['step'],new_fits=0,new_bytes=0)
    with _read() as db:
        if published(db,keys)!=current:
            raise ValueError('Check re-open failed')
    w.emit('released',attempt=trial.attempt,methods=record['methods'],**trial.result)


def frozen(db,keys,subject):
    sql="""SELECT DISTINCT d.id,json_extract(d.spec,'$.protocol.family'),
        json_extract(d.spec,'$.input.runtime_checks'),json_extract(d.spec,'$.input.projection.optimizer.efficiency.implementation')
        FROM designs d JOIN attempts a ON d.id=a.design_id WHERE d.stage='fit'
        AND json_extract(d.spec,'$.protocol.target')='T4' AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=?
        AND json_extract(d.spec,'$.protocol.opening.first_decision')=29 AND json_extract(d.spec,'$.protocol.stage')=?
        AND json_extract(d.spec,'$.input.scope')='full' AND json_extract(d.spec,'$.input.projection.index')=?
        AND json_extract(d.spec,'$.input.projection.name')=?"""
    old={}
    for key,method,saved,receipt in db.execute(sql,(w.END,FIT_STAGE,keys[0],subject)):
        if receipt!=keys[3] or method in old:
            raise ValueError('Incompatible or duplicate stock fit identity')
        old[method]=(key,{int(i):v for i,v in json.loads(saved or '[]')})
    return old


def choose(profiles,old,phase):
    if phase in old:
        prior=old[phase][1]
        if list(prior.items())!=list(profiles.get(phase,{}).items())[:len(prior)]:
            raise ValueError('Earlier checks not available for this fit')
        return prior
    return profiles.get(phase,{})


def annotate(spec,phase,checks):
    if not checks:
        return spec
    compute.components(list(checks),phase)
    extra=w.pipeline._implementation(*CODE,*(compute.module_name(i) for i in checks))
    return dict(spec,input=dict(spec['input'],runtime_checks=list(checks.items())),code={**spec['code'],**extra})


@contextmanager
def routed(keys,name,task):
    if name not in scope.roster(*keys)['subjects'] or task not in train.PHASES:
        raise ValueError('Subject or task outside the measured cohort')
    with _read() as db:
        profiles=published(db,keys)
        previous=frozen(db,keys,name)
    design=run.design
    enable=train.binary.enable
    def identity(module,group,ref,pilot):
        # Preflight also re-opens the parent tape and old timing contracts.
        # Only the local stock projection may have a new fit identity.
        if not isinstance(ref.id,dict) or ref.id.get('index')!=keys[0]:
            return design(module,group,ref,pilot)
        if pilot or ref.id.get('name')!=name:
            raise ValueError('Unexpected fit routing')
        spec=annotate(design(module,group,ref,pilot),group,choose(profiles,previous,group))
        if group in previous and run.key_for(spec)!=previous[group][0]:
            raise ValueError('Original identity mismatch for '+name+'/'+group)
        return spec
    @contextmanager
    def apply(profile,phase):
        if phase!=task:
            raise ValueError('Unregistered nested training phase')
        checks=choose(profiles,previous,phase)
        parts=compute.components(list(checks),phase)
        with enable(profile,phase),compute.apply(parts):
            if parts:
                w.emit('runtime_checks',subject=name,method=phase,steps=list(parts),frozen=phase in previous)
            yield
    with temporary(run,'design',identity),temporary(train.binary,'enable',apply):
        yield profiles,previous


def worker(keys,name,phase):
    with routed(keys,name,phase):
        return scope.run(*keys,name,phase)


def command(original):
    def select(self,argv):
        cmd=original(self,argv)
        if cmd[4]==rt.MODULE and cmd[-1] in train.PHASES:
            return [*cmd[:4],MODULE,*cmd[5:]]
        return cmd
    return select


def launch(args):
    if args.subject!='batch' or args.phase is not None:
        raise ValueError('Use the registered stock batch')
    base=rt.queue.main_run
    def main(a):
        a.resource_launcher=__file__
        a.efficiency=dict(a.efficiency,release_rule=RULE,release_code=w.pipeline._implementation(*CODE))
        return base(a)
    with temporary(rt.Workers,'command',command(rt.Workers.command)),temporary(rt.queue,'main_run',main):
        rt.batch(args)


if __name__=='__main__':
    p=ArgumentParser()
    for name in ('key','profile','serial','receipt','subject'):
        p.add_argument(name)
    p.add_argument('phase',nargs='?')
    p.add_argument('--workers',type=int,choices=range(1,17),default=5)
    p.add_argument('--slots',type=int,choices=range(1,17),default=13)
    p.add_argument('--reserve',type=int,default=1216)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--check',action='store_true')
    p.add_argument('--inspect',action='store_true')
    a=p.parse_args()
    route=(a.key,a.profile,a.serial,a.receipt)
    if a.subject=='batch':
        launch(a)
    elif a.phase and not (a.check or a.resume or a.inspect):
        if a.subject=='release':
            release(route,a.phase)
        else:
            worker(route,a.subject,a.phase)
    else:
        p.error('Expected batch, release with an accepted key or one stock fit')

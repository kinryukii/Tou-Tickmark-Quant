"""Overlay only the separately verified, unused methods on an already registered stock group."""
from argparse import ArgumentParser
from contextlib import contextmanager
from . import (t4_tech_plain as plain,t4_tech_dispatch as dispatch,t4_tech_compute as compute,
               t4_tech_train as train,t4_wide as w,t4_wide_run as run)
from .t4_research_ten_hooks import temporary

MODULE='tickmark.t4_tech_pending'
CODE=('t4_tech_pending','t4_tech_plain','t4_tech_dispatch')
rt=dispatch.rt


def assigned(proofs,prior,method):
    key,ops=proofs.get(method,(None,{}))
    if method in prior:
        old=prior[method][1]
        if not old:
            return None,{}
        if list(ops.items())!=list(old.items()):
            raise ValueError('Changed proof for an old fit')
    return key,ops


def stamp(spec,method,proofs,prior):
    verified,ops=assigned(proofs,prior,method)
    if verified:
        spec=dispatch.annotate(spec,method,ops)
        spec=dict(spec,input=dict(spec['input'],original_profile_comparison=verified),
                  code={**spec['code'],**w.pipeline._implementation(*CODE)})
    if method in prior and run.key_for(spec)!=prior[method][0]:
        raise ValueError('Existing method identity changed')
    return spec


@contextmanager
def route(keys,name,phase):
    policy=plain.scope.roster(*keys)
    if phase not in train.PHASES or name not in plain.older(keys,policy):
        raise ValueError('Use the existing profile for this job')
    with dispatch._read() as db:
        proofs=plain.approvals(db,keys)
        # The original projection carries no 13-17 profile. Check the absence explicitly.
        prior=dispatch.frozen(db,(*keys[:3],None),name)
    original=run.design
    binary=train.binary.enable
    def design(module,group,ref,pilot):
        spec=original(module,group,ref,pilot)
        if not isinstance(ref.id,dict) or ref.id.get('index')!=keys[0]:
            return spec
        if (pilot or ref.id.get('name')!=name or 'efficiency' in ref.id['optimizer']):
            raise ValueError('Wrong stock source or runtime generation')
        return stamp(spec,group,proofs,prior)
    @contextmanager
    def activate(config,task):
        if task!=phase:
            raise ValueError('Different training phase')
        key,ops=assigned(proofs,prior,phase)
        with binary(config,phase),compute.apply(compute.components(list(ops),phase)):
            if key:
                w.emit('transferred',subject=name,method=phase,proof=key,steps=list(ops),frozen=phase in prior)
            yield
    with temporary(run,'design',design),temporary(train.binary,'enable',activate):
        yield proofs,prior


def command(original):
    def new(self,argv):
        cmd=original(self,argv)
        if (cmd[4]=='tickmark.t4_tech_train' and
            cmd[-1] in (*plain.ALLOWED,'ledger','score')):
            return [*cmd[:4],MODULE,*cmd[5:8],self.args.receipt,*cmd[8:]]
        return cmd
    return new


def launch(args):
    base=rt.queue.main_run
    def start(a):
        a.resource_launcher=__file__
        a.efficiency=dict(a.efficiency,original_method_rule=plain.APPROVAL,original_method_code=w.pipeline._implementation(*CODE))
        return base(a)
    with temporary(rt.Workers,'command',command(rt.Workers.command)),temporary(rt.queue,'main_run',start):
        dispatch.launch(args)


if __name__=='__main__':
    p=ArgumentParser()
    for col in ('key','profile','serial','receipt','subject'):
        p.add_argument(col)
    p.add_argument('phase',nargs='?',choices=(*plain.ALLOWED,'ledger','score'))
    p.add_argument('--workers',type=int,choices=range(1,17),default=5)
    p.add_argument('--slots',type=int,choices=range(1,17),default=13)
    p.add_argument('--reserve',type=int,default=1216)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--check',action='store_true')
    p.add_argument('--inspect',action='store_true')
    a=p.parse_args()
    keys=(a.key,a.profile,a.serial,a.receipt)
    if a.subject=='batch':
        launch(a)
    elif a.phase and not (a.resume or a.check or a.inspect):
        with route(keys,a.subject,a.phase):
            train.execute(*keys[:3],a.subject,a.phase)
    else:
        p.error('Expected the original stock queue or a registered method')

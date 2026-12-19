"""Two independent final-month deliveries. Existing public and date-bounded archives are immutable."""
from tickmark import storage,study,t3_long_inputs as li
from tickmark.layout import safe_child
from tools import t3_fund_december as dec

LATER=('SKYY','NXTG','IGV')
PARTS={'first':tuple(s for s in dec.RULES['symbols'] if s not in LATER),'later':LATER}
RULE=dict(target='T3',design=li.NAME+'-dated-fund-batches',cutoff_exclusive=li.END,batches=PARTS,
    bounds=dec.PARAMS,source=dec.RULES,policy='all prior months required, no substitution for unavailable anchor sessions',
    failure='only an actual provider limit permits an explicit missing tail after earlier attempts. No silent omissions.')


def validate():
    order=[n for group in PARTS.values() for n in group]
    if len(order)!=len(set(order)) or sorted(order)!=sorted(dec.RULES['symbols']) or any(not v for v in PARTS.values()):
        raise ValueError('Incorrect or overlapping fund groups')


def snapshots(layout,batch):
    validate()
    dec.close_mixed(layout,verify=True)
    loaded={}
    for s in PARTS[batch]:
        p=dec.folder(layout,dec.design(s))
        if p.exists():
            loaded[s]=dec.verified(layout,s)
    return loaded


def status(layout,batch,loaded):
    missing=[s for s in PARTS[batch] if s not in loaded]
    spec=dict(protocol=RULE,batch=batch,available={s:storage.digest(m) for s,(_,m) in loaded.items()},
         absent=missing,code=[storage.file_hash(f) for f in (__file__,dec.__file__)])
    f=dec.funds.folder(layout,'dated-availability',storage.digest(spec))
    return f,spec


def verified(layout,batch):
    loaded=snapshots(layout,batch)
    folder,spec=status(layout,batch,loaded)
    if spec['absent']:
        if batch!='later':
            raise ValueError('Incomplete primary fund archive')
        note=storage.read(safe_child(folder,'manifest.json'))
        if (storage.digest(spec)!=note['id'] or storage.digest(note['spec'])!=note['id'] or
                note['attempted']!=spec['absent'][0] or note['reason'] not in ('provider_rate_limit','http_429')):
            raise ValueError('Unverified final-month omission')
    return loaded,spec


def resume(layout):
    """Explicit acquisition entry only. The ordinary replay never calls a provider."""
    batch='later'
    task=dict(protocol=RULE,scope=batch,urls=[dec.design(s) for s in LATER],code=storage.file_hash(__file__))
    with study.track(li.scope(layout),'fit',task) as trial:
        li.record(trial)
        loaded=snapshots(layout,batch)
        added=0
        reason=None
        for s in LATER:
            if s in loaded:
                continue
            spec=dec.design(s)
            dest=dec.folder(layout,spec)
            with dec.budget.session_lock(layout.data) as granted:
                if not granted:
                    raise RuntimeError('Shared provider queue is busy')
                try:
                    if storage.publish(dest,lambda tmp:dec.supply(tmp,layout,spec)):
                        added+=storage.tree_bytes(dest)
                except RuntimeError as error:
                    tags={'Provider did not supply minute bars: provider_rate_limit':'provider_rate_limit',
                          'Provider status http_429':'http_429'}
                    if str(error) not in tags:
                        raise
                    reason=tags[str(error)]
                    break
            loaded[s]=dec.verified(layout,s)
            print('delivered',s,loaded[s][1]['rows'],flush=True)
        folder,spec=status(layout,batch,loaded)
        if reason:
            note=dict(spec=spec,id=storage.digest(spec),attempted=s,reason=reason)
            if storage.publish(folder,lambda tmp:storage.write(tmp/'manifest.json',note)):
                added+=storage.tree_bytes(folder)
        checked,used=verified(layout,batch)
        if storage.digest(used)!=storage.digest(spec) or set(checked)!=set(loaded):
            raise ValueError('Delivery changed while publishing')
        trial.result=dict(batch=batch,success=sorted(loaded),absent=spec['absent'],reason=reason,
                    id=storage.digest(spec),new_fits=0,new_bytes=added)
        print(trial.result,flush=True)
        return trial.result

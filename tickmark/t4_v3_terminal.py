"""Read the precommitted R1 OOF time series from the V3 transactional chain in 108 full refits."""
from contextlib import contextmanager
from types import SimpleNamespace
import numpy as np
from . import t4_v3 as v,t4_v3_store as disk,t4_wide as w,t4_wide_final as final,storage,study
from .t4_research_ten_hooks import temporary

@contextmanager
def bind(bk,k):
    if k!='terminal' or not bk.n:
        yield
        return
    with disk.open_release(bk.label,'intraday') as teacher:
        spec=v.register('108 terminal from verified V3 OOF chain',
            ['t4_v3_terminal','t4_v3_store','t4_v3_classic','t4_wide_final','t4_wide_two'],
            parent=[teacher.key,teacher.last],cohort=bk.label,
            policy='All eligible prior sessions, all supported minutes and buy/sell. R2 uses original R1 OOF. No terminal scoring.')
        with study.track(w.scope(),'fit',spec) as t:
            teacher.validate()
            slices=bk.folds()
            if (len(teacher.items)!=len(slices) or not teacher.items[-1]['terminal']
              or [r['origin'] for r in teacher.items]!=slices
              or teacher.check_head()['source']!=storage.digest(bk.commits)):
                raise ValueError('Unaligned intraday teacher')
            def rows(current,result,series,stage,side,guard):
                if current is not bk or result!=teacher.r or stage not in (1,2) or side not in (0,1):
                    raise ValueError('Unknown full refit reference')
                engine=SimpleNamespace(bk=bk)
                for f,(left,right) in enumerate(zip([bk.day0,*slices],slices)):
                    if not f and stage==2:
                        continue
                    ids=bk.history(right,right-left)
                    if not len(ids):
                        continue
                    guard()
                    prior=None
                    if stage==2:
                        day,model,oof=series['folds'][f-1]
                        item=teacher.items[f-1]
                        if ((day,model,oof)!=(item['name'],item['model'],item['oof']) or
                            day!=bk.name(left) or item['stop']!=right or not oof or item['terminal']):
                            raise ValueError('Wrong stored R1 fit or prediction')
                        earlier=final.runner.read_output(result/day,('later','row','day'))
                        if not (np.array_equal(earlier['row'],bk.meta['row'][ids])
                             and np.array_equal(earlier['day'],bk.meta['day'][ids])):
                            raise ValueError('Misaligned prediction days')
                        prior=earlier['later']
                    yield from final.parent.rows(engine,ids,side,prior,1,200)
            with temporary(final,'sample',rows):
                yield
            t.result=dict(new_fits=0,training_attempt='separate compatibility trial',verified_teacher=teacher.last)

def verify(label):
    from . import t4_v3_bank as bank,t4_v3_classic as core,t4_v3_runtime as runtime
    bk=bank.Bank(bank.Shared(),label)
    meter=v.JobMeter()
    cfg=core.optimizers()
    with runtime.bound(bk,'terminal'),core.active(bk,'terminal',cfg),bind(bk,'terminal'),disk.open_release(label,'intraday') as c:
        series=dict(folds=[(x['name'],x['model'],x['oof']) for x in c.items])
        def read(p,fields=None):
            if p.parent!=c.r:
                raise ValueError('Changed parent')
            return c.output(p.name,fields)
        with temporary(final.runner,'read_output',read):
            for r in (1,2):
                for side in (0,1):
                    f=final.sample(bk,c.r,series,r,side,lambda:w.guard(meter))
                    x,y,idx,minutes=next(f)
                    if not (len(x)==len(y)==len(idx)==len(minutes) and np.isfinite(x).all() and np.isfinite(y).all()):
                        raise ValueError('Invalid refit slice')
                    f.close()
                    print(label,r,side,len(x),int(np.min(minutes)),int(np.max(minutes)))
if __name__=='__main__':
    import sys
    verify(sys.argv[1])

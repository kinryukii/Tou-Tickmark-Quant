"""Rebuild the sufficient statistics for one historical context fold without creating saved fits."""
import sys,subprocess
from tickmark import (study,t4_v3 as v,t4_wide as w,t4_wide_context as ctx,t4_v3_probe as probe,
                     t4_v3_classic as core,t4_v3_pressure as pressure,storage)
from tickmark.t4_research_ten_hooks import temporary
from pathlib import Path
LABEL='XLK'
K='context'
INDEX=6
def once(exp,mode):
    base=core.Engine.get_model
    count=dict(calls=0,new_fits=0,temporary_ridge=0)
    def restore(engine,path,meta=None):
        if engine.bk.label!=LABEL or engine.number!=INDEX or engine.module is not ctx:
            return base(engine,path,meta)
        if path.parent!=engine.training or path.name!=engine.completed[INDEX-1][0]:
            raise ValueError('Unknown prior reference request')
        count['calls']+=1
        bk=engine.bk
        result=[]
        for side in (0,1):
            state=dict(unrestricted=ctx.moment(ctx.WIDTH),matched=ctx.moment(ctx.WIDTH+34))
            previous=bk.day0
            for o in engine.origins[:INDEX]:
                add=bk.history(o,o-previous)
                if len(add):
                    ctx.add_minutes(bk,add,side,state)
                previous=o
            pred=ctx.linear(state['matched'],ctx.COLS['all34'])
            count['temporary_ridge']+=int(pred is not None)
            result.append(dict(state=state,pred={'ridge_all34':pred} if pred is not None else {}))
        return result
    spec=v.register('Rebuild only prior sufficient statistics for aligned context speed measurement',
        ['t4_v3_probe','t4_v3_classic','t4_wide_context'],source=storage.file_hash(Path(__file__)),
        group=LABEL,phase=K,origin=INDEX,experiment=exp,variant=mode,
        rule='Read archived pre-2026 development fold. Exact historical additions. Original prior validation outputs. No deployment, no saved fit or selection.')
    with study.track(w.scope(),'fit',spec) as t,temporary(core.Engine,'get_model',restore):
        probe.probe(LABEL,K,INDEX,exp,mode,False)
        if count['calls']!=1:
            raise ValueError('Expected one previous fold')
        t.result=count

if __name__=='__main__':
    if sys.argv[1]=='worker':
        once(int(sys.argv[2]),int(sys.argv[3]))
    else:
        meter=v.JobMeter()
        for mode in '0110':
            pressure.headroom(meter,1800)
            subprocess.run([sys.executable,'-B','-u','-m','tools.t4_v3_context_probe','worker',sys.argv[1],mode],check=True)

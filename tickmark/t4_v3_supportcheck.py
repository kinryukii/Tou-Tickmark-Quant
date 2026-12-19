"""Locate asymmetric support in the first uncommitted V3 conditional fold; counts only."""
import sys,sqlite3,json
from contextlib import closing
import numpy as np
from . import (t4_v3 as v, study, storage, t4_wide as w, t4_v3_features as f,
               t4_v3_handoff as recovery, t4_v3_bank as bank, t4_v3_store as disk, t4_v3_size as size)

def inspect(attempt):
    label,key=recovery.failed(attempt)
    cfg=size.settings()
    common=bank.Shared()
    bk=bank.Bank(common,label)
    if disk.complete(label,size.GROUP) or storage.digest(dict(stage='fit',spec=size.protocol(label,bk,cfg)))!=key:
        raise ValueError('Wrong chain')
    path=disk.base('training',label,size.GROUP)/'fits.db'
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as db:
        i,record,digest=db.execute('SELECT i,item,hash FROM fit ORDER BY i DESC LIMIT 1').fetchone()
        if disk.digest(record)!=digest or json.loads(record)['key']!=key:
            raise ValueError('Unrecognized partial history')
        offset=i+1
    folds=bk.folds()
    low,high=folds[offset:offset+2]
    if high>bk.stop or bk.clocks[high-1]>=bk.cutoff(high):
        raise ValueError('Maturity')
    spec=v.register('Check V3 directional support after a failed conditional fold',
        ['t4_v3_supportcheck','t4_v3_features','t4_v3_compact','t4_v3_labels','t4_v3_size'],
        failed=attempt,cohort=label,source=key,offset=offset,interval=[int(low),int(high)],
        purpose='Proof flags only, compared with original ledger for exceptional bars. No parameter or predictive evaluation.')
    with study.track(w.scope(),'fit',spec) as t:
        src=f.Source(common,cfg['sources'])
        ids=bk.dates(low,high)
        counts=np.zeros((len(f.SIZES),3),np.int64)
        mismatch=[]
        controls=0
        for l in range(0,len(ids),cfg['batch']):
            b=src.block(bk,ids[l:l+cfg['batch']])
            a=f.compact.anchors(b.day,b.width)
            pick=f.compact.positions(a,b.width)
            target=b.target(pick)
            def support(x):
                cost=x[:,:,:,:-1:3,0]
                later=x[:,:,:,2:-1:3,0]
                return np.isfinite(cost)&np.isfinite(later)
            buy,sell=support(target).transpose(2,0,1,3)
            for j,p in enumerate([buy&sell,buy&~sell,sell&~buy]):
                counts[:,j]+=p.sum(axis=(0,2))
            for r in np.flatnonzero(np.any(buy!=sell,axis=(1,2))):
                original=b.fallback(r,f.SIZES)
                raw=f.compact.gather(original[None],pick[r:r+1],0)
                np.testing.assert_array_equal(support(raw),support(target[r:r+1]))
                ex=(buy[r]!=sell[r])
                mismatch.append([int(b.ids[r]),str(common.m.days[b.day[r]]),int(ex.sum()),
                    int(((buy[r].sum(axis=1)==0)!=(sell[r].sum(axis=1)==0)).sum())])
                controls+=1
        t.result=dict(trial=t.attempt,label=label,first=int(low),stop=int(high),offset=offset,
            rows=len(ids),both_buyOnly_sellOnly={str(k):z.tolist() for k,z in zip(f.SIZES,counts) if z[1:].any()},
            mismatches=mismatch,verified=controls,new_fits=0)
        w.emit('support_check',**t.result)

if __name__=='__main__':
    inspect(int(sys.argv[1]))

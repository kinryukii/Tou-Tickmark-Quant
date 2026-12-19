"""Use proved time and memory optimizations in the unchanged conditional OOF assessment."""
from argparse import ArgumentParser
from contextlib import ExitStack
from . import (t4_v3 as v, t4_wide as w, t4_v3_store as disk, storage, study, t4_v3_review as review,
    t4_v3_firstslots as initial,t4_v3_rowindex as index,t4_v3_compare as compare,t4_v3_size as size)
from .t4_research_ten_hooks import temporary

def pending():
    ready=[]
    for p in sorted(v.path('training','models').glob('*/conditional/complete.json')):
        l=p.parent.parent.name
        if l!='per_security' and not (review.path('conditional',l)/'manifest.json').is_file():
            ready.append(l)
    return ready

def apply(stack,proof):
    if proof['firstslotscheck']['accepted']:
        stack.enter_context(temporary(review,'size_fold',initial.checked_fold(review.size_fold)))
    if proof['rowindexcheck']['accepted']:
        if not review.settings()['clockproofcheck']['accepted']:
            raise ValueError('Unexpected timing baseline')
        stack.enter_context(temporary(review.clocks,'replay',index.replay))

def run(labels):
    todo=labels or pending()
    if not todo:
        w.emit('no_pending_review',mode='conditional')
        return
    chosen={k:compare.verify(k) for k in ('firstslotscheck','rowindexcheck')}
    parents={k:disk.complete(k,size.GROUP) for k in todo}
    if any(not r or r['label']!=k or r['group']!=size.GROUP or r['cutoff']!=w.END
           or not r['head'] for k,r in parents.items()):
        raise ValueError('Missing conditional release')
    spec=v.register('Deploy verified computation for conditional development validation',
        ['t4_v3_accelerated_review','t4_v3_review','t4_v3_firstslots','t4_v3_rowindex','t4_v3_compare'],
        cohorts=todo,proof=chosen,reference='Unchanged chronological, direction-specific and order-size assessment. Technical execution only.')
    spec.update(fit_identity={k:x['design'] for k,x in parents.items()},protocol_id=storage.digest(spec['protocol']))
    with study.track(w.scope(),'evaluation',spec,weight=.5) as trial,ExitStack() as stack:
        apply(stack,chosen)
        review.run(todo,'conditional')
        receipts={}
        for label in todo:
            p=review.path('conditional',label)/'manifest.json'
            m=storage.read(p)
            if m['fit']!=parents[label]['design'] or m['cohort']!=label or m['cutoff']!=w.END:
                raise ValueError('Wrong review identity')
            receipts[label]=storage.file_hash(p)
        trial.result=dict(attempt=trial.attempt,new_fits=0,receipts=receipts,proof=chosen)

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('labels',nargs='*')
    run(p.parse_args().labels)

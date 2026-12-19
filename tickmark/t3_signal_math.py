"""T3 development diagnostics on fixed out-of-fold scores. No fitting or parameter choice."""
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix

from . import t3_long_metrics as mt,t3_sector_plan as plan

TEST=dict(seed=47,permutations='two opposite cyclic rotations in a seeded within-date ordering, never use labels for donors',
          masks='value moves among present rows only; presence tested jointly with its value',
          ic='within-date Spearman using midranks on observed values; omit constant dates',
          permutations_loss='shuffled minus native absolute error, in bp, positive favors native',
          choice='native minus shuffled first picks. Same calendar, decisions and tie breaks, retain missing winners',
          aggregation='equal eligible rows within date for error, then rotations then clock then session',
          uncertainty='same moving block draws as T3, two sided familywise 95% within each group x model x endpoint, envelope',
          blocks=list(mt.interval.BLOCK_DAYS),repeats=mt.interval.REPLICATES,protocol=mt.interval.EVALUATION_PROTOCOL,
          costs=plan.ROUND_TRIP_BPS,gate=plan.GATE)


def mean(x,axis=0):
    n=np.isfinite(x).sum(axis=axis)
    return np.divide(np.nansum(x,axis=axis),n,out=np.full(np.shape(n),np.nan),where=n>0)


def finite(x):
    return float(x) if np.isfinite(x) else None


def byday(n,day,x):
    out=np.zeros((n,x.shape[1]))
    np.add.at(out,day,x)
    count=np.bincount(day,minlength=n)[:,None]
    return np.divide(out,count,out=np.full_like(out,np.nan),where=count>0)


def ranked(day,x):
    """Midranks centered inside contiguous day groups. Do not break ties by security id."""
    order=np.lexsort((x,day))
    t=day[order]
    y=x[order]
    start=np.r_[0,np.flatnonzero(t[1:]!=t[:-1])+1,len(t)]
    block=np.r_[0,np.flatnonzero((t[1:]!=t[:-1])|(y[1:]!=y[:-1]))+1,len(t)]
    def mid(q):
        return np.repeat((q[1:]+q[:-1]-1)*.5,np.diff(q))
    result=np.empty(len(day))
    result[order]=mid(block)-mid(start)
    return result


def spearman(n,day,x,y):
    out=np.full(n,np.nan)
    if len(day)<2:
        return out
    a=ranked(day,x)
    b=ranked(day,y)
    den=np.sqrt(np.bincount(day,a*a,minlength=n)*np.bincount(day,b*b,minlength=n))
    return np.divide(np.bincount(day,a*b,minlength=n),den,out=out,where=den>0)


def choices(n,day,assets,scores):
    """Original top-one rule in batches. Rows with missing outcomes still compete."""
    book=np.full((n,scores.shape[1]),-1,np.int32)
    if not len(day):
        return book
    order=np.lexsort((assets,day))
    t=day[order]
    a=assets[order]
    if np.any((t[1:]==t[:-1])&(a[1:]==a[:-1])) or not np.isfinite(scores).all():
        raise ValueError('Duplicate or nonfinite slate')
    start=np.r_[0,np.flatnonzero(t[1:]!=t[:-1])+1]
    sizes=np.diff(np.r_[start,len(day)])
    v=scores[order]
    maximum=np.maximum.reduceat(v,start,axis=0)
    loc=np.minimum.reduceat(np.where(v==np.repeat(maximum,sizes,axis=0),
                    np.arange(len(v),dtype=np.int32)[:,None],len(v)),start,axis=0)
    ok=sizes>=2
    book[t[start[ok]]]=order[loc[ok]]
    return book


def payoffs(n,day,assets,own,relative,scores):
    """Column zero vs every other column, using each arm's own pick five sessions earlier."""
    picks=choices(n,day,assets,scores)
    used=picks[:,0]>=0
    shape=(n,scores.shape[1]-1)
    if not used.any():
        return {k:np.full(shape,np.nan) for k in ('flip','gross',*plan.ROUND_TRIP_BPS)}
    ident=np.unique(assets,return_inverse=True)[1].reshape(-1)[picks]
    switches=np.zeros_like(picks)
    switches[5:]=(used[5:]&used[:-5])[:,None]&(ident[5:]!=ident[:-5])
    def delta(a):
        return a[:,:1]-a[:,1:]
    own_diff=delta(own[picks])
    gross=1.e4*np.where(np.isfinite(own_diff),own_diff,delta(relative[picks]))
    gross[~used]=np.nan
    change=np.where(used[:,None],ident[:,:1]!=ident[:,1:],np.nan)
    return dict(flip=change,gross=gross,**{k:gross-price*delta(switches) for k,price in plan.ROUND_TRIP_BPS.items()})


def donor(day,assets,seed,valid=None):
    """Fixed as-of universe and deterministic ordering, independent of file order."""
    out=np.tile(np.arange(len(day)),(2,1))
    use=np.arange(len(day)) if valid is None else np.flatnonzero(valid)
    if len(use)<2:
        return out
    use=use[np.lexsort((assets[use],day[use]))]
    permutation=np.random.default_rng(seed).random(len(use))
    ix=use[np.lexsort((permutation,day[use]))]
    t=day[ix]
    start=np.r_[0,np.flatnonzero(t[1:]!=t[:-1])+1]
    stop=np.r_[start[1:],len(ix)]
    left=np.roll(ix,1)
    right=np.roll(ix,-1)
    left[start]=ix[stop-1]
    right[stop-1]=ix[start]
    out[:,ix]=np.stack((left,right))
    return out


def features(names):
    positions={k:i for i,k in enumerate(names)}
    if len(positions)!=len(names):
        raise ValueError('Ambiguous feature list')
    for i,name in enumerate(names):
        if name.endswith('_present'):
            if name[:-8] not in positions:
                raise ValueError('Unpaired availability flag')
            yield [i,positions[name[:-8]]],None,'joint'
        elif name+'_present' in positions:
            yield [i],positions[name+'_present'],'observed'
        else:
            yield [i],None,'direct'


def permute(day,asset,x,names,score,predict,seed):
    """Only predict changed rows, in batches bounded by approximately 20 MiB of inputs."""
    if len(score)!=len(x) or x.shape[1]!=len(names) or not np.isfinite(x).all():
        raise ValueError('Invalid replay support')
    base=predict(x,np.arange(len(x)))
    gap=float(np.max(np.abs(base-score),initial=0.))
    if not np.isfinite(base).all() or gap>1.e-10:
        raise ValueError('Frozen prediction mismatch '+str(gap))
    full=donor(day,asset,seed)
    result=np.broadcast_to(score[:,None,None],(len(x),len(names),2)).copy()
    stack,refs=[],[]
    limit=max(1,(20*1024**2)//max(8,8*x.shape[1]))
    def emit():
        if stack:
            patches=np.concatenate(stack)
            ys=predict(patches,np.concatenate([v[0] for v in refs]))
            if not np.isfinite(ys).all():
                raise ValueError('Nonfinite shuffled projection')
            j=0
            for use,col,r in refs:
                result[use,col,r]=ys[j:j+len(use)]
                j+=len(use)
            refs.clear()
            stack.clear()
    pending=0
    for col,(move,flag,_) in enumerate(features(names)):
        donors=full if flag is None else donor(day,asset,seed,x[:,flag]==1.)
        for r,other in enumerate(donors):
            changed=np.flatnonzero(np.any(x[:,move]!=x[other][:,move],axis=1))
            if not len(changed):
                continue
            patch=x[changed].copy()
            patch[:,move]=x[other[changed]][:,move]
            stack.append(patch)
            refs.append((changed,col,r))
            pending+=len(changed)
            if pending>=limit:
                emit()
                pending=0
    emit()
    return result,gap


def paths(n,day,assets,x,names,own,y,score,permuted):
    if permuted.shape!=(len(day),len(names),2):
        raise ValueError('Wrong permutation axes')
    ok=np.isfinite(y)
    out={'ic':np.full((n,len(names)),np.nan)}
    for j,(_,flag,_) in enumerate(features(names)):
        mask=ok if flag is None else ok&(x[:,flag]==1.)
        out['ic'][:,j]=spearman(n,day[mask],x[mask,j],y[mask])
    diff=(np.abs(permuted[ok]-y[ok,None,None])-np.abs(score[ok]-y[ok])[:,None,None])*10000
    out['mae']=byday(n,day[ok],diff.mean(axis=2))
    s=np.column_stack([score,permuted.reshape(len(day),2*len(names))])
    for k,v in payoffs(n,day,assets,own,y,s).items():
        out[k]=mean(v.reshape(n,len(names),2),axis=2)
    return out


@lru_cache(maxsize=6)
def blocks(n,length,reps):
    """Count date occurrences for the repository's exact synchronized block draws."""
    rng=np.random.default_rng(mt.interval.EVALUATION_PROTOCOL['bootstrap_seed'])
    cnt=(n+length-1)//length
    starts=rng.integers(0,n-length+1,size=(reps,cnt))
    def counts(ix):
        rows=np.repeat(np.arange(reps),ix.shape[1])
        return csr_matrix((np.ones(ix.size),(rows,ix.ravel())),shape=(reps,n))
    return counts(starts[:,:-1]),starts[:,-1],n-(cnt-1)*length


def intervals(a,reps=mt.interval.REPLICATES):
    """Envelope of the 5/20/40-session two-sided intervals; gaps remain missing."""
    n,m=a.shape
    q=(1-mt.interval.EVALUATION_PROTOCOL['family_one_sided_confidence'])/(2*m)
    supported=np.isfinite(a).sum(0)
    results=[[] for _ in range(m)]
    clean=np.column_stack([np.nan_to_num(a,nan=0.),np.isfinite(a).astype(float)])
    prefix=np.vstack([np.zeros(2*m),np.cumsum(clean,axis=0)])
    for h in mt.interval.BLOCK_DAYS:
        if n<2*h:
            continue
        counts,last,w=blocks(n,h,reps)
        samples=counts@(prefix[h:]-prefix[:-h] if h==1 else np.vstack(
                 [prefix[h:]-prefix[:-h],np.zeros((h-1,2*m))]))
        samples+=prefix[last+w]-prefix[last]
        val,num=np.hsplit(samples,2)
        draws=np.divide(val,num,out=np.full_like(val,np.nan),where=num>0)
        for j in range(m):
            d=draws[:,j]
            valid=d[np.isfinite(d)]
            if supported[j]>=2*h and len(valid)>=.95*reps:
                results[j].append(np.quantile(valid,[q,1-q]))
    return [([float(min(r[0] for r in z)),float(max(r[1] for r in z))]
             if len(z)==len(mt.interval.BLOCK_DAYS) else [None,None]) for z in results]


def yearly(d,p):
    years=np.array([day[:4] for day in d.days])
    return {y:(mean(p[years==y]),np.isfinite(p[years==y]).sum(axis=0)) for y in sorted(set(years))}


def summarize(d,names,series,*,confidence=True):
    annual={k:yearly(d,series[k]) for k in ('ic','mae','high')}
    bounds={k:intervals(series[k]) for k in annual} if confidence else {}
    out=[]
    for j,(_,_,mode) in enumerate(features(names)):
        row=dict(field=names[j],mode=mode)
        for k,v in series.items():
            z=v[:,j]
            row[k]=mt.average(z)
            row[k+'_days']=int(np.isfinite(z).sum())
            if k in annual:
                row[k+'_years']={str(y):[int(n[j]),finite(m[j])] for y,(m,n) in annual[k].items() if n[j]}
                row[k+'_interval']=bounds[k][j] if k in bounds else [None,None]
        row['affected_days']=int(np.count_nonzero(series['flip'][:,j]>0))
        out.append(row)
    return out

"""Cohort- and side-specific, prior-fold daily selection for size-conditional T4."""
from collections import OrderedDict
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor

from . import t4_v3_features as f,t4_v3_factor as kernel,t4_v3_matrix as matrix,t4_v3 as v
CFG=v.STUDY['extensions']
SIDE=(0,1)
SIZES=(12,16,24,32)
FIXED=tuple(f.columns())
LOCALS=('F7','F8','F9','F10')
WINDOWS=('252','504','756','decay')
LINEAR=(*FIXED,*LOCALS,'ridge10','elastic',*WINDOWS)
TREES=('trees','hist')
PAIRS=(('F12','elastic'),('F12','trees'),('F12','hist'),('elastic','trees'),('elastic','hist'),('trees','hist'))
MIX=tuple(a+'+'+b for a,b in PAIRS)
ARMS=(*LINEAR,*TREES,*MIX)
DAILY=np.array(f.columns()['F11'])
OWNER=np.array(f.OWNERS)
LINK=np.array([f.LINKS[x] for x in OWNER])
LOOKUP={idx:j for j,idx in enumerate(DAILY)}
PAIR=np.asarray([(LOOKUP[x],LOOKUP[y]) for x,y in zip(OWNER,LINK)])
BASE=f.design('F12')
SHIFT=1+f.M
PAIR_FULL=SHIFT+np.column_stack((OWNER,LINK))
def ready(n,days):
    return n>=20 and days>=10

def elastic_input(g,ix):
    x=matrix.select(g,ix,2)
    n=x[0,0]
    mu=x[0,1:]/n
    centered=x[1:,1:]/n-np.outer(mu,mu)
    scale2=np.diag(centered)[:-2]
    flat=scale2<=1e-10*(1.+mu[:-2]**2)
    scale=np.sqrt(np.where(flat,1.,scale2))
    gram=centered[:-2,:-2]/np.outer(scale,scale)
    rhs=centered[:-2,-2:]/scale[:,None]
    gram[flat,:]=0
    gram[:,flat]=0
    rhs[flat]=0
    return (gram+gram.T)*.5,rhs,scale,mu

def optimality(h,r,b,l1):
    diff=h@b-r
    return float(np.max(np.where(b!=0,np.abs(diff+l1*np.sign(b)),np.maximum(0.,np.abs(diff)-l1))))

def solve_elastic(gram,rhs):
    """L1 soft threshold followed by an exact active-face solve. Certify signed KKT conditions."""
    a=CFG['elastic_net']['alpha']
    l1=a*CFG['elastic_net']['l1_ratio']
    h=gram.copy()
    h.flat[::len(h)+1]+=a-l1
    upper=max(np.linalg.norm(h,ord=np.inf),1.)
    step=1./upper
    momentum=(np.sqrt(upper)-np.sqrt(a-l1))/(np.sqrt(upper)+np.sqrt(a-l1))
    output=np.zeros_like(rhs)
    its=[]
    for side in SIDE:
        target=rhs[:,side]
        z=np.zeros_like(target)
        b=z
        for j in range(1,30001):
            trial=z+step*(target-h@z)
            nxt=np.sign(trial)*np.maximum(0.,np.abs(trial)-l1*step)
            if j%25==0 or j==1:
                active=np.flatnonzero(nxt)
                attempt=np.zeros_like(nxt)
                if len(active):
                    attempt[active]=np.linalg.solve(h[np.ix_(active,active)],
                        target[active]-l1*np.sign(nxt[active]))
                if optimality(h,target,attempt,l1)<=1e-9:
                    b=attempt
                    break
                if optimality(h,target,nxt,l1)<=1e-9:
                    b=nxt
                    break
            z=nxt+momentum*(nxt-b)
            b=nxt
        if optimality(h,target,b,l1)>1e-9:
            raise ValueError('Elastic Net did not satisfy the optimality conditions')
        output[:,side]=b
        its.append(j)
    return output,its

def elastic(g,ix):
    gram,rhs,scale,mu=elastic_input(g,ix)
    solution,iterations=solve_elastic(gram,rhs)
    coef=np.zeros((kernel.WIDTH-2,2))
    coef[ix+1]=solution/scale[:,None]
    coef[0]=mu[-2:]-mu[:-2]@coef[ix+1]
    return coef,iterations

def ranks(a):
    # Mid-ranks ensure inactive and tied indicators carry no accidental ordering information.
    from scipy.stats import rankdata
    if a.shape!=(len(OWNER),2) or not np.isfinite(a).all():
        raise ValueError('Invalid inner comparison')
    return (rankdata(a,method='average',axis=0)-1)/(len(OWNER)-1)

def select(hist,prior,days,w,mean,daily):
    lo,g,n,nd=hist.previous
    ix=days>=lo
    if (not prior or prior['end']!=lo or not ready(n,nd) or not ix.any() or
        len(np.unique(days[ix]))<5 or hist.inner[0,0]<=0):
        return None
    if int(round(w[ix].sum()))!=int(round(hist.inner[0,0])):
        raise ValueError('Unpaired inner validation')
    # Only predictions fitted strictly before the last, now-mature inner segment.
    ridge=prior['ridge']
    total=g[0,0]
    moment=g[0,PAIR_FULL]/total
    sigma=np.sqrt(np.maximum(np.diag(g)[PAIR_FULL]/total-moment**2,0))
    def effect(coef):
        return np.sqrt(np.sum((coef[PAIR_FULL]*sigma[:,:,None])**2,axis=1))
    trees=np.array([model.feature_importances_[PAIR].sum(axis=1) for model in prior['trees']]).T
    z=daily[ix]
    u=mean[ix]
    y=u[:,-2:]
    residual=y-(ridge[0]+u[:,:f.M]@ridge[1:SHIFT]+z@ridge[SHIFT:])
    # Keep pairs together and rotate contiguous whole-day blocks; days have already matured.
    split=int(np.searchsorted(days[ix],int(days[ix][0])+5))
    if split==len(z):
        split=int(np.searchsorted(days[ix],int(days[ix][0])+2))
    diff=z[:,np.stack((OWNER,LINK),axis=1)]
    def relative(change):
        shift=(change[:,:,0,None]*ridge[PAIR_FULL[:,0]]+change[:,:,1,None]*ridge[PAIR_FULL[:,1]])
        # Squared-error differences for a constant daily displacement are exact from daily means.
        return np.sum(w[ix,None,None]*shift*(shift-2*residual[:,None,:]),axis=0)
    permutation=relative(np.roll(diff,-split,axis=0)-diff)
    omission=relative(moment-diff)
    items=(effect(ridge),effect(prior['elastic']),trees,permutation,omission)
    now=np.mean([ranks(a) for a in items],axis=0)
    earlier=hist.scores[-5:]
    stability=np.mean(earlier,axis=0) if earlier else now
    final=(now*5+stability)/6
    hist.scores=[*hist.scores[-4:],now]
    # All-zero features can only be used to complete a requested cardinality, never for hidden fitting.
    order=[OWNER[np.lexsort((OWNER,-final[:,side],~(sigma>1e-11).any(axis=1)))] for side in SIDE]
    return dict(orders=order,first=int(lo),end=int(hist.at),dates=int(len(np.unique(days[ix]))),
                score=final,components=items,stability=stability)

def nonlinear(z,y,w):
    # Conditional timing signal decomposes into a minute/size Ridge and a day-only residual.
    # The identical day inputs have exactly their pooled targets and total order weights.
    result=[]
    for side in SIDE:
        methods=[]
        for est in (ExtraTreesRegressor(**CFG['trees'],random_state=CFG['seed'],n_jobs=1),
                    HistGradientBoostingRegressor(**CFG['hist'],random_state=CFG['seed'])):
            est.fit(z,y[:,side],sample_weight=w)
            methods.append(est)
        result.append(tuple(methods))
    return result

def fit(hist,prior):
    n=hist.plans
    nd=hist.sessions
    note=dict(plans=n,dates=nd,rows=int(hist.samples),owner={},support={})
    if not ready(n,nd):
        return None,None,0,note
    ids,days,w,mean,daily=hist.table()
    if len(ids)==0 or days.max()>=hist.at:
        raise ValueError('No released targets')
    selected=select(hist,prior,days,w,mean,daily)
    gram=hist.g
    coef=OrderedDict((view,kernel.linear(gram,f.design(view))) for view in FIXED)
    if selected is not None:
        for key,count in zip(LOCALS,SIZES):
            owners=[order[:count] for order in selected['orders']]
            pair=np.zeros_like(coef['F12'])
            for side in SIDE:
                ix=f.design(key,owners[side])
                single=matrix.select(gram,ix,2)
                sub=np.r_[:len(single)-2,len(single)-2+side]
                model=matrix.fit(single[np.ix_(sub,sub)])[:,0]
                pair[0,side]=model[0]
                pair[ix+1,side]=model[1:]
            coef[key]=pair
            note['owner'][key]=[x.tolist() for x in owners]
        note['inner']=[selected['first'],selected['end'],selected['dates']]
    coef['ridge10']=kernel.linear(gram,BASE,10.)
    coef['elastic'],note['iterations']=elastic(gram,BASE)
    for h,(g,plans,sessions) in hist.windows().items():
        note['support'][str(h)]=[plans,sessions]
        if ready(plans,sessions):
            coef[str(h)]=kernel.linear(g,BASE)
    coef['decay']=kernel.linear(hist.exp,BASE)
    # Two separately fitted timing baselines, no future or contemporaneous validation outcomes.
    intraday=kernel.linear(gram,np.arange(f.M))
    residual=mean[:,-2:]-(intraday[0]+mean[:,:f.M]@intraday[1:SHIFT])
    trees=nonlinear(np.ascontiguousarray(daily[:,DAILY],dtype='f'),residual,w)
    prior=dict(end=hist.at,ridge=coef['F12'],elastic=coef['elastic'],trees=tuple(t[0] for t in trees))
    fits=2*len(coef)+2+4
    model=dict(coef=coef,temporal=intraday,trees=trees,selection=selected,until=hist.at)
    return model,prior,fits,note

def projection(model,daily):
    # Reuse each linear prediction across the six precommitted 50/50 mixtures.
    keys=list(model['coef'])
    a=np.column_stack([*model['coef'].values(),model['temporal']])
    z=np.ascontiguousarray(daily[:,DAILY],dtype='f')
    tree=np.stack([np.stack([m.predict(z) for m in side]) for side in model['trees']],axis=-1)
    return keys,a,tree

def expanded(model,b):
    keys,coef,h=projection(model,b.daily)
    values=kernel.scores(b,coef).reshape(len(b.day),len(f.SIZES),int(b.width.max()),len(keys)+1,2)
    out={k:values[:,:,:,i,:] for i,k in enumerate(keys)}
    for j,k in enumerate(TREES):
        out[k]=values[:,:,:,-1,:]+h[j,:,None,None,:]
    for name,(a,c) in zip(MIX,PAIRS):
        out[name]=.5*(out[a]+out[c])
    return out

def empty(b):
    n=len(b.ids)
    shape=(n,len(f.SIZES),2,len(ARMS))
    baseline=b.schedule[:,:,0]
    if np.any((baseline<0)|(baseline>=b.width[:,None])):
        raise ValueError('Invalid capacity fallback')
    return dict(start=np.broadcast_to(baseline[:,:,None,None],shape).copy(),
         initial=np.full(shape,np.nan,'f'),score=np.full(shape,np.nan,'f'),
         reason=np.zeros(shape,'u1'))

def record(out,k,y,width):
    j=ARMS.index(k)
    if not np.isfinite(y).all():
        raise ValueError('Missing conditional forecast')
    chosen=kernel.decide(y,width)
    out['start'][...,j]=chosen
    out['initial'][...,j]=y[:,:,0]
    out['score'][...,j]=kernel.picked(y,chosen)
    out['reason'][...,j]=np.where(chosen==width[:,None,None]-1,2,1)

def predict(model,b):
    out=empty(b)
    if model is None:
        return out
    if np.any(b.day<model['until']):
        raise ValueError('In-sample predictions forbidden')
    for k,y in expanded(model,b).items():
        record(out,k,y,b.width)
    return out

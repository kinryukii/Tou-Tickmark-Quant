"""Streaming, whole-family inference for the frozen T4 development comparison."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import numpy as np
from . import (storage,t4_v3 as v,t4_wide as w,t4_v3_adjust as adj,
               t4_v3_catalog as catalog,t4_v3_scoring as score,t4_v3_pressure as pressure)
from .layout import safe_child

RULE=score.RULE
BLOCKS=tuple(RULE['blocks'])
PRIMARY=RULE['primary_block']
MINIMUM=adj.B//2
GRADES='SABCDN'
DEFINITION={
    'S':'Point criterion and simultaneous two-sided 95% lower bounds pass all eight coordinates at primary length. Both registered stability checks pass.',
    'A':'Point criterion passes, without all S conditions.',
    'B':'Strictly positive cost savings against both references under both scenarios, below a cost or fill gate.',
    'C':'Strictly positive cost savings in some but not all reference/scenario cells. Descriptive only.',
    'D':'No strictly positive cost savings in the four cost cells.',
    'N':'Not enough matched orders or dates, or a missing coordinate.'}
# The two descriptive middle labels do not change the point gate or the adjusted gate.
def verified(source,name,digest):
    data=safe_child(source,name).read_bytes()
    if sha256(data).hexdigest()!=digest:
        raise ValueError('Changed development panel '+str(source)+' '+name)
    return data

def panels(links,grid,meter):
    for i,link in enumerate(links):
        if i%12==0:
            pressure.headroom(meter,1130)
            w.guard(meter)
        unit,attempt,digest,fit=link
        mode,label,phase=unit
        source=catalog.folder(unit)
        h=json.loads(verified(source,'manifest.json',digest))
        if ((h['cutoff'],h['calendar'],h['classification'],h['cohort'],h['mode'],h.get('family',''),h['fit'])!=
            (w.END,grid,catalog.CLASS,label,mode,phase,fit)):
            raise ValueError('Changed assessment metadata')
        for q in sorted(h['names'],key=int):
            for side in w.SIDES:
                name='orders-'+q+'-'+side+'.npz'
                blob=verified(source,name,h['files'][name])
                with np.load(BytesIO(blob),allow_pickle=False) as z:
                    yield link,h,int(q),side,z

class Maximum:
    def __init__(self):
        self.maxima={length:np.zeros(adj.B) for length in BLOCKS}
        self.count=0
    def consume(self,z):
        for length,m in self.maxima.items():
            a=z['max_'+str(length)]
            if a.shape!=(adj.B,) or np.any(a<0) or np.isinf(a).any():
                raise ValueError('Incompatible aligned draws')
            # Do not use nanmax. A missing common draw is not a zero deviation.
            np.maximum(m,a,out=m)
        self.count+=1
    def finish(self,expected):
        if not expected or self.count!=expected:
            raise ValueError('Whole registered family required')
        return {k:dict(common=int(np.isfinite(m).sum()),critical=adj.critical(m)) for k,m in self.maxima.items()}

def universe(meter):
    links,expected,grid=catalog.catalog(meter,require_all=True,full=False)
    if (len(links)!=sum(expected.values()) or Counter(z[0][0] for z in links)!=expected
        or len(set(x[0] for x in links))!=len(links)):
        raise ValueError('Incorrect registered assessment set')
    return links,grid

def correction(links,grid,meter):
    agg=Maximum()
    for _,_,_,_,z in panels(links,grid,meter):
        agg.consume(z)
    n=len(w.SIDES)*sum(len(w.SHARES) if u[0]=='classic' else len(v.SHARES) for u,*_ in links)
    return agg.finish(n)

def validate(z,k,eligible,dates):
    a={key:z[key] for key in z.files if not key.startswith('max_')}
    years=a['years']
    ends=a['window_end']
    if (not len(years) or years.ndim!=1 or years.dtype.kind not in 'iu' or
        years[0]<int(v.STUDY['exposure'][:4]) or np.any(years[1:]<=years[:-1])
        or years[-1]>=int(w.END[:4]) or ends.ndim!=1 or ends.dtype.kind not in 'iu'
        or np.any(ends<252) or np.any(np.diff(ends)!=63)):
        raise ValueError('Unexpected development window')
    shapes=dict(total=(),flags=(k,len(score.FLAGS)),paired=(k,10),within_suite=(k,10),
        model_only=(k,10),stable_year=(k,3),stable_window=(k,3),annual=(len(years),k,10),
        rolling=(len(ends),k,10),tail=(k,3,2),abs_orders=(k,3,10),abs_days=(k,3,10),
        known_dates=(k,3,10),known=(k,3,10))
    for length in BLOCKS:
        shapes['valid_'+str(length)]=(k,)
        shapes['se_'+str(length)]=(k,8)
    for key,shape in shapes.items():
        if a[key].shape!=shape or a[key].dtype.kind not in 'fiu' or np.isinf(a[key]).any():
            raise ValueError('Invalid panel field '+key)
    flags=a['flags']
    if (int(a['total'])!=eligible or np.any(flags<0) or np.any(flags[:,1:].sum(axis=1)!=eligible)
        or np.any(flags[:,0]+flags[:,-1]!=eligible) or np.any(a['known']>eligible)
        or np.any(a['known_dates']>dates) or np.any(a['known_dates']>a['known'])):
        raise ValueError('Inconsistent order denominator')
    for key in ('paired','model_only','within_suite'):
        x=a[key]
        if (not np.isfinite(x[:,:2]).all() or np.any(x[:,1]>x[:,0]) or np.any(x[:,:2]<0)
            or np.any(x[:,0]>eligible) or np.any(x[:,1]>dates)):
            raise ValueError('Inconsistent paired support')
    if (not np.array_equal(score.recurring(a['annual']),a['stable_year'])
        or not np.array_equal(score.recurring(a['rolling']),a['stable_window'])
        or not np.array_equal(a['annual'][:,:,:2].sum(axis=0),a['paired'][:,:2])):
        raise ValueError('Inconsistent stability evidence')
    return a

def grade(a,limits):
    x=a['paired']
    ok,point=score.point(x)
    positive=x[:,[2,3,6,7]]>0
    grade=np.select([~ok,point,positive.all(axis=1),positive.any(axis=1)],
                    ['N','A','B','C'],default='D')
    stable=(a['stable_year'][:,2]==1)&(a['stable_window'][:,2]==1)
    details={}
    for length in BLOCKS:
        count=a['valid_'+str(length)]
        se=a['se_'+str(length)]
        c=limits[length]['critical']
        if np.any((count<0)|(count>adj.B)) or np.any(se<0):
            raise ValueError('Invalid uncertainty')
        enough=ok&(count>=MINIMUM)&np.isfinite(se).all(axis=1)
        lower=x.copy()
        lower[:,2:]=np.nan
        if c is not None:
            if not (np.isfinite(c) and c>=0 and MINIMUM<=limits[length]['common']<=adj.B):
                raise ValueError('Invalid joint threshold')
            lower[enough,2:]=x[enough,2:]-c*se[enough]
        available,passed=score.point(lower)
        details[length]=dict(lower=lower[:,2:],available=available,passed=passed)
    grade[point&stable&details[PRIMARY]['passed']]='S'
    return grade,details

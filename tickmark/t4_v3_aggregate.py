"""Read only a complete registered development family. Publish bounded, auditable tables."""
from collections import Counter
from contextlib import ExitStack
from io import BytesIO
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from . import (storage,study,t4_v3 as v,t4_wide as w,t4_v3_family as family,
    t4_v3_review as review,t4_v3_scoring as score,t4_v3_catalog as catalog,
    t4_v3_pressure as pressure,t4_v3_diagnostics as diag,t4_v3_data as data)
from .t4_sector import single_writer

SCENARIOS=('base','stress','extreme')
AXES=('orders','dates',*score.paired.COORDS)
FILES=('timing','preapproval','preapproval_annual_10')
CODE=list(dict.fromkeys([*catalog.CODE,'t4_v3_family','t4_v3_aggregate','t4_v3_adjust',
    't4_v3_paired','t4_v3_diagnostics','t4_v3_data','t4_v3_paths','t4_v3_calibration','t4_v3_upper']))

class Table:
    """Collect columns by bounded row group instead of materializing rows of Python objects."""
    def __init__(self,root,name):
        self.path=root/(name+'.parquet')
        self.writer=None
        self.n=self.pending=0
        self.columns=None
    def __enter__(self):
        return self
    def extend(self,cols):
        count=len(next(iter(cols.values())))
        if not count:
            return
        if self.columns is None:
            self.columns={name:[] for name in cols}
        if self.columns.keys()!=cols.keys():
            raise ValueError('Changed table schema')
        for name,x in cols.items():
            a=np.asarray(x)
            if a.shape!=(count,) or a.dtype.kind not in 'ifbuU':
                raise ValueError('Unexpected report field '+name)
            self.columns[name].append(a)
        self.n+=count
        self.pending+=count
        if self.pending>=3072:self.flush()
    def flush(self):
        if not self.pending:
            return
        cols={}
        for name,blocks in self.columns.items():
            a=np.concatenate(blocks)
            blocks.clear()
            if a.dtype.kind=='f':
                if np.isinf(a).any():raise ValueError('Infinite field '+name)
                cols[name]=pa.array(a,mask=np.isnan(a),type=pa.float64())
            elif a.dtype.kind=='U':
                cols[name]=pa.array(a.tolist(),type=pa.string())
            elif a.dtype.kind in 'iu':
                cols[name]=pa.array(a,type=pa.int64())
            else:
                cols[name]=pa.array(a,type=pa.bool_())
        table=pa.table(cols)
        if table.num_rows!=self.pending:
            raise ValueError('Incomplete row group')
        if self.writer is None:
            self.writer=pq.ParquetWriter(self.path,table.schema,compression='zstd',compression_level=2)
        self.writer.write_table(table)
        self.pending=0
    def __exit__(self,kind,value,tb):
        try:
            if kind is None:self.flush()
        finally:
            if self.writer is not None:self.writer.close()
        if kind is None:
            with pq.ParquetFile(self.path) as source:
                if source.metadata.num_rows!=self.n or source.schema_arrow.names!=list(self.columns):
                    raise ValueError('Incomplete parquet table')
                total=sum(b.num_rows for b in source.iter_batches(batch_size=3072,use_threads=False))
                if total!=self.n:
                    raise ValueError('Unreadable report data')

def identity(link,q,s,h,n):
    (mode,label,phase),trial,_,_=link
    fields=dict(cohort=label,mode=mode,phase=phase or mode,shares=q,side=s,
        assessment=trial,forward=h['forward'],eligible=h['eligible'],eligible_dates=h['date_count'])
    return {k:np.repeat(x,n) for k,x in fields.items()}

def expand(cols,prefix,names,values):
    if values.ndim!=2 or values.shape[1]!=len(names):
        raise ValueError('Unexpected report columns')
    for name,a in zip(names,values.T,strict=True):
        key=prefix+name
        if key in cols:raise ValueError('Repeated field '+key)
        cols[key]=a

def timing(link,h,q,s,z,limits,calendar):
    names=h['names'][str(q)]
    k=len(names)
    a=family.validate(z,k,h['eligible'],h['date_count'])
    if (not np.array_equal(a['years'],calendar['years']) or
        len(a['window_end']) and int(a['window_end'][-1])>len(calendar['days'])):
        raise ValueError('Unexpected assessment calendar')
    grades,details=family.grade(a,limits)
    cols=identity(link,q,s,h,k)
    cols.update(method=names,grade=grades)
    expand(cols,'flag.',score.FLAGS,a['flags'])
    for name in ('paired','within_suite','model_only'):
        expand(cols,name+'.',AXES,a[name])
        reliable,passed=score.point(a[name])
        cols[name+'.supported']=reliable
        cols[name+'.point']=passed
    for field in ('stable_year','stable_window'):
        expand(cols,field+'.',('eligible','passed','stable'),a[field])
    for block,x in details.items():
        prefix='block'+str(block)+'.'
        cols[prefix+'draws']=a['valid_'+str(block)]
        cols[prefix+'available']=x['available']
        cols[prefix+'pass']=x['passed']
        for tag,m in [('lower',x['lower']),('se',a['se_'+str(block)])]:
            expand(cols,prefix+tag+'.',score.paired.COORDS,m)
    for j,scenario in enumerate(SCENARIOS):
        for field in ('abs_orders','abs_days','known','known_dates'):
            expand(cols,scenario+'.'+field+'.',review.cost.METRICS,a[field][:,j,:])
        expand(cols,scenario+'.',('p95_cost_bp','worst5_cost_bp'),a['tail'][:,j,:])
    return cols

def plan_names():
    p=review.paths
    names=[]
    for i,(q,parts,dynamic) in enumerate(p.UNIQUE):
        ix=np.flatnonzero(p.ORDER==i)
        if not len(ix) or any(p.PLANS[j][0]!=q for j in ix):
            raise ValueError('Unregistered child plan')
        names.append((q,p.PLANS[ix[0]][1],'|'.join(p.PLANS[j][1] for j in ix),
            '+'.join(str(v) for v in parts),bool(dynamic)))
    return names

def diagnostic_columns(link,h,plan_ids,fields,year=None):
    plans=plan_names()
    dims=(len(plan_ids),len(review.cost.POLICIES),len(SCENARIOS),len(w.SIDES))
    a,b,c,d=[v.ravel() for v in np.indices(dims)]
    chosen=np.asarray(plan_ids)[a]
    cols=identity(link,0,'',h,len(a))
    cols.update(shares=np.asarray([p[0] for p in plans])[chosen],
        layout=np.asarray([p[1] for p in plans])[chosen],
        aliases=np.asarray([p[2] for p in plans])[chosen],
        parts=np.asarray([p[3] for p in plans])[chosen],
        conditional=np.asarray([p[4] for p in plans])[chosen],
        policy=np.asarray(review.cost.POLICIES)[b],scenario=np.asarray(SCENARIOS)[c],
        side=np.asarray(w.SIDES)[d])
    if year is not None:
        cols['year']=np.repeat(year[0],len(a))
        cols['year_eligible']=np.repeat(year[1],len(a))
    for prefix,values in fields.items():
        names=review.cal.NAMES[:30]+review.cal.NAMES[60:61]+review.cal.NAMES[62:64] if prefix=='support' else diag.NAMES
        if values.shape!=(*dims,len(names)):
            raise ValueError('Unexpected forecast dimensions '+prefix)
        expand(cols,prefix+'.',names,values.reshape(-1,len(names)))
    return cols

def forecasts(link,h,annual,main,calendar):
    unit=link[0]
    body=family.verified(catalog.folder(unit),'forecast.npz',h['files']['forecast.npz'])
    with np.load(BytesIO(body),allow_pickle=False) as z:
        diagnostic(link,h,z,annual,main,calendar)

def diagnostic(link,h,z,annual,main,calendar):
    x=z['raw']
    years=z['years']
    primary=np.flatnonzero(review.paths.PARENTS==v.STUDY['primary'])
    days=z['days']
    rows=z['yearly_rows']
    nplans=len(review.paths.UNIQUE)
    if (x.shape!=(*diag.TERMS,review.cal.M) or tuple(z['terms'])!=tuple(diag.NAMES)
        or tuple(z['counts'])!=tuple(review.cal.NAMES) or not np.array_equal(primary,z['primary'])
        or int(rows.sum())!=h['eligible'] or np.any(rows<0) or np.any(days<0)
        or np.any(days>h['date_count']) or not np.isin(years,calendar['years']).all()
        or np.any(years[1:]<=years[:-1]) or not np.array_equal(diag.summarize(x),z['order_means'],equal_nan=True)):
        raise ValueError('Invalid forecast diagnostics')
    support=np.concatenate([x[...,:30],x[...,60:61],x[...,62:64]],axis=-1)
    main.extend(diagnostic_columns(link,h,np.arange(nplans),dict(support=support,days=days,
        date=z['date_means'],order=z['order_means'])))
    for y,n,u,t in zip(years,rows,z['yearly_10'],z['yearly_days_10'],strict=True):
        if np.any(t<0) or np.any(t>n):raise ValueError('Inconsistent annual forecast support')
        annual.extend(diagnostic_columns(link,h,primary,dict(date=u,days=t),year=(int(y),int(n))))

def size_checks(links):
    schemes=catalog.registered_names(v.plan())
    count=0
    for (mode,_,phase),*rest in links:
        names=schemes[mode,phase]
        count+=len(w.SIDES)*sum(len(arms) for arms in names.values())
    diagnostic=sum(u[0]=='batch' for u,*_ in links)*int(np.prod(diag.TERMS))
    return count,diagnostic

def build(where,trial,links,grid,meter):
    # The complete set was certified before opening any economic array.
    limits=family.correction(links,grid,meter)
    dates=list(data.Market().days)
    years=np.unique([int(k[:4]) for k in dates])
    if not dates or dates[-1]>=w.END or years[0]<int(v.STUDY['exposure'][:4]):
        raise ValueError('Unexpected calendar')
    calendar=dict(days=dates,years=years)
    result=Counter()
    seen=set()
    forecasts_done=set()
    with ExitStack() as resources:
        book,main,annual=[resources.enter_context(Table(where,name)) for name in FILES]
        for link,h,q,side,z in family.panels(links,grid,meter):
            unit=link[0]
            key=unit,q,side
            if key in seen:raise ValueError('Repeated panel')
            seen.add(key)
            if unit[0]=='batch' and unit not in forecasts_done:
                forecasts(link,h,annual,main,calendar)
                forecasts_done.add(unit)
            cols=timing(link,h,q,side,z,limits,calendar)
            result.update(cols['grade'].tolist())
            book.extend(cols)
    n,m=size_checks(links)
    if (book.n!=n or main.n!=m or sum(result.values())!=n or not annual.n
        or len(forecasts_done)!=sum(u[0]=='batch' for u,*_ in links)):
        raise ValueError('Incomplete registered comparison')
    # Re-read identities after streaming. Disk bundles are immutable and addressed by digest.
    if family.universe(meter)!=(links,grid):
        raise ValueError('Assessment set changed during reduction')
    storage.write(where/'calendar.json',dates)
    storage.write(where/'receipts.json',links)
    w.seal(where,trial.key,classification=trial.classification,plan=storage.digest(v.plan()),
        links=storage.digest(links),grid=grid,units=len(links),panels=len(seen),grades=dict(result),
        limits={str(i):z for i,z in limits.items()},definitions=family.DEFINITION,fields=score.SCOPE,
        counts={key:t.n for key,t in zip(FILES,(book,main,annual),strict=True)},scenarios=SCENARIOS,
        sources='Use receipts.json for the exact input including the annual and rolling tables. Window_end is the exclusive index into calendar.json.',
        plans=plan_names(),exposed=True,formal_test=False,account=False)

def register(links,grid):
    spec=v.register('Complete development comparison for registered T4 V3 methods only',CODE,
        inputs=storage.digest(links),calendar=grid,gate=score.RULE,interpretation=family.DEFINITION,
        adjustment=score.INFERENCE,stability=score.STABILITY,denominators=score.SCOPE,
        focus=v.STUDY['primary'],evaluations='Ten shares primary. All sizes, both sides, both references. Full universe, no economic selection, formal test or account.')
    spec.update(fit_identity=spec['protocol']['inputs'],protocol_id=storage.digest(spec['protocol']))
    return spec

def run():
    meter=v.JobMeter()
    pressure.headroom(meter,1550)
    # Start only when all assessments exist. Checking this opens receipts and manifests only.
    with single_writer(v.path('training','locks','joint-development-comparison')):
        links,grid=family.universe(meter)
        spec=register(links,grid)
        with study.track(w.scope(),'evaluation',spec,weight=.5) as trial:
            if trial.classification!=catalog.CLASS:
                raise ValueError('Unexpected classification')
            target=v.path('results','assessment','joint',trial.key)
            storage.publish(target,lambda where:build(where,trial,links,grid,meter))
            proof=w.verify(target,trial.key)
            if (proof.get('formal_test') is not False or proof.get('account') is not False or
                proof['grid']!=grid or proof['links']!=storage.digest(links)
                or proof['classification']!=catalog.CLASS or proof['plan']!=spec['plan']
                or proof['units']!=len(links) or set(proof['files'])!={'calendar.json','receipts.json',*(s+'.parquet' for s in FILES)}
                or tuple(proof['counts'][s] for s in FILES[:2])!=size_checks(links)):
                raise ValueError('Wrong comparison bundle')
            trial.result=dict(attempt=trial.attempt,key=trial.key,inputs=proof['links'],units=proof['units'],
              panels=proof['panels'],counts=proof['counts'],new_fits=0,digest=storage.file_hash(target/'manifest.json'))
            w.emit('whole_development_evidence',**trial.result)
            return target

if __name__=='__main__':
    run()

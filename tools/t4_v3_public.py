"""Historical minute inputs for the two specific T4 market-relative controls, using the existing pinned provider."""
import gc
import pyarrow as pa
import pyarrow.compute as pc
from tickmark import t4_v3 as v,t4_wide as w,t4_v3_pressure as pressure,study,storage
from tickmark.layout import safe_child
from tickmark.t4_sector import single_writer
from tools import t3_fund_minutes as archive

SYMBOLS=('SPY','QQQ')
PRODUCT='market-proxies-open30-v3'
def recipes():
    source=archive.original(w.LAYOUT)
    if not source.endswith('/X/XLK.parquet') or archive.li.END!=w.END:
        raise ValueError('Different public release')
    urls={s:archive.checked_url(source.replace('/X/XLK.parquet','/'+s[0]+'/'+s+'.parquet')) for s in SYMBOLS}
    spec=v.register('supply two historical market controls only',runner=storage.file_hash(__file__),
          provider=storage.file_hash(archive.__file__),urls=urls,symbols=SYMBOLS,earliest=archive.EARLY,
          purpose='Complete physical groups strictly prior to cutoff only, one symbol and one source, no overnight join, historical revision risk. No outcome or target.')
    return urls,spec
def destination(spec,symbol):
    if symbol not in SYMBOLS:
        raise ValueError('Unknown market control')
    return w.LAYOUT.delivery_path(safe_child(v.ROOT,PRODUCT,storage.digest(spec),symbol))
def fetch(symbol,url,folder,meter):
    remote=archive.Remote(url)
    chunks=[]
    try:
        for i,(first,last) in remote.admit.items():
            if not first<=last<w.END:
                raise ValueError('Forbidden group')
            pressure.headroom(meter,1350)
            cols=[remote.time,remote.ticker,'open','close','volume']
            chunk=remote.scan(i,cols)
            ts=pc.cast(chunk[remote.time],pa.timestamp('us',tz='UTC'))
            day=pc.strftime(ts,format='%Y-%m-%d')
            if pc.min(day).as_py()<first or pc.max(day).as_py()>last:
                raise ValueError('Incorrect UTC interval')
            asset=pc.cast(chunk[remote.ticker],pa.string())
            if pc.unique(asset).to_pylist()!=[symbol]:
                raise ValueError('Unexpected ticker')
            # T4's two market controls have their own authorized scope, separate from sector constituents.
            norm=pa.table(dict(ts=ts,session=day,asset=asset,**{k:pc.cast(chunk[k],pa.float64()) for k in cols[-3:]}))
            chunks.append(norm.filter(pc.greater_equal(day,archive.EARLY)))
            w.guard(meter)
        if not chunks or not sum(map(len,chunks)):
            return False
        archive.persist(folder,symbol,url,pa.concat_tables(chunks),remote.proof(),'syncster')
        return True
    finally:
        remote.session.close()
def main():
    urls,spec=recipes()
    meter=v.JobMeter()
    results={}
    with study.track(w.scope(),'fit',spec) as t,single_writer(v.path('training','locks','public-inputs')):
        w.emit('market_inputs',trial=t.attempt)
        added=0
        for symbol,url in urls.items():
            f=destination(spec,symbol)
            if not f.is_dir():
                try:
                    if not fetch(symbol,url,f,meter):
                        results[symbol]='no admissible physical input'
                        continue
                    added+=storage.tree_bytes(f)
                except OSError as e:
                    results[symbol]=type(e).__name__
                    w.emit('market_unavailable',symbol=symbol,reason=type(e).__name__,status=str(e).split('?')[0][:110])
                    continue
            proof=archive.verify(f)
            if proof['symbol']!=symbol or proof['url']!=url or proof['first']<archive.EARLY:
                raise ValueError('Invalid receipt')
            results[symbol]={k:proof[k] for k in ('first','last','rows','sha256')}
            gc.collect()
        result=dict(attempt=t.attempt,key=storage.digest(spec),controls=results,new_fits=0,new_bytes=added,resources=w.guard(meter))
        t.result=result
        storage.atomic_write(v.path('training','progress','reference-'+str(t.attempt)+'.json'),result)
        w.emit('market_receipt',**result)
if __name__=='__main__':
    main()

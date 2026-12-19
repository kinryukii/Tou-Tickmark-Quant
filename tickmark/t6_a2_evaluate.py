"""Score frozen development forecasts only after all eligible weights are registered."""
import argparse
import numpy as np
from threadpoolctl import threadpool_limits

from . import storage, study, t6_a2_engine as eng, t6_a2_metrics as stats, t6_a2_verify as verify
from .t6_a2_plan import SCOPE, PROTOCOL, END, code, check, seal, require, keyed
from .resources import JobMeter


def coverage(p):
    years=np.array([s[:4] for s in p.days])
    output={}
    for yr in ["all"]+sorted(set(years.tolist())):
        active=years==yr if yr!="all" else np.ones(len(years),bool)
        keep=active[p.d]
        daily=np.bincount(p.d,minlength=len(years))[active]
        one=keep&np.isfinite(p.gap)
        five=keep&np.isfinite(p.y)
        output[yr]=dict(sessions=len(daily),usable=int((daily>0).sum()),
                        more_than_50=int((daily>50).sum()),mean=float(daily.mean()),
                        median=float(np.median(daily)),maximum=int(daily.max()),
                        signal_rows=int(keep.sum()),signal_names=len(np.unique(p.a[keep])),
                        one_rows=int(one.sum()),one_names=len(np.unique(p.a[one])),
                        five_rows=int(five.sum()),five_names=len(np.unique(p.a[five])),
                        five_shock_windows=int((p.event[five]==1).sum()))
    return output


def evaluate(run):
    meter=JobMeter()
    out,forecast,spec,freeze,manifest=verify.load_run(run)
    ids=dict(run=run,weights=storage.digest(manifest["units"]),freeze=manifest["freeze"])
    protocol=dict(fit_identity=ids,protocol_id=storage.digest(PROTOCOL),metrics=stats.RULE,
                  code=code("t6_a2_metrics","t6_a2_verify","t6_a2_evaluate"))
    key=storage.digest(protocol)
    path=keyed("results","evaluation",key)
    with study.track(SCOPE,"evaluation",protocol) as trial:
        def build(tmp):
            p=eng.Panel(spec["panel"])
            pred,receipt=verify.verify(run,manifest,freeze,p,out,forecast)
            print("reproduced",receipt["counts"],"max_gap",receipt["max_duality_gap"],flush=True)
            shock=verify.shocks(p,pred["row"])
            scores=stats.analyze(p,pred,shock,freeze)
            require(scores["rows"]==receipt["counts"]["outer_replayed_rows"],"Missing forecasts")
            summary=dict(run=run,study=trial.key,protocol=protocol,panel=p.key,identity=key,cutoff=END,
                         verification=receipt,metrics=scores,metadata=dict(coverage=p.index["coverage"],
                         source_revisions=p.index["sources_changed"],reasons=p.index["reasons"],
                         empirical=p.index["empirical"],eligible=p.index["universe"],
                         availability=coverage(p),first=p.days[0],last=p.days[-1],sector_coverage=int((p.sector!=0).sum()),
                         decision_dates=len(p.days),quarters=len(set(p.index["rosters"]))),
                         bytes=dict(training=storage.tree_bytes(out),predictions=storage.tree_bytes(forecast),
                                    projection=storage.tree_bytes(keyed("results","panel",p.key))))
            storage.write(tmp/"evaluation.json",summary)
            seal(tmp,dict(key=key,run=run,resources=meter.snapshot()))
        fresh=storage.publish(path,build)
        seal_r=check(path,key=key,run=run)
        trial.result=dict(key=key,digest=seal_r["digest"],fresh=fresh)
    print("evaluation",key,"new",fresh,"meter",meter.snapshot(),flush=True)
    return key


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    with threadpool_limits(limits=1):
        evaluate(parser.parse_args().run)


if __name__=="__main__":
    main()

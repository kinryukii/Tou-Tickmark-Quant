"""Full exact KRR using the original median-distance, date-weighted Cholesky solver."""
from . import (t3_joint_models as joint,t3_long_inputs as li,t3_long_targets as target)

NAME='kernel'
SPEC=dict(target='T3',design=li.NAME+'-'+NAME,cutoff_exclusive=li.END,variables=target.CHOICE,
          parameters=joint.PARAMS,options=joint.OPTIONS['krr'],model='krr',
          comparison='both original penalties, no ex-post choice; uncalibrated class scores')
DEPENDENCIES=(__file__,joint.__file__,*target.DEPS)
HEAVY=True
include=target.include
ARMS={alpha:'krr'+str(i) for i,alpha in enumerate(joint.OPTIONS['krr'])}


def fit(g,start,origin,test,terminal):
    d=target.prepare(g,start,origin,test)
    result=target.Block(d,target.prefix_units(ARMS.values(),target.RAW))
    if len(d.ids):
        trained=joint.fit_candidates('krr',d.x,d.y,d.asset,d.day)
        for alpha,model in trained.items():
            key=ARMS[alpha]
            d.stats[key]=model.audit
            result.moments(key,joint.predict(model,d.z,d.names_test))
            result.model[key]=model
            result.fits+=1
    return result.result()

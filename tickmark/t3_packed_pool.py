"""Prepare both T3 probability pools by head, without per-security nested dictionaries."""
import numpy as np

from . import t3_long_blend as blend,t3_packed_calibration as compact


def past(g,banks,option):
    five=blend.five
    members=[banks[blend.MODELS[option][k]] for k in five.FAMILIES]
    use=g.fit&g.trade
    data=[]
    for head in five.HEADS:
        rel=head=='relative'
        clock=g.mature if rel else g.own_mature
        target=g.y if rel else g.own
        values=np.stack([v[head] for v in members],axis=1)
        ok=use&np.isfinite(target)&np.isfinite(values.reshape(len(use),-1)).all(axis=1) if len(use) else use
        idx=np.flatnonzero(ok)
        if not len(idx):
            continue
        y=target[idx]
        if head=='probability':
            y=np.eye(3)[five.classify(y)]
        elif not rel:
            y=np.maximum(y if head=='up' else -y,0.)
        # The simplex learner only uses equality and ordering of date identifiers.
        # Keep its original objective, minimum date count, target masking and solver.
        records=list(zip(clock[idx],g.day[idx],values[idx],y,strict=True))
        data.append((int(idx[0]),head,records))
    result=five._Past()
    for _,head,records in sorted(data,key=lambda v:v[0]):
        result.fusion[head]=records
    return result


class Pool(compact.Inputs,blend.Pool):
    def attach(self,g):
        g.banks=blend.layers(lambda name,cols:self.layer(g,name,cols))
        g.pasts=[past(g,g.banks,j) for j in range(len(blend.MODELS))]

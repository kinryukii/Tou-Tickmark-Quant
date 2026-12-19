"""Bind optimized execution only to the three still-unstarted probability studies."""
from . import (t3_continuous_models as models,t3_fold_projection as columns,
               t3_packed_calibration as calibration,t3_packed_pool as pool,t3_indexed_fusion as fusion)

KERNELS={
    'joint-calibration':(calibration.Calibration,calibration),
    'joint-pool':(pool.Pool,pool),
    'technology-fusion':(fusion.Fusion,fusion),
}


class Catalog(models.Catalog):
    def method(self,name):
        base=super().method(name)
        if name not in KERNELS:
            return base
        adapt,source=KERNELS[name]
        m=adapt(base)
        # Preserve the existing study rules, labels and upstream identity chain. Only the
        # three new fits carry these execution hashes, including the shared Inputs class.
        deps=dict.fromkeys((*m.DEPENDENCIES,__file__,columns.__file__,calibration.__file__,source.__file__))
        m.DEPENDENCIES=tuple(deps)
        m.SPEC=dict(base.SPEC,execution=dict(reader=columns.__name__,kernel=source.__name__,
                 protocol='same estimators, full fold calendar, all candidates and failure states'))
        return m


def train(layout,b,ek,*,verify=False):
    if tuple(KERNELS)!=models.PROBABILITY:
        raise ValueError('Unexpected probability study range or dependencies')
    cat=Catalog(layout,b,ek)
    for name in models.PROBABILITY:
        models.core.execute(layout,b,ek,cat.method(name),ready=cat.ready,verify=verify)

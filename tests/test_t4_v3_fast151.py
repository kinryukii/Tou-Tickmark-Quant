import unittest
import numpy as np
from threadpoolctl import threadpool_limits
from tickmark import t4_v3_fast151 as opt,t4_v3_fast21 as weighted

class ContextTrees(unittest.TestCase):
    def test_views_endpoints_missing_and_restore(self):
        H=opt.numeric.H
        old=H._predict_iterations
        rng=np.random.default_rng(151)
        data=rng.standard_normal((2048,60)).astype('f')
        y=data[:,12]+rng.normal(size=len(data))
        weights=rng.uniform(.02,1,len(data))
        with threadpool_limits(limits=1),weighted.enable('context'):
            for width in (26,34,42,52,60):
                cols=rng.permutation(60)[:width]
                tree=H(max_iter=8,max_leaf_nodes=9,early_stopping=False,random_state=52).fit(data[:,cols],y,sample_weight=weights)
                values=rng.standard_normal((opt.CHUNK*2+13,60))
                values[0,cols[3]]=np.nan
                root=tree._predictors[0][0].nodes[0]
                a=cols[root['feature_idx']]
                v=root['num_threshold']
                values[opt.CHUNK:opt.CHUNK+3,a]=v,np.nextafter(v,-np.inf),np.nextafter(v,np.inf)
                expected=opt.family.apply(tree,values,cols).tobytes()
                with opt.temporary(opt.family,'predict',opt.family.apply),opt.enable('context') as cnt:
                    actual=opt.family.predict(tree,values,cols)
                    self.assertEqual(actual.tobytes(),expected)
                    self.assertEqual(cnt['rows'],opt.CHUNK)
                    self.assertEqual(cnt['fallback'],2)
                    self.assertIs(old,H._predict_iterations)
        self.assertIs(old,H._predict_iterations)

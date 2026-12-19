"""No market observations. T4 independent clocks, sibling quantities, order labels and refit invariants."""
import unittest
import numpy as np
from tickmark import t4_v3_batch as batch,t4_v3_labels as labels,t4_v3_matrix as matrix,t4_v3_project as proj
from tickmark import t4_v3 as v,t4_v3_data as data,t4_intraday_data as parent
from tools import t4_v3_daily as daily

class TestV3(unittest.TestCase):
    def quotes(self):
        x=np.ones((6,390,5))
        x[:,:,:4]=np.linspace(71,72,390)[None,:,None]
        x[:,:,4]=300
        x[1,31:34]=np.nan
        x[2,30:35,4]=0
        x[3,210:]=np.nan
        x[4,-1]=np.nan
        x[5,30,4]=100000
        x[5,31]=np.nan
        return x,np.array([355,355,355,175,355,355])

    def test_paths(self):
        raw,width=self.quotes()
        out=labels.paths(raw,width,v.SHARES)
        np.testing.assert_array_equal(out,labels.paths(raw,width,v.SHARES,shared=False))
        for i in range(len(raw)):
            times=['2020-01-06T14:30:00+00:00','2020-01-06T'+('18' if i==3 else '21')+':00:00+00:00']
            orig=labels.original(raw[i],'2020-01-06','SYN',times,v.SHARES)
            np.testing.assert_array_equal(out[i],orig)
        self.assertLess(out[1,3,0,0,0,1],0)
        self.assertEqual(out[2,3,0,0,0,1],0)
        self.assertEqual(out[5,3,0,0,0,1],1)
        self.assertTrue(np.isnan(out[4,3,0,0,0,0]))

    def test_parent(self):
        raw,width=self.quotes()
        ref,last=labels.feeds.marks(raw,width)
        x=labels.paths(raw,width,[10])
        for mode in batch.NAMES:
            for z in range(3):
                seen=[]
                def trace(k,idx,release,q,state,start):
                    seen.append(k)
                    if k:
                        self.assertTrue(np.all(release>=state[:,7]+batch.SCENARIOS[z][0]+6))
                a=batch.simulate(raw,width,10,mode,z,trace=trace)
                self.assertTrue((a[:,0]<=10e6).all())
                np.testing.assert_array_equal(a,batch.simulate(raw,width,10,mode,z,incremental=False))
                for side in (0,1):
                    values=batch.metrics(a,10,ref,last,side,z)
                    if mode=='single' and z<2:
                        np.testing.assert_allclose(values[:,0],x[:,0,side,z,0,0],equal_nan=True,atol=1e-9)
        with self.assertRaises(ValueError):
            batch.simulate(raw,width,10,'thirds',0,choose=lambda i,start,*rest:start-1)

    def test_schedule(self):
        x=np.full((5,355),np.nan)
        x[1:]=np.random.default_rng(23).integers(0,1000,(4,355))
        idx=np.zeros((2,20),'i4')
        idx[:,:4]=np.arange(1,5)
        hist,sch=proj.history(x,idx,(10,1000),np.array([355,175]))
        for j,q in enumerate([10,1000]):
            fill=np.minimum(x[1:]*.01,q).mean(axis=0)/q
            for i,n in enumerate([355,175]):
                np.testing.assert_array_equal(sch[i,j,:n],parent._schedule((np.minimum(x[1:]*.01,q)/q).mean(axis=0)[:n]))
                np.testing.assert_allclose(hist[i,j,:n,0],fill[:n],rtol=1e-6)
        self.assertEqual(matrix.capacity(1,32768),0)
        with self.assertRaises(ValueError):
            data.Market.table(type('Dummy',(),{'months':()})(),'2026-01','minutes')

    def test_future(self):
        x=np.ones((150,6))
        x[:,0]=x[:,1]=np.arange(150)+10
        x[:,2]=np.arange(150)+10
        x[:,5]=2
        d=np.arange(150)
        one=daily.derive(x,d,None,d[125:131])
        x[130:,:3]*=2
        two=daily.derive(x,d,None,d[125:131])
        for a,b in zip(one,two):
            np.testing.assert_array_equal(a,b)
        self.assertEqual(one[0].shape,(6,32))
        self.assertEqual(len(daily.EXTRA),27)

    def test_moments(self):
        x=np.random.default_rng(413).normal(size=(200,9))
        y=x[:,4]*3
        w=np.ones(len(x))
        views=[np.arange(9),np.array([1,2,4])]
        for a,b in zip(matrix.nested(x,y,w,views),matrix.nested(x,y,w,views,reuse=False)):
            np.testing.assert_allclose(matrix.fit(a),matrix.fit(b),atol=1e-11)

    def test_resume_bounds(self):
        import sqlite3
        from types import SimpleNamespace
        from tickmark import t4_v3_moments as packed
        from tickmark import t4_tech_stock as stocks
        from contextlib import closing
        rng=np.random.default_rng(82)
        symbols=['a','b','c']
        table={s:[stocks.blank(),stocks.blank()] for s in symbols}
        for pair in table.values():
            for side in pair:
                for state in side.values():
                    x=rng.normal(size=(220,len(state['gram'])))
                    state['gram']=x.T@x
                    state['days']=12
        with closing(sqlite3.connect(':memory:')) as db:
            chain=SimpleNamespace(db=db,items=[dict(previous=None)],key='id',last='first')
            j=packed.Journal(chain)
            j.save(table,1,table)
            chain.items.append(dict(previous='first'))
            chain.last='second'
            self.assertEqual(j.head(),1)
            table['b'][1]['matched']['gram'][0,2]=.0002
            j.save(table,2,['b'])
            self.assertEqual(j.head(),2)
            read=j.load()
            for name in symbols:
                for i in (0,1):
                    for k in ('matched','unrestricted'):
                        a,b=table[name][i][k],read[name][i][k]
                        self.assertEqual(a['gram'].tobytes(),b['gram'].tobytes())
                        self.assertEqual(a['days'],b['days'])
            chain.last='different'
            with self.assertRaises(ValueError):
                j.head()

    def test_later(self):
        from tickmark import t4_v3_fast10 as fast
        rng=np.random.default_rng(83)
        for mask in ([True,False,True,False],[True,True]):
            own=np.array(mask)
            n=8231
            later=rng.normal(size=(n,len(mask),2))
            now=rng.normal(size=(n,2))
            now[::70]=np.nan
            capacity=rng.normal(size=(n,2))
            select=np.arange(n)[1::2]
            expected=later[select]
            expected[:,~own,:]=capacity[select,None,:]
            expected=(expected-now[select,None,:])*np.array([1,-1])
            y=fast.differences(later[:,own],select,own,capacity[select],now[select])
            self.assertEqual(y.tobytes(),expected.tobytes())

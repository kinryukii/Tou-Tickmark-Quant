"""Bind existing T3 specialist and second-stage estimators to reconciled sector fold receipts."""
from . import (storage,t3_long_compare as paired,t3_continuous_fit as core,t3_continuous_anchor as anchor,
               t3_continuous_context as context,t3_long_special as tech,t3_long_risk as risk,
               t3_long_sector_heads as industry,t3_long_rounds as rounds,t3_long_iterations as retry,
               t3_long_downside as downside,t3_long_offsets as offset,t3_long_blend as blend,
               t3_long_read as read,t3_long_anchors as benchmark)

INDUSTRIES={'communication-S01':'XLC','financial-S02':'XLF','health-H01-H02':'XLV','consumer-two-part':'XLY'}
ACTIONS={'industrial-I01-I03':'XLI','consumer-C01-C04':'XLY'}
FIRST=('technology-13','technology-risk',*INDUSTRIES.keys(),'rounds-tech')
SECOND=(*ACTIONS.keys(),'rounds-health','iterations')
PROBABILITY=('joint-calibration','joint-pool','technology-fusion')
OUTCOMES=('calibration','downside','own-offset')
METHODS=(*FIRST,*SECOND,*PROBABILITY,*OUTCOMES)


def ids(links):
    return {tag:[row[0],storage.digest(row[2])] for tag,row in links.items()}


class Catalog:
    """Reuse immutable method specifications, replacing only the bound feature and OOF identities."""
    def __init__(self,layout,b,ek):
        self.args=layout,b,ek
        self.ready=core.market.panels(*self.args)
        self.d=benchmark.Windows(self.ready[1])
        self._refs={}
        self._inputs={}

    def evidence(self,kind):
        if kind not in self._inputs:
            self._inputs[kind]=context.verified(*self.args,kind)
        return self._inputs[kind]

    def source(self,name):
        if name not in self._refs:
            mod=self.method(name)
            key,_,roots,_=core.design(*self.args,mod,ready=self.ready)
            self._refs[name]=paired.source(key,roots)
        return self._refs[name]

    def group(self,name,s):
        k,r,m=self.source(name)
        digest=m['groups'][s]['manifest']
        read.checked_group(r,k,s,expected=digest)
        return k,r,digest

    def specialist(self,name):
        if name in INDUSTRIES:
            m=industry.Basic(*self.args,INDUSTRIES[name])
        elif name=='technology-13':
            m=tech.Technology(*self.args)
        elif name=='technology-risk':
            m=risk.Risk(*self.args)
        elif name=='rounds-tech':
            m=rounds.Technology(*self.args)
            m.path,scale=self.evidence('scales')
            m.SPEC['dependencies']=[scale['id'],scale['sha256']]
        elif name=='rounds-health':
            m=rounds.Health(*self.args)
            m.parents=self.group('structure','XLV')
            m.SPEC['dependencies']=[m.parents[0],m.parents[2]]
        elif name in ACTIONS:
            s=ACTIONS[name]
            m=industry.Actions(*self.args,s)
            k,r,doc=self.source('controls')
            links={'controls':(k,r,storage.digest(doc))}
            if s=='XLI':
                links['nominees']=self.group('ranking',s)
            else:
                links['previous']=self.group('consumer-two-part',s)
                links['tails']=self.group('distribution',s)
            if links.keys()!=m.refs.keys():
                raise ValueError('Unregistered industry inputs')
            m.refs=links
            m.SPEC['dependencies']={k:[a,h] for k,(a,_,h) in links.items()}
        elif name=='technology-fusion':
            m=blend.Fusion(*self.args)
            m.inputs={tag:self.group(wave,'XLK') for tag,wave in
                     [('structure','structure'),('kernel','kernel'),('distribution','distribution'),
                      ('calibration','joint-calibration')]}
            m.SPEC['dependencies']={**{k:[v[0],v[2]] for k,v in m.inputs.items()},
                        'adjusted_xlk':m.SPEC['dependencies']['adjusted_xlk']}
        else:
            raise ValueError('No such specialist')
        if m.context is not None:
            m.context,proof=self.evidence('mechanisms')
            m.SPEC['context']=storage.digest(proof)
            if proof['panels']!=self.ready[1]['id']:
                raise ValueError('Unverified sector feature extension')
        m.d=self.d
        return m

    def combination(self,name):
        if name=='calibration':
            return anchor.Calibration(*self.args)
        if name=='iterations':
            m=retry.More(*self.args)
            m.inputs={'mlp':self.source('ranking'),'logistic':self.source('structure')}
            m.SPEC['prior']={k:dict(fit=v[0],manifest=storage.digest(v[2])) for k,v in m.inputs.items()}
            return m
        if name=='downside':
            m=downside.Downside(*self.args,'sector')
            m.path,scale=self.evidence('scales')
            m.SPEC['volatility']=storage.digest(scale)
            links={'base':self.source('controls'),'two':self.source('calibration')}
        elif name=='own-offset':
            m=offset.Offset(*self.args,'sector')
            links={'direct':self.source('structure'),'two':self.source('calibration')}
            m.SPEC['source']=ids(links)['two']
            # The pooled offset reads only the unchanged identity, own target, day and maturity
            # from the other sectors. The new upstream predictions are joined on all clocks.
            m.SPEC['stock_invariants']=self.ready[1]['source']['proofs']
        elif name in ('joint-calibration','joint-pool'):
            cls=blend.Calibrate if name=='joint-calibration' else blend.Pool
            m=cls(*self.args,'sector')
            links={k:self.source(k) for k in ('structure','kernel')}
            if name=='joint-pool':
                links.update(distribution=self.source('distribution'),calibration=self.source('joint-calibration'))
        else:
            raise ValueError('Unknown continuous combination')
        if links.keys()!=m.links.keys():
            raise ValueError('Unexpected T3 dependency set')
        m.d=self.d
        m.links=links
        m.SPEC['upstream']=ids(links)
        return m

    def method(self,name):
        if name in core.CORE:
            return core.CORE[name]
        if name not in METHODS:
            raise ValueError('Unknown T3 model')
        m=(self.specialist(name) if name in (*FIRST,*ACTIONS.keys(),'rounds-health','technology-fusion')
           else self.combination(name))
        if (m.NAME!=name or hasattr(m,'d') and m.d.clocks!=self.d.clocks):
            raise ValueError('Wrong adapted T3 method or clock')
        m.DEPENDENCIES=(*m.DEPENDENCIES,__file__,context.__file__,anchor.__file__)
        return m


def run(layout,b,ek,names,*,verify=False):
    if not names or not set(names)<=set(METHODS) or len(set(names))!=len(names):
        raise ValueError('Unexpected T3 method range')
    cat=Catalog(layout,b,ek)
    for name in names:
        core.execute(layout,b,ek,cat.method(name),ready=cat.ready,verify=verify)

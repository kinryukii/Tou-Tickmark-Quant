"""Registered D01-D04 technology risk replays, independent of F01-F04 and earlier scores."""
from collections import Counter

from . import (methods,t3_long_special as special,t3_long_sector_heads as sector,
               t3_long_inputs as li,t3_next_risk_fusion as risk,t3_deep as deep,t3_long_targets as heads)


class Risk(special.Unit):
    def __init__(self,layout,b,ek):
        rules=dict(original=risk.PARAMS,specs=risk.SPECS[:4],features='base 8 and six available strength, age and change fields with flags',
              side='D01 two-part occurrence times conditional magnitude versus direct ridge',
              tail='D02 logistic and D03 tree severe loss plus severity. Keep historical fallback state',
              bands='D04 ordered quantiles, retain raw crossing and historical reference',selection='no regime or ensemble training here')
        super().__init__(layout,b,ek,'technology-risk',('XLK',),rules,
                       [__file__,risk.__file__,sector.__file__,*heads.DEPS],context_required=False)

    def fit(self,g,start,origin,test,terminal):
        # This risk study does not use the optional votes or ETF beta context.
        if not hasattr(g,'raw'):
            g.raw={int(i):special.context.raw(g,self.d,i) for i in range(len(g.ids))
                       if g.fit[i] and g.ok['enhanced'][i]}
            g.all_rows=sector.complete_history(g)
        now=methods._utc(origin)
        model,audit=risk._risk_fit(g.all_rows,now,sector.MIN)
        result=risk._score_risk(model,self.subset(g,test),now)
        labels={k:v for k,v in heads.MOMENTS.items() if k!='relative'}
        units=heads.prefix_units(['D01'],labels)
        units.update(D01_direct='own_return',D02_tail_probability='tail_event_probability',
            D03_tail_probability='tail_event_probability',D02_tail_expected='excess_loss',
            D03_tail_expected='excess_loss',D02_tail_severity='loss_magnitude',
            D02_historical_tail_probability='tail_event_probability',
            D04_q10='own_quantile_10',D04_q90='own_quantile_90',
            D04_historical_q10='own_quantile_10',D04_historical_q90='own_quantile_90',
            D04_quantile_crossed='binary_flag')
        for k in ('D01','D02','D03','D04'):
            units[k+'_model']='binary_flag'
        out=special.Forecast(g,test,units)
        outcomes=Counter()
        for sample,p in result.items():
            out.heads('D01',sample,p['D01'])
            out.add('D01_direct',sample,p['D01']['up_direct']-p['D01']['down_direct'])
            for k,flag in (('D01','probability_state'),('D02','tail_probability_state'),
                           ('D03','tail_probability_state'),('D04','quantile_state')):
                out.add(k+'_model',sample,float(p[k][flag]=='model'))
                outcomes[k+'_'+p[k][flag]]+=1
                for col,v in p[k].items():
                    if k+'_'+col in units:
                        out.add(k+'_'+col,sample,float(v))
        known=sector.evidence(g,start,origin,all_rows=True)
        return out.result(sum(v is not None for v in model.heads.values()),
                 dict(support=known,details=audit,states=outcomes),model)


def run(layout,b,ek,*,verify=False):
    return deep.run(layout,b,ek,Risk(layout,b,ek),verify=verify)

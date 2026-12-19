"""Column-wise calibration history for the upcoming continuous-sector T3 fit."""
import numpy as np

from . import t3_long_blend as blend,t3_fold_projection as columns

five=blend.five
direction=blend.direction


class Inputs:
    """Keep the registered sector dependencies and replace only the execution kernel."""
    def __init__(self,original):
        self.__dict__.update(vars(original))

    def layer(self,g,key,fields):
        return columns.load(self.d,g,self.links[key],fields,weights=False).values


class History:
    def __init__(self,g):
        self.name=g.name
        self.raw=g.raw_scores
        self.ridge=g.ridge
        self.day=g.day
        self.known=g.own_mature
        self.own=g.own
        eligible=g.fit&g.trade&np.isfinite(g.own)
        self.index={k:np.flatnonzero(eligible&np.isfinite(v).all(axis=1)) for k,v in self.raw.items()}
        self.index['own_ridge']=np.flatnonzero(eligible&np.isfinite(g.ridge))
        self.losses={}
        # The original fold metadata records the order of first usable forecasts.
        self.order=sorted((k for k in blend.RAW if len(self.index[k])),key=lambda k:self.index[k][0])

    def calibrators(self,origin):
        result={}
        for k in self.order:
            rows=self.index[k]
            i=rows[self.known[rows]<origin]
            days=self.day[i]
            if not len(i) or len(np.unique(days))<five.PARAMS['fusion_minimum_dates']:
                continue
            cat=blend.heads.direction.classify(self.own[i])
            if np.bincount(cat,minlength=3).min()>=five.PARAMS['calibration_minimum_class_rows']:
                result[k]=five.LogisticRegression(**five.COMMON['logistic']).fit(
                       self.raw[k][i],cat,sample_weight=five._weights(days))
        return result

    def temperature(self,k,i,classes):
        # Fill only known, previously uncomputed losses. Even an out-of-order probe cannot
        # make later losses part of an earlier fit: every aggregation is indexed by i.
        ts=direction.TEMPERATURES
        if k not in self.losses:
            self.losses[k]=np.full((len(ts),len(self.day)),np.nan)
        scores=self.losses[k]
        missing=~np.isfinite(scores[0,i])
        if missing.any():
            ix=i[missing]
            actual=np.eye(3)[classes[missing]]
            v=self.raw[k][ix]
            for j,t in enumerate(ts):
                scores[j,ix]=np.sum((direction._temperature(v,t)-actual)**2,axis=1)
        best=min(range(len(ts)),key=lambda j:(scores[j,i].mean(),abs(1.-ts[j])))
        return ts[best]

    def fit(self,origin):
        fitted={}
        for k in sorted((*blend.TEMPERATURE,'own_ridge')):
            rows=self.index[k]
            i=rows[self.known[rows]<origin]
            if len(i)<direction.MIN_ROWS:
                continue
            n=len(np.unique(self.day[i]))
            if n<direction.MIN_DATES:
                continue
            y=self.own[i]
            info={'n':len(i),'days':n,'latest_label':max(self.known[i])}
            if k=='own_ridge':
                info['return']=direction._affine(self.ridge[i],y)
            else:
                classes=(y>direction.FLAT).astype(int)-(y< -direction.FLAT).astype(int)+1
                if np.bincount(classes,minlength=3).min()<direction.MIN_CLASS:
                    continue
                info['temperature']=self.temperature(k,i,classes)
            fitted[k]=info
        return {self.name:fitted} if fitted else {}


class Calibration(Inputs,blend.Calibrate):
    def attach(self,g):
        q=(*blend.RAW[:2],*blend.TEMPERATURE)
        data=self.layer(g,'structure',['own_ridge',*[k+'_'+v for k in q for v in blend.PROBS]])
        data.update(self.layer(g,'kernel',[k+'_'+v for k in blend.RAW[2:] for v in blend.PROBS]))
        g.raw_scores={k:blend.matrix(data,k) for k in (*blend.RAW,*blend.TEMPERATURE)}
        g.ridge=data['own_ridge']
        del data
        g.past=g.directions=History(g)

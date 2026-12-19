"""Frozen small-account T5 research specification, shared by CLI and execution."""
from . import storage

SOURCE='ebbb1dfd39d613f7c8142b43daa7cd35de83bbe7541e68cee304988e512bb55b'
VERIFY='7540eab08464b326731da6e124a476686d4b6642b9c6754b5d4e411fb7ee5212'
STOP='2026-01-01'
BS=[0.0005,0.001,0.002,0.004,0.008]
NAMES=['mean','elastic','gam','gbr','pool01','pool1','pool10','quantile','gam_base','gam_no_t2']
TARGETS=['return','dollars','loss_probability','downside','mean_oof_error2']
FEATURES=['daily','vol20','minute','length','clock','market','sector_signal','stock','age','remaining',
          'profit','exposure','basis','cash','realized','stale','renewal']
METHODS={
    'mean':dict(id='historical_mean',kind='mature weighted mean'),
    'elastic':dict(id='M081',alpha=.0001,l1_ratio=.5,max_iter=10000),
    'gam':dict(id='M096',knots=4,degree=1,smooth=.01,l2=1e-6),
    'gbr':dict(id='M228',trees=48,depth=2,learning_rate=.05,seed=47),
    'pool':dict(id='M634',shared=.01,industry=[.01,.1,1.]),
    'quantile':dict(id='M095',levels=[.05,.10,.50,.90,.95],loss='weighted linear pinball'),
    'fixed_horizon':dict(id='M582',fitted=False),
    'scenario':dict(kind='mature conditional historical scenarios',min_days=20,min_asset_days=30),
    'A':dict(id='T5-V4-A',kind='m-v/(20000*b)',controls=['.002','inner fixed','calibrated fixed']),
    'B':dict(id='T5-V4-B',kind='constrained discrete policy tree selecting b'),
    'C':dict(id='T5-V4-C',kind='constrained direct policy tree selecting retained fraction')}
def specification():
    return dict(target='T5',version='V4-small-account-H2-r1',scope='development',cutoff=STOP,
        delivery=SOURCE,verification=VERIFY,formal_test=False,orders=False,
        label='H2 same NY clock net of costs and tax; require five comparable actions for supervision',
        population='all eligible reconstructed reviews before cutoff, stop at effective exit. Full input predictions, score mature same-clock only',
        cost='USD single lot realized positive net annual gain 20%, conditional 10% dividend withholding, no volume, price only; reuse frozen ledger',
        features=FEATURES,methods=METHODS,baselines=['sell','hold','M582','positive_Y','A0','A1','A2'],
        slices={'gam_base':FEATURES[:8],'gam_no_t2':[k for k in FEATURES if k!='sector_signal']},
        r1=NAMES,targets=TARGETS,loss='weighted squared error per target (Brier for loss), pinball for quantiles; error label from earlier OOF mean',
        weights='equal decision days, equal holdings per day, equal reviews per holding-day',
        schedule='expanding, initial 30 mature decision dates, blocks of 20 input decision dates, earlier completed OOF blocks for selection, purge same holdings and not-yet-available labels, tail separate',
        selectors='earlier common OOF MSE for return and downside. Stage calibration through origin on earlier OOF only. Prior blocks for inner selection',
        grid=BS,fractions=[[0,1],[0,.5,1],[0,.25,.5,.75,1]],main='five',risk='inner A0 caps A1/A2. Matching prior A2 realized weighted downside for B/C. No scoring with learned b',
        policy=dict(depth=[0,1,2],gamma=[0,.01,.05],min_dates=20,min_holdings=15,split='deciles',
            loss='minimize negative improvement vs hold plus gamma per split, constrain downside vs cash. Ties prefer larger quantity'),
        comparisons=['B-A2','C-A2','C-B'],inference=dict(blocks=[20,10,40],draws=2000,seed=47,correction='Holm',minimum_full_folds=3),
        execution='five or more measured engineering changes before each method, numeric equivalence and time/RAM; one full learner plus one engineering pipeline subject to measured RAM',
        release='development only; no authorized deployment tolerance, R3 and R4 require continuous ledgers')
def public():
    return dict(entry='python -B -m tickmark.t5_train',phase='R1/R2 development',primary='H2',
                methods=METHODS,features=FEATURES,ablations=['gam_base','gam_no_t2'],
                source=SOURCE,plan=storage.digest(specification()),performance_rounds=[5,10],
                volume_feature=False,formal_test=False)

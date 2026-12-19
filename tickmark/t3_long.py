"""Public T3 replay entry. Identifiers and experiment results live in the private domains."""
from contextlib import redirect_stdout
from contextlib import closing
from io import StringIO
import json
import sqlite3
import sys

from . import storage,t3_sector_plan as plan,t3_long_inputs as li,t3_continuous as continuous

ACTIONS=('status','prepare','train','evaluate','verify','report','run')
FITS=('controls','daily','specialists','sector-post','theme-post','full34','blend',
      'iterations','optimizer-themes','review-native','review-sector','review-themes')
SCORES=('compare-sector','compare-themes','steps-themes','same-sector','same-themes','funds-themes','numerics-sector','iterations-sector','models-standard','models-sector','models-themes','recovery-themes',
        'intraday-sector','intraday-themes')
INPUTS=('data','minute-inputs')
PARTS=('all',*INPUTS,*FITS,*SCORES,'report')


def describe():
    return dict(protocol=li.PLAN,actions=ACTIONS,parts=PARTS,continuous=continuous.info(),
        eligibility=plan.MINIMUM,clock='no 2026 data, previously exposed historical development only',
        folds='20-session steps with first eligible estimates governed by each registered branch',
        inputs='cash supplement, industry evidence, early holdings. Keep ranks 200/150 and actual eligible time',
        method_details='registered fit and evaluation specifications, resources, warnings and immutable row receipts',
        branches=['sector 8/34/32, dedicated short XLP, 12 selected plus economic inputs',
            'theme and fund comparisons 5/10/14, daily enhanced at previous close, full 34 when covered',
            'same-day pairwise, LambdaMART, MLP, Extra Trees, random feature ridge, joint regressions',
            'T01-T13, D01-D04, F01-F04, I01-I03, C01-C04, H01-H02, S01-S02 and earlier rounds',
            'reconstruct leaf34 MLP and logistic weights, check forecasts and terminal state against originals',
            'sensitivity after numerical checks, frozen scalers, refit only MLP and logistic hitting the iteration limit',
            'T2 rolling and DCC, offset, learned blend, empirical downside, EMOS and own projections',
            'from 10:00 New York time, every 30 minutes, cumulative vs previous bar, horizon-preserving targets'])


def register(commands):
    p=commands.add_parser('t3-long',help='T3 historical control, industry, ETF and completed-minute research')
    p.add_argument('action',choices=ACTIONS)
    p.add_argument('--cash-supplement',required=True,type=li.digest_key,help='verified USD-action supplement SHA256')
    p.add_argument('--industry',required=True,type=li.digest_key,help='bound historical industry evidence SHA256')
    p.add_argument('--early',required=True,type=li.digest_key,help='verified earlier schedule identity SHA256')
    p.add_argument('--continuous',action='store_true',help='use the reconciled sector ETF version')
    p.add_argument('--part',choices=PARTS,default='all',help='execute only one stage on verified predecessors')


def parts(action,part):
    if action not in ACTIONS or part not in PARTS:
        raise ValueError('Unknown historical study step')
    permitted={'status':(),'prepare':INPUTS,'train':FITS,'evaluate':SCORES,'report':('report',)}
    options=permitted.get(action,PARTS[1:])
    if part=='all':
        return options
    if part not in options:
        raise ValueError('Incompatible T3 replay action and stage')
    return (part,)


def status(layout,b,ek):
    from . import t3_deep as deep,t3_long_members as members,t3_long_baseline as base,t3_long_runner as runner
    from . import t3_long_features,t3_long_rank,t3_long_structure,t3_long_distribution,t3_long_kernel,t3_bounded_kernel
    from . import t3_long_wide as wide,t3_long_review as old
    _,meta=deep.panels(layout,b,ek)
    _,receipt=members.verified(layout,b)
    dates=sorted(meta['calendar'])
    studies={}
    def put(n,key,roots):
        dest=roots['training']/'summary'/'fit.json'
        if dest.is_file():
            m=storage.read(dest)
            if m['fit']!=key:
                raise ValueError('Different completed identity')
            studies[n]=dict(fit=key,summary=storage.digest(m),complete=True,
                         cohorts=len(m['groups']) if 'groups' in m else len(plan.ACTIVE))
        else:
            studies[n]=dict(fit=key,complete=False)
    k,_,_,_,r=base.design(layout,b)
    put('native',k,r)
    k,_,r,_=deep.design(layout,b,ek)
    put('extended',k,r)
    waves=(t3_long_features,t3_long_rank,t3_long_structure,t3_long_distribution,t3_long_kernel)
    for m in waves:
        k,_,r=runner.design(layout,b,m)
        put('primary_and_themes/'+m.NAME,k,r)
        k,_,r,_=deep.design(layout,b,ek,t3_bounded_kernel if m is t3_long_kernel else m)
        put('extended/'+m.NAME,k,r)
    k,_,r=runner.design(layout,b,wide.Full('themes'))
    put('leaf34',k,r)
    k,_,r=old.design(layout,b)
    put('native-review',k,r)
    return dict(stage='exploratory_development',cutoff_exclusive=li.END,input=meta['id'],evidence=ek,
          first=dates[0],through=dates[-1],sessions=len(dates),core=plan.PRIMARY,short_only=plan.SHORT,
          themes_and_funds=receipt['mapping'],primary_manifest_status=studies,formal_test=False,
          note='Identity index only. Run verify to check checkpoints and all dependent methods.')


def prepare(layout,b,ek,part,verify):
    from . import t3_long_members as members,t3_long_minutes as minutes,t3_deep as deep
    from . import t3_review_bars as bars,t3_review_join as links,t3_theme_review as theme
    from . import t3_long_context as context,t3_long_scales as scales,t3_early_market as early
    from tools import t3_early_identity as history,t3_fund_edges as archives
    if part=='data':
        history.verify(layout,ek)
        if not verify:
            li.prepare(layout,b)
            members.prepare(layout,b)
            early.run(layout,b,ek)
        li.verified(layout,b)
        members.verified(layout,b)
        deep.panels(layout,b,ek)
        context.run(layout,b,ek,verify=verify)
        scales.run(layout,b,ek,verify=verify)
    elif part=='minute-inputs':
        task,_=minutes.inventory(layout,b)
        if verify or minutes.folder(layout,task).exists():
            minutes.verified(layout,task)
        else:
            minutes.prepare(layout,b)
        # Replays require the published source archives and never refresh a provider implicitly.
        for scope in ('sector','themes'):
            archives.run(layout,scope,verify=True)
        for scope in ('shared','sector'):
            bars.run(layout,b,ek,scope,verify=verify)
            links.run(layout,b,ek,scope,verify=verify)
        theme.prepare(layout,b,ek,verify=verify)


def fit(layout,b,ek,part,verify):
    from . import (t3_deep as deep,t3_long_baseline as control,t3_long_runner as runner,
      t3_long_features as features,t3_long_rank as rank,t3_long_structure as structure,
      t3_long_distribution as distribution,t3_long_kernel as kernel,t3_bounded_kernel as bounded,
      t3_long_anchors as anchors,t3_long_calibration as calibration,
      t3_long_special as tech,t3_long_risk as risk,t3_long_rounds as rounds,t3_long_sector_heads as sector,
      t3_long_blend as blend,t3_long_offsets as offsets,t3_long_downside as downside,t3_long_wide as wide,
      t3_long_review as original,t3_review_replay as review,t3_theme_review as theme)
    options=dict(verify=verify)
    if part=='controls':
        control.run(layout,b,**options)
        deep.run(layout,b,ek,**options)
    elif part=='daily':
        for module in (features,rank,structure,distribution,kernel):
            runner.run(layout,b,module,**options)
            deep.run(layout,b,ek,bounded if module is kernel else module,**options)
    elif part=='specialists':
        tech.run(layout,b,ek,**options)
        risk.run(layout,b,ek,**options)
        sector.run(layout,b,ek,['XLC','XLF','XLV','XLY'],**options)
        sector.run(layout,b,ek,['XLI','XLY'],actions=True,**options)
        rounds.run(layout,b,ek,**options)
    elif part in ('sector-post','theme-post'):
        scope='sector' if part=='sector-post' else 'themes'
        anchors.run(layout,b,ek,scope,**options)
        if scope=='sector':
            calibration.run(layout,b,ek,'standard',**options)
        for model in (calibration,offsets,downside):
            model.run(layout,b,ek,scope,**options)
    elif part=='full34':
        for scope in ('sector','themes'):
            wide.fit_full(layout,b,ek,scope,**options)
        wide.second_stage(layout,b,ek,**options)
    elif part=='blend':
        for scope in ('sector','themes'):
            blend.run(layout,b,ek,scope,**options)
    elif part=='iterations':
        from . import t3_long_iterations
        t3_long_iterations.run(layout,b,ek,**options)
    elif part=='optimizer-themes':
        from . import t3_theme_recovery
        t3_theme_recovery.run(layout,b,**options)
    elif part=='review-native':
        original.run(layout,b,**options)
    elif part=='review-sector':
        review.run(layout,b,ek,'sector',**options)
    elif part=='review-themes':
        theme.run(layout,b,ek,**options)
    else:
        raise ValueError('Unknown fitting stage')


def evaluate(layout,b,ek,part,verify):
    from . import t3_long_compare,t3_long_secondary,t3_long_intraday_metrics,t3_long_same,t3_long_numerics
    from . import t3_long_iteration_metrics,t3_long_steps,t3_long_fund_attribution,t3_theme_checks
    family,scope=part.split('-')
    module={'recovery':t3_theme_checks,'funds':t3_long_fund_attribution,'steps':t3_long_steps,'compare':t3_long_compare,'models':t3_long_secondary,'same':t3_long_same,
            'numerics':t3_long_numerics,'iterations':t3_long_iteration_metrics,'intraday':t3_long_intraday_metrics}[family]
    return module.run(layout,b,ek,scope,verify=verify)


def proof(scope,registrations):
    """Check only receipts from this invocation, even if other components are running."""
    refs=[line.split() for line in registrations.splitlines() if line.startswith('registered ')]
    if not refs or any(len(row)!=4 for row in refs):
        raise ValueError('Missing attempt receipt')
    dbfile=scope/'research_trials.sqlite3'
    sizes=0
    attempts=[]
    with closing(sqlite3.connect(dbfile.as_uri()+'?mode=ro',uri=True)) as db:
        for _,key,num,_ in refs:
            li.digest_key(key)
            ix=int(num)
            row=db.execute('SELECT status,result FROM attempts WHERE id=? AND design_id=?',(ix,key)).fetchone()
            if not row or row[0]!='completed' or ix in attempts:
                raise ValueError('Incomplete verification attempt')
            result=json.loads(row[1])
            if (result.get('new_fits')!=0 or result.get('new_bytes')!=0 or result.get('new_oof',0)
                    or result.get('new_months',0)):
                raise ValueError('Changed artifacts on verification')
            sizes+=len(row[1].encode('utf-8'))
            attempts.append(ix)
    return dict(attempts=attempts,receipt_payload_bytes=sizes,new_fits=0,new_bytes=0)


def execute(layout,args):
    repaired=getattr(args,'continuous',False)
    selected=(continuous.select if repaired else parts)(args.action,args.part)
    b=li.binding(layout,args.cash_supplement,args.industry)
    ek=li.digest_key(args.early)
    if args.action=='status':
        return (continuous.status if repaired else status)(layout,b,ek)
    records={}
    verify=args.action=='verify'
    evidence={}
    for part in selected:
        lines=StringIO() if verify else sys.stderr
        with redirect_stdout(lines):
            if repaired:
                result=continuous.step(layout,b,ek,part,verify)
                if result is not None:
                    records[part]=result
            elif part in INPUTS:
                prepare(layout,b,ek,part,verify)
            elif part in FITS:
                fit(layout,b,ek,part,verify)
            elif part in SCORES:
                result=evaluate(layout,b,ek,part,verify)
                records[part]=result['evaluation']
            elif part=='report':
                from . import t3_long_report as report
                records[part]=report.run(layout,b,ek,verify=verify)
        if verify:
            evidence[part]=proof(li.scope(layout),lines.getvalue())
            print('verified',part,evidence[part],file=sys.stderr,flush=True)
    return dict(target='T3',cutoff_exclusive=li.END,formal_test=False,continuous=repaired,action=args.action,parts=selected,verification=evidence,
                development_only=True,evaluations=records)

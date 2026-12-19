"""One opening clock for the revised T4 study. No data, prices or prior results embedded here."""
from datetime import datetime,timedelta
from . import t4_intraday_data as execution

START=30
FIRST=START-execution.NORMAL_DELAY
LAG=2
KNOWN=FIRST-LAG+1
WINDOW=5
BUFFER=WINDOW+execution.STRESS_DELAY
FIRST_FULL=max(execution.WINDOWS)+LAG-1
WARM=FIRST_FULL-FIRST
OLD_DECISION=60
OFFSET=OLD_DECISION-FIRST
NAME='technology-open30-v1'
POLICY=dict(version=NAME,first_decision=FIRST,earliest_execution=START,earliest_stress=FIRST+execution.STRESS_DELAY,
            bar_release_after_start=LAG,visible_at_first=KNOWN,latest='close minus 7 minutes',
            historical='ordinary buy/sell only; start once. Exposure is development only, strictly before 2026',
            controls='immediate release after 29 elapsed minutes, plus ten minutes, plus original XLK at matched clock',
            views='Original 34 inputs and fitted families, tags, chronological folds, fee, participation and order sizes.',
            warmup='Represent missing early 30-bar inputs in models with missingness flags. Complete-window models wait only for structural availability through minute 31, then retain missing-data fallback.',
            legacy='legacy half-hour decisions stay at their own clock. Its 60 and 70 choices are mapped to +31/+41 relative to minute 29, never backdated.',
            eligibility='membership as of the first decision. Vendor from 28 fully released candidate minute bars only. No future print activates an earlier order.')
if (FIRST,KNOWN,WARM,BUFFER)!=(29,28,2,7):
    raise ValueError('Revalidate the opening alignment')


def width(length):
    if length not in (210,390):
        raise ValueError('Unexpected US session duration')
    return length-BUFFER-FIRST+1


def clocks(opened,closed):
    op,end=map(datetime.fromisoformat,(opened,closed))
    duration=(end-op)//timedelta(minutes=1)
    n=width(duration)
    first=op+timedelta(minutes=FIRST)
    deadline=end-timedelta(minutes=BUFFER)
    if first+timedelta(minutes=n-1)!=deadline or op.date()!=end.date():
        raise ValueError('Broken exchange calendar')
    return dict(day=opened[:10],decision_from=first.isoformat(),
                earliest_execution=(op+timedelta(minutes=START)).isoformat(),deadline=deadline.isoformat(),
                terminal=closed,mature_by=(end+timedelta(minutes=1)).isoformat())


def protocol(original):
    orders=dict(original['orders'],first_minute=FIRST,earliest_simulated_fill=START)
    return dict(original,orders=orders,opening=POLICY,clock='previous confirmed close+5; decision 29; historical bar lag 2',
                membership='XLK under the original top 200 rule, verified at 29 elapsed minutes, dated constituent evidence',
                purpose='Fit the technology parent and as-of technology themes at the earlier execution window')

"""Point-in-time SPY forecast ranks for the frozen three-layer T7 development study."""
from contextlib import closing

from tickmark import data, methods, t5_oof, t7_hierarchy_inputs


def forecast_history(project, binding, clocks):
    """Rank each selected live forecast against strictly earlier available issues, once per issue."""
    reviews = [methods._utc(clock) for clock in clocks]
    limit = methods._utc(binding["cutoff"], cutoff=True)
    if not reviews or reviews != sorted(set(reviews)) or reviews[-1] >= limit or binding["cutoff"] > data.HARD_STOP:
        raise ValueError("T7 forecast reviews must be ordered and inside the development boundary")
    if (binding["market"] != t7_hierarchy_inputs.MARKET or binding["t1_method"] != "ridge"
            or binding["cash_basis"] != t7_hierarchy_inputs.CASH_BASIS):
        raise ValueError("Unexpected T1 source for the hierarchy study")
    source = t5_oof._sources(project, "development", {"T1": binding["runs"]["T1"]},
                             {"T1": binding["deliveries"]["T1"]}, limit,
                             historical_replay=True, targets=("T1",))["T1"]
    if t7_hierarchy_inputs._cash_binding(project, source[0].name, source[2]["dataset"]) != binding["t1_cash_binding"]:
        raise ValueError("T1 cash-relative historical output binding changed")

    events = []
    with closing(t5_oof._forecasts("T1", *source)) as stream:
        for event in stream:
            decision, known, end, record = event
            if decision > reviews[-1]:
                break
            if record["subject"] != binding["market"] or known > reviews[-1]:
                continue
            if events and events[-1][0] >= decision:
                raise ValueError("SPY forecasts require a unique chronological source decision per issue")
            events.append((decision, known, end, record["prediction"]))

    output = []
    for review in reviews:
        # Same latest-decision priority and live window as OOFJoin.lookup.
        current = next((event for event in reversed(events) if event[1] <= review < event[2]), None)
        row = dict(decision_at=review.isoformat(), prediction=None, forecast_decision_at=None,
                   available_at=None, history_n=0, below=0, equal=0, first_history_available_at=None)
        if current is not None:
            decision, known, end, value = current
            previous = [(issued, prediction) for _, issued, _, prediction in events if issued < known]
            row.update(prediction=value, forecast_decision_at=decision.isoformat(), available_at=known.isoformat(),
                       history_n=len(previous), below=sum(item < value for _, item in previous),
                       equal=sum(item == value for _, item in previous),
                       first_history_available_at=min((issued.isoformat() for issued, _ in previous), default=None))
        output.append(row)
    return output

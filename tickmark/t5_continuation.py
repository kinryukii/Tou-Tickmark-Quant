"""T5 H1 paired labels on two independent continuations of one confirmed account."""
from copy import deepcopy

from . import account, data, replay, t7_review


def paired_h1(ledger, inventory, commitments, *, account_id, asset, decision_at, inputs_available_at, end_at,
              marks, terminal_marks, terminal_available_at, cutoff, fit_at, policy_id,
              action_id, adjust, advance):
    """Evaluate one ordinary adjustment against skipping it, under the same subsequent policy.

    adjust(book, inventory, commitments) evaluates the action at the decision.
    advance(book, inventory, commitments, end_at) evolves either account to the
    common UTC endpoint, including previously authorized orders and protections.
    Its receipt must identify the frozen policy, actual endpoint and last evidence
    time. The caller controls the dated input readers and the policy implementation.
    """
    clock, end, known, fit = map(replay._utc, (decision_at, end_at, terminal_available_at, fit_at))
    limit = data._day(cutoff)
    if (limit > data.HARD_STOP or not replay._utc(inputs_available_at) <= clock < end <= known < fit
            or fit.date().isoformat() >= limit
            or not all(isinstance(x, str) and x.strip() for x in (policy_id, action_id))):
        raise ValueError("Invalid H1 policy, endpoint or maturity boundary")
    cycle = inventory.cycles.get(asset)
    if not cycle or replay._utc(cycle.get("last_fill", cycle["first_fill"])) >= clock:
        raise ValueError("H1 requires a holding confirmed before the decision")
    snapshot = t7_review.holding_snapshot(account_id, asset, ledger, cycle, commitments.get(asset))
    initial = account.positive(ledger.snapshot(marks)["nav_after_tax"])
    paths = {}
    for key in ("wait", "adjust"):
        # A live order can be modified by either branch. No shared mutable order or journal.
        book, state, pending = deepcopy((ledger, inventory, commitments))
        if key == "adjust":
            adjust(book, state, pending)
        receipt = advance(book, state, pending, end)
        evidence = replay._utc(receipt["available_at"])
        if (receipt["policy_id"] != policy_id or replay._utc(receipt["end_at"]) != end
                or receipt["evaluation_status"] != "evaluable" or not end <= evidence < fit):
            raise ValueError("H1 continuation differs or is not mature and evaluable")
        known = max(known, evidence)
        out = book.snapshot(terminal_marks)
        paths[key] = dict(available_at=evidence.isoformat(), terminal=out)
    delta = {k: paths["adjust"]["terminal"][k]-paths["wait"]["terminal"][k]
             for k in ("nav_gross", "nav_after_cost", "nav_after_tax")}
    return dict(snapshot_id=snapshot, policy_id=policy_id, action_id=action_id,
                decision_at=clock.isoformat(), inputs_available_at=replay._utc(inputs_available_at).isoformat(),
                end_at=end.isoformat(), available_at=known.isoformat(),
                initial_nav_after_tax=initial, paths=paths, difference_usd=delta,
                gseq_bps=10000*delta["nav_after_tax"]/initial)

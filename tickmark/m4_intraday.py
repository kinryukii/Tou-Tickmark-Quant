"""M4 minute windows over the existing USD ledger. No independent position or cash book."""
from collections import Counter, defaultdict
from math import ceil
from heapq import heappop, heappush

from . import account, data, t4_routing as t4, t7_review
from .t4_routing import MINUTE, instant
from .replay import _execution_report
from .account import ZERO, ONE, BPS, number, positive

MEMBERS = ("m4_intraday", "t4_backtest", "t4_routing", "t4_v3_component", "t4_core_predict", "t4_tech_clock", "t4_intraday_data", "t7_review")
T6_MEMBERS = ("t6_backtest", "t6_protection", "t6_open_history", "t6_vintage", "data", "labels")
BLOCKED = {"missing_t6_session", "missing_t6_open", "missing_t4_session", "missing_minute_proof", "missing_release_evidence",
           "unconfirmed_execution_state", "truncated_execution_window"}


def policy(mode, t5, settings, cutoff, *, protection=None):
    if data._day(cutoff) > data.HARD_STOP:
        raise ValueError("Invalid account execution cutoff")
    if mode not in t4.MODES or t5 not in (t7_review.OFF, t7_review.VALUE):
        raise ValueError("Unbound account timing or holding rule")
    result = dict(timing=mode, holding=t5, rules=t7_review.rules(settings), cutoff=cutoff)
    if protection is not None:
        from . import t6_backtest
        if protection not in t6_backtest.MODES:
            raise ValueError("Unregistered T6 protection")
        result["protection"] = protection
    return result


class Windows:
    """Insert only active order events. Keep the registered valuation calendar shared across branches."""
    def __init__(self, options, meta, ledger, costs, scenario, stop, note, apply, record, next_id, due, *, t4_runtime=None):
        self.t4_runtime = t4_runtime
        self.options = options
        self.meta, self.ledger = meta, ledger
        self.costs, self.stop, self.due = costs, stop, due
        self.stress = scenario == "high"
        self.participation = "0.005" if self.stress else "0.01"
        self.note, self.apply, self.record, self.next_id = note, apply, record, next_id
        self.inventory = t7_review.Inventory()
        self.overnight = None
        if "protection" in options:
            from .t6_protection import Overnight
            self.overnight = Overnight(self)
        self.queue, self.pending, self.scheduled = [], defaultdict(list), set()
        self.alerts, self.reports = defaultdict(list), {}
        self.protective_orders = 0
        self.turnover, self.gap, self.fills, self.missing = ZERO, ZERO, 0, 0
        self.methods, self.outcomes, self.routing = Counter(), Counter(), Counter()
        self.routes = Counter()
        self.unconfirmed_orders = set()
        self.t4_counts = Counter()
        self.t4_fallbacks = Counter()
        self.confirmed = self.current = None

    def add(self, when, job=None):
        if when > self.stop:
            if job is not None and not job["done"]:
                self.close(job)
                self.note(job["intent"], "truncated_execution_window", batch=job["index"])
            return
        if self.current and when < self.current:
            raise ValueError("Cannot enqueue an event in the past")
        if when != self.current and when not in self.scheduled:
            self.scheduled.add(when)
            heappush(self.queue, when)
        if job is not None:
            self.pending[when].append(job)

    def timeline(self, times):
        for when in times:
            self.add(when)
        while self.queue:
            self.current = heappop(self.queue)
            self.scheduled.remove(self.current)
            yield self.current

    def retain(self, previous, rows, at):
        """An unrelated reassessment does not withdraw existing releases or reset their clocks."""
        changes = {r["asset"]: self.meta.get(r["sample_id"], {}).get("review", {}) for r in rows}
        retained = {}
        for asset, intent in previous.items():
            if intent["closed"]:
                continue
            info = changes.get(asset, {})
            replace = info.get("replace_plan_id")
            risk = info.get("risk") or {}
            if replace is not None and replace != intent["plan_id"]:
                raise ValueError("T7 amendment points to another plan")
            if replace is not None or risk.get("state") in ("emergency", "observe"):
                if instant(info["available_at"]) > at or (risk and instant(risk["available_at"]) > at):
                    raise ValueError("Cannot cancel against an unpublished replacement")
                if (risk.get("state") == "emergency" or replace is not None
                        or intent["leg"]["side"] == "buy"):
                    self.cancel(intent, "t6_preempted" if risk else "superseded_unfilled")
                    continue
            retained[asset] = intent
        return retained

    def review(self, rows, at, retained=None):
        inputs = {}
        for row in rows:
            info = dict(self.meta.get(row["sample_id"], {}).get("review", {}))
            if not row.get("eligible", True):
                info.update(candidate_present=False)
            if self.overnight:
                self.overnight.review(row, self.meta.get(row["sample_id"], {}), info, at)
            inputs[row["asset"]] = info
        commitments = {}
        for asset, intent in (retained or {}).items():
            waiting = sum((positive(x["unit"]["quantity"])*intent["split_factor"]
                           for x in intent["batches"] if not x["done"] and not x.get("order_id")), ZERO)
            commitments[asset] = dict(plan_id=intent["plan_id"], side=intent["leg"]["side"], waiting=waiting,
                                      limit=positive(intent["leg"]["limit_price"])/intent["split_factor"])
        return t7_review.Review(self.inventory, at, self.options["rules"], self.options["holding"], inputs,
                                commitments=commitments)

    def cancel(self, intent, reason):
        for job in intent.get("batches", ()):
            if job.get("done"):
                continue
            self.close(job)
            self.note(intent, reason, batch=job["index"])

    def close(self, job):
        intent = job["intent"]
        job["done"] = True
        if oid := job.get("order_id"):
            order = self.ledger.orders[oid]
            if order.open_quantity:
                self.apply("cancel_request", order_id=oid, plan_id=intent["plan_id"])
                self.apply("cancel_confirm", order_id=oid, final_filled=str(order.filled), plan_id=intent["plan_id"])
        if all(x["done"] for x in intent["batches"]):
            intent["closed"] = True

    def monitor(self, intent, at):
        """Bind pre-approved protective actions independently of the ordinary release and T5."""
        binding = intent["leg"]["review"].get("protection")
        if not binding:
            return
        day = self.meta.get(intent["sample_id"], {}).get("execution_day")
        if day is None:
            if intent["closed"]:
                self.note(intent, "missing_t4_session")
            return
        op, end = t4.session(day["open_at"], day["close_at"], self.options["cutoff"])
        if (day["asset"] != intent["asset"] or op.date() != intent["earliest"].date()
                or day["currency"] != "USD" or day["price_basis"] != "as_traded"):
            raise ValueError("Unbound protective session")
        if self.overnight:
            self.overnight.arm(intent, binding, op, end)
            return
        for event in day.get("risk_events", ()):
            if event["rule_id"] != binding["rule_id"]:
                continue
            observed, known = instant(event["observed_at"]), instant(event["available_at"])
            if (not at <= observed <= known < end or observed < op or event["asset"] != intent["asset"]
                    or event["trigger"] != binding["trigger"]
                    or (binding["trigger"] == "open" and observed != op)):
                raise ValueError("T6 alert does not match its pre-bound trigger and clock")
            self.alerts[known].append((intent, event, op, end))
            self.add(known)

    def protect(self, at, active):
        for original, event, op, end in self.alerts.pop(at, ()):
            asset = original["asset"]
            current = active.get(asset)
            if not current or current["plan_id"] != original["plan_id"]:
                continue
            if not current["closed"]:
                self.cancel(current, "t6_preempted")
            confirmed = self.reports.get(asset, at)
            if confirmed > at:
                if confirmed <= self.stop:
                    self.alerts[confirmed].append((original, event, op, end))
                    self.add(confirmed)
                else:
                    self.note(original, "unconfirmed_execution_state", event_id=event["event_id"])
                continue
            leg = t7_review.protective_leg(self.inventory, self.ledger, asset, original["leg"],
                                           event, at, original["split_factor"])
            if leg is None:
                self.note(original, "t6_no_additional_quantity", event_id=event["event_id"])
                continue
            ready = max(at, instant(event["execute_after"])) if self.overnight else at
            earliest = op + ceil((ready-op)/MINUTE)*MINUTE
            if earliest >= end:
                self.note(original, "protective_exit_pending", event_id=event["event_id"],
                          outstanding=leg["planned_quantity"])
                continue
            replacement = dict(original, leg=leg, quantity=number(leg["target_quantity"]), earliest=earliest,
                               remaining=positive(leg["planned_quantity"]), split_factor=ONE, closed=False,
                               seen_open=False, batches=[])
            active[asset] = replacement
            self.protective_orders += 1
            self.submit(replacement, at)

    def submit(self, intent, at):
        meta = self.meta.get(intent["sample_id"], {})
        day = meta.get("execution_day")
        if day is None:
            self.note(intent, "missing_t4_session")
            intent["closed"] = True
            return
        op, end = t4.session(day["open_at"], day["close_at"], self.options["cutoff"])
        if (op.date() != intent["earliest"].date() or end <= at or day["asset"] != intent["asset"]
                or day["currency"] != "USD" or day["price_basis"] != "as_traded"):
            raise ValueError("Execution session differs from authorized security, units or day")
        emergency = intent["leg"]["review"]["risk"] == "emergency"
        units = intent["leg"].get("releases")
        if units is None or emergency:
            units = [dict(quantity=str(intent["remaining"]), release_at=at.isoformat())]
        intent["batches"] = []
        if not units:
            self.note(intent, "not_released")
            intent["closed"] = True
            return
        for index, unit in enumerate(units):
            released = instant(unit["release_at"])
            if released < at:
                raise ValueError("T7 release predates approval")
            after = max(op, released, intent["earliest"] if emergency else intent["earliest"] - 2*MINUTE)
            when = op + ceil((after-op)/MINUTE)*MINUTE
            job = dict(intent=intent, day=day, op=op, end=end, index=index, emergency=emergency,
                       unit=unit, done=False, filled=ZERO, released=released)
            intent["batches"].append(job)
            if min(when, end) > self.stop:
                job["done"] = True
                self.note(intent, "truncated_execution_window", batch=index)
            else:
                self.add(min(when, end), job)
        intent["closed"] = all(x["done"] for x in intent["batches"])

    def start(self, job, at, active):
        intent, unit = job["intent"], job["unit"]
        op, end = job["op"], job["end"]
        factor = intent["split_factor"]
        qty = positive(unit["quantity"]) * factor
        if at >= end or at < job["released"]:
            self.close(job)
            self.note(intent, "release_expired", batch=job["index"])
            return
        if "schedule" in job:
            self.check(job, at)
            return
        # Dependent orders can start only when prerequisite results are confirmed.
        depends = unit.get("after_asset")
        if depends is not None:
            parent = active.get(depends)
            if (not parent or parent["plan_id"] != intent["plan_id"] or parent["leg"]["side"] == "hold"
                    or parent["leg"]["review"].get("event_id")):
                self.close(job)
                self.note(intent, "release_condition_failed", batch=job["index"])
                return
            if parent["remaining"] or self.reports.get(depends, at) > at:
                if at < end - t4.clock.BUFFER*MINUTE and not (parent["closed"] and parent["remaining"]):
                    self.add(at+MINUTE, job)
                    return
                self.close(job)
                self.note(intent, "release_condition_failed", batch=job["index"])
                return
        if job["index"]:
            earlier = intent["batches"][job["index"]-1]
            if not earlier["done"] or self.reports.get(intent["asset"], at) > at:
                self.add(min(end, at+MINUTE), job)
                return
            if unit.get("require_previous_fill", False) and earlier["filled"] != positive(earlier["unit"]["quantity"])*factor:
                self.close(job)
                self.note(intent, "release_condition_failed", batch=job["index"])
                return
        released = at if depends is not None or job["index"] else job["released"]
        if job["emergency"]:
            decision = dict(start=at, method="t6_emergency", group=None, trigger_at=at.isoformat(),
                            event_id=intent["leg"]["review"].get("event_id"),
                            first_check=at.isoformat(), timing_reason="risk_priority", minutes_waited=0)
        else:
            plan = t4.schedule(self.options["timing"], op, end, released, intent["earliest"], stress=self.stress)
            if plan is None:
                self.close(job)
                self.note(intent, "release_expired", batch=job["index"])
                return
            job.update(schedule=plan, qty=qty)
            self.check(job, at)
            return
        self.launch(job, at, qty, decision)

    def usage(self):
        """Count model decisions even if the order is subsequently withdrawn or constrained."""
        return dict(inferences=self.t4_counts["inferences"], inferred_batches=self.t4_counts["inferred_batches"],
                    waited_to_deadline=self.t4_counts["waited_to_deadline"], fallbacks=dict(self.t4_fallbacks),
                    starts=self.t4_counts["starts"], grouped_batches=self.t4_counts["grouped_batches"])

    def check(self, job, at):
        plan, intent = job["schedule"], job["intent"]
        if at == plan["next_at"]:
            previous = plan.get("inferences", 0)
            decision = t4.consider(plan, at, intent["leg"]["side"], job["qty"], job["day"], runtime=self.t4_runtime)
            if plan["mode"] == t4.GROUPED:
                if not job.get("checked"):
                    self.t4_counts["grouped_batches"] += 1
                    job["checked"] = True
                if plan.get("inferences", 0) > previous:
                    self.t4_counts["inferences"] += 1
                    self.t4_counts["inferred_batches"] += int(not previous)
                if decision is not None:
                    reason = decision["timing_reason"]
                    if reason == "start_advantage":
                        self.t4_counts["starts"] += 1
                    elif reason == "deadline":
                        self.t4_counts["waited_to_deadline"] += int(previous > 0)
                    else:
                        self.t4_fallbacks[reason] += 1
            if decision is not None:
                self.launch(job, at, job["qty"], decision)
                return
        if plan["next_at"] > self.stop:
            self.close(job)
            self.note(intent, "truncated_execution_window", batch=job["index"])
        elif plan["next_at"] > at:
            self.add(plan["next_at"], job)
        else:
            raise ValueError("Missed a T4 release check")

    def launch(self, job, at, qty, decision):
        intent = job["intent"]
        first = decision.pop("start")
        if first < at:
            raise ValueError("Cannot backdate a release")
        job.update(start=first, qty=qty, decision=decision, offset=0)
        if first > self.stop:
            self.close(job)
            self.note(intent, "truncated_execution_window", batch=job["index"])
        elif first != at:
            self.add(first, job)

    def execute(self, at, active):
        self.protect(at, active)
        # Stable sale-before-buy submission. Simultaneous requests cannot see one another's fills.
        ready = []
        jobs = self.pending.pop(at, [])
        for job in sorted(jobs, key=lambda x: (not x["emergency"], x["intent"]["leg"]["side"] == "buy",
                                               x["intent"]["asset"], x["index"])):
            intent = job["intent"]
            asset = intent["asset"]
            if job["done"] or active.get(asset) is not intent:
                continue
            revoked = job["unit"].get("withdraw_at")
            if revoked and instant(revoked) <= at:
                self.close(job)
                self.note(intent, "release_withdrawn", batch=job["index"])
                continue
            if "start" not in job:
                self.start(job, at, active)
                if job["done"] or job.get("start") != at:
                    continue
            leg = intent["leg"]
            if "order_id" not in job:
                qty, side = job["qty"], leg["side"]
                limit = positive(leg["limit_price"]) / intent["split_factor"]
                available = self.ledger.positions.get(asset, ZERO)-self.ledger.working(asset, "sell")
                if (qty > intent["remaining"] or account.lot_floor(qty, leg["precision"]) != qty
                        or (side == "sell" and qty > available)
                        or (side == "buy" and qty*limit*(ONE+number(self.costs["fee_bps"])/BPS) > self.ledger.available_cash)):
                    self.close(job)
                    self.note(intent, "plan_execution_constraint", batch=job["index"])
                    continue
                job["order_id"] = self.apply("order", asset=asset, side=side, quantity=str(qty),
                    limit_price=str(limit), fee_bps=self.costs["fee_bps"], plan_id=intent["plan_id"],
                    batch=job["index"], split_factor=str(intent["split_factor"]), **job["decision"])
                intent["seen_open"] = True
                self.methods[job["decision"]["method"]] += 1
                self.routing[job["decision"]["timing_reason"]] += 1
                choice = job["decision"]
                self.routes[(side, format(qty.normalize(), "f"), choice["group"] or "", choice["method"],
                             choice["timing_reason"])] += 1
            ready.append(job)
        for job in ready:
            self.match(job, at)

    def match(self, job, at):
        day, intent, oid = job["day"], job["intent"], job["order_id"]
        order, leg = self.ledger.orders[oid], intent["leg"]
        minute = (at - job["op"]) / MINUTE
        if not minute.is_integer() or not job["op"] <= at < job["end"]:
            raise ValueError("Off-grid T4 fill")
        bar = day["bars"].get(str(int(minute)))
        link = dict(order_id=oid, batch=job["index"], side=leg["side"], window_minute=job["offset"],
                    ordered_quantity=float(job["qty"]), **job["decision"])
        if not bar or bar.get("price") is None or bar.get("volume") is None:
            self.missing += 1
            self.close(job)
            self.note(intent, "missing_minute_proof", **link)
            return
        confirmed = _execution_report(bar["fill_report_at"], at + MINUTE, self.options["cutoff"])
        self.confirmed = max(confirmed, self.confirmed or confirmed)
        self.reports[order.asset] = max(confirmed, self.reports.get(order.asset, confirmed))
        if confirmed > self.stop:
            # No fill or cancellation was observable at the horizon. Preserve the reservation.
            self.unconfirmed_orders.add(oid)
            job["done"] = True
            intent["closed"] = all(x["done"] for x in intent["batches"])
            self.note(intent, "unconfirmed_execution_state", confirmed_at=confirmed.isoformat(), **link)
            return
        price = positive(bar["price"])
        fill = self.ledger.simulate_fill(self.next_id("fill"), oid, price, bar["volume"], at.year,
                    participation=self.participation, window_id=at.isoformat(), precision=leg["precision"], **self.costs)
        if fill:
            self.record(dict(fill, plan_id=intent["plan_id"], batch=job["index"]))
            self.inventory.fill(self.ledger, fill, confirmed if self.overnight else at,
                                leg["review"].get("deadline"))
            qty, actual = positive(fill["quantity"]), positive(fill["price"])
            intent["remaining"] -= qty
            job["filled"] += qty
            self.turnover += qty * actual
            self.fills += 1
            link.update(fill_id=fill["id"], filled_quantity=float(qty), execution_price=float(actual),
                        reference_price=float(price), fee=float(fill["fee"]))
            if order.side == "sell":
                settle = instant(day["settle_at"])
                if settle < confirmed:
                    raise ValueError("Sale proceeds available before execution confirmation")
                self.due[settle].append(("settle", dict(fill_id=fill["id"], plan_id=intent["plan_id"])))
                self.add(settle)
        sign = ONE if order.side == "buy" else -ONE
        blocked = (price*(ONE+sign*number(self.costs["slippage_bps"])/BPS)-order.limit_price)*sign > ZERO
        status = "outside_planned_limit" if blocked else ("partial" if fill else "unfilled")
        job["offset"] += 1
        if not order.open_quantity:
            status = "filled" if intent["remaining"] == ZERO else "batch_filled"
            self.close(job)
        elif job["offset"] == t4.clock.WINDOW or at+MINUTE >= job["end"] or at+MINUTE > self.stop:
            if at+MINUTE > self.stop and at+MINUTE < job["end"] and job["offset"] < t4.clock.WINDOW:
                status = "truncated_execution_window"
            if not blocked:
                self.gap += order.open_quantity*price
            self.close(job)
        else:
            self.add(at+MINUTE, job)
        self.note(intent, status, confirmed_at=confirmed.isoformat(), **link)
        if job["done"]:
            self.outcomes["full" if job["filled"] == job["qty"] else "partial" if job["filled"] else "zero"] += 1

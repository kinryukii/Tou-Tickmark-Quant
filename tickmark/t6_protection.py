"""As-of T6 opening checks for M4. T7 inventory owns the breaker, targets and working quantities."""
from collections import Counter, defaultdict

from . import account, storage, t6_backtest as rules
from .t4_routing import MINUTE, instant


class Overnight:
    def __init__(self, windows):
        self.w = windows
        self.mode = windows.options["protection"]
        self.watch = {}
        self.armed, self.arrivals = defaultdict(list), defaultdict(list)
        self.counts = Counter()

    def review(self, row, meta, info, at):
        """Build T7 inputs from the last close. No opening print or execution bar is inspected."""
        asset, inv = row["asset"], self.w.inventory
        held = self.w.ledger.positions.get(asset, account.ZERO)
        if row["sample_id"] is None:
            if held:
                self.w.note(row, "missing_t6_session")
            return
        r = rules.verify(row, meta, self.w.options["cutoff"])
        if info.keys() - {"candidate_present"} and instant(info["available_at"]) > at:
            raise ValueError("Unpublished T7 review cannot authorize T6")
        self.counts["reviewed"] += 1
        risk = inv.risk.get(asset, "normal")
        if risk == "emergency":
            # The outstanding target already reflects partial fills and splits.
            self.counts["carried_exits"] += 1
            return
        if held and risk == "normal":
            self.watch.pop(asset, None)
        if not held and asset not in self.watch:
            return
        auth = r["authorization"]
        if auth is None:
            self.counts["no_authorization"] += 1
            return
        candidate = None if self.mode == rules.OFF else r["stop"]
        if self.mode == rules.POOLED and candidate is not None:
            if r["pooled"] is None:
                raise ValueError("The registered T6 D policy requires a matched OOF release")
            candidate = rules._price(r["close"], r["pooled"]["q05"])
            self.counts["pooled"] += 1
        if r["missing"] and self.mode != rules.OFF:
            self.counts[r["missing"]] += 1
        floor = auth.get("loss_floor") if r["close"] is not None else None
        lines = [account.positive(x) for x in (candidate, floor) if x is not None]
        if not lines:
            return
        effective = max(lines)
        if not effective < account.positive(r["close"]):
            raise ValueError("T6 stop must be below the reference close")
        info.setdefault("available_at", at.isoformat())
        quantity = auth["quantity"]
        if held:
            quantity = str(held if quantity == "all" else min(held, account.positive(quantity)))
        info["protection"] = dict(auth, quantity=quantity, mode=self.mode, release_id=r["release_id"],
                                  prior_close=r["close"], close_at=r["close_at"], rms=r["rms"],
                                  candidate_stop=candidate, effective_stop=str(effective))
        if held:
            # Any shares already sold before a delayed confirmation count toward the approved reduction.
            info["protection"]["minimum_remaining"] = str(held - account.positive(quantity))
        if risk != "observe":
            return
        watch = self.watch[asset]
        self.counts["observations"] += 1
        if watch["checked_close"] != instant(r["close_at"]) or at <= inv.observed[asset]:
            self.counts["unverified_recovery"] += 1
            return
        if self.mode != rules.EARLY:
            if r["rms"] is None or watch["rms"] is None:
                self.counts["unverified_recovery"] += 1
                return
            if r["rms"] > watch["rms"]:
                self.counts["above_reference"] += 1
                return
        evidence = storage.digest([self.mode, watch["event_id"], r["release_id"]])
        info["risk"] = dict(state="recover", available_at=at.isoformat(), evidence_id=evidence)
        self.counts["eligibility_restored"] += 1
        self.w.note(row, "t6_eligibility_restored", event_id=watch["event_id"], evidence_id=evidence,
                    reference_rms=watch["rms"], rms=r["rms"])

    def arm(self, intent, binding, op, end):
        ref = intent["leg"]["reference_price"]
        if (ref is None or account.positive(ref) != account.positive(binding["prior_close"])
                or instant(intent["decision_price_at"]) != instant(binding["close_at"])):
            raise ValueError("The T6 anchor and T7 price must be the same adjacent close")
        self.armed[op].append((intent, end))
        self.w.add(op)
        self.counts["armed"] += 1

    def observe(self, at, bars, active):
        """Queue a print by its own arrival time. Missing confirmation expires at the close."""
        checks = self.armed.pop(at, ())
        if checks:
            opens = {b["asset"]: b for b in bars if b["kind"] == "open"}
            for intent, end in checks:
                bar = opens.get(intent["asset"])
                known = instant(bar["known_at"]) if bar and bar.get("known_at") else end
                if known < at:
                    raise ValueError("T6 open confirmed before the official session")
                due = min(known, end, self.w.stop)
                self.arrivals[due].append((intent, at, end, bar if due == known < end else None))
                self.w.add(due)
        for intent, op, end, bar in self.arrivals.pop(at, ()):
            asset = intent["asset"]
            if active.get(asset) is not intent:
                self.counts["superseded"] += 1
                continue
            if bar is None or bar.get("price") is None or bar.get("split_ratio") is None:
                if asset in self.watch:
                    self.watch[asset]["checked_close"] = None
                self.w.note(intent, "missing_t6_open")
                self.counts["missing_open"] += 1
                continue
            ratio, price = account.positive(bar["split_ratio"]), account.positive(bar["price"])
            if ratio != intent["split_factor"]:
                raise ValueError("T6 opening units differ from the M4 split")
            binding = intent["leg"]["review"]["protection"]
            stop = account.positive(binding["effective_stop"])
            if price * ratio > stop:
                self.counts["expired_untriggered"] += 1
                if asset in self.watch:
                    self.watch[asset]["checked_close"] = end
                continue
            event_id = storage.digest([binding["rule_id"], asset, op.isoformat()])
            delay = rules.DELAY.STRESS_DELAY if self.w.stress else rules.DELAY.NORMAL_DELAY
            event = dict(asset=asset, event_id=event_id, rule_id=binding["rule_id"], trigger="open",
                         observed_at=op.isoformat(), available_at=at.isoformat(),
                         execute_after=(at + delay*MINUTE).isoformat())
            repeated = asset in self.watch
            self.watch[asset] = dict(event_id=event_id, rms=binding["rms"], checked_close=end)
            self.counts["triggers"] += 1
            self.counts["repeated"] += int(repeated)
            self.w.note(intent, "t6_open_trigger", event_id=event_id, rule_id=binding["rule_id"],
                        observed_at=event["observed_at"], open_price=str(price), stop_price=str(stop / ratio),
                        release_id=binding["release_id"], repeated=repeated)
            self.w.alerts[at].append((intent, event, op, end))

    def summary(self):
        inv = self.w.inventory
        return dict(mode=self.mode, counts=dict(self.counts), protective_orders=self.w.protective_orders,
                    pending_exits=len(inv.stops), under_observation=sum(v == "observe" for v in inv.risk.values()))

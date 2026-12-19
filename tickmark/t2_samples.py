"""Industry-relative five-session targets on a frozen daily and minute delivery."""
import statistics

from . import data, labels, storage, t1_samples
from .layout import safe_child

HIERARCHY = "t2-sector-hierarchy-v1.json"
FEATURE_VERSION = "t2-eod-dual-frequency-v1"
LABEL_VERSION = "t2-sector-minus-parent-5d-v1"
BASE_FEATURES = (
    "relative_return_5", "relative_return_20", "sector_volatility_20",
    "sector_dollar_volume_change_20", "sector_member_breadth", "sector_member_dispersion",
    "daily_member_coverage", "member_last30_return", "member_last30_realized_vol",
    "minute_member_coverage", "market_US",
)


def feature_names(sectors):
    """The category book is published before decisions and independent of observed rows."""
    return [*BASE_FEATURES, *("sector_" + sector for sector in sorted(sectors))]


def _inputs(root, cutoff):
    daily, limit, dual_id, parts = t1_samples._delivery(root, cutoff, require_cash_basis=False)
    book = storage.read(safe_child(root, HIERARCHY))
    if (book["schema"] != 1 or not book["version"].strip() or not book["evidence"].strip()):
        raise ValueError("Invalid T2 hierarchy version or evidence")
    if "daily_delivery_id" in book and book["daily_delivery_id"] != data._delivery_id(daily):
        raise ValueError("T2 hierarchy daily delivery link does not match")
    available = max(data._stamp(book["published_at"]), data._stamp(book.get("effective_at", book["published_at"])))
    if available[:10] > daily["last_decision"] or available[:10] >= limit:
        raise ValueError("No eligible T2 decision after the hierarchy becomes available")
    sectors, tech = book["sectors"], book.get("tech_sector")
    if not sectors or not isinstance(sectors, dict):
        raise ValueError("A frozen T2 sector universe is required")
    if tech is not None and (tech not in sectors or sectors[tech]["level"] != "sector"):
        raise ValueError("T2 technology parent must be a declared top-level sector")
    for sector, spec in sectors.items():
        if (not sector.strip() or sector == "SPY" or spec["market"] != "US"
                or spec["level"] not in ("sector", "tech_subindustry")):
            raise ValueError("Unsupported T2 market or sector level")
        expected = "SPY" if spec["level"] == "sector" else tech
        if not expected or expected == sector or spec["parent"] != expected:
            raise ValueError("T2 parent disagrees with the frozen market/technology hierarchy")
    identity = storage.digest({"dual_frequency": dual_id, "hierarchy": book})
    return daily, limit, identity, parts, sectors, available, dual_id


def preflight(root, *, cutoff=data.HARD_STOP):
    """Validate delivery declarations without reading observations or labels."""
    root = safe_child(root)
    result = data.preflight(root, cutoff=cutoff)
    missing = [*result["missing"], *(name for name in (t1_samples.T1_MINUTES, HIERARCHY)
                                     if not safe_child(root, name).is_file())]
    if missing:
        return {**result, "ready": False, "status": "waiting_for_data", "missing": missing}
    try:
        daily, limit, identity, parts, sectors, available, dual_id = _inputs(root, cutoff)
    except (KeyError, ValueError, TypeError, AttributeError, OSError) as error:
        return {**result, "ready": False, "status": "waiting_for_data", "missing": [str(error)]}
    return {**result, "cutoff": limit, "delivery_id": identity, "daily_delivery_id": data._delivery_id(daily), "dual_frequency_id": dual_id,
            "hierarchy_available_at": available, "minute_partitions": sum(map(len, parts.values())),
            "feature_names": feature_names(sectors)}


def _daily_features(prices, sector, parent, days, i, clock):
    if i < 20:
        raise LookupError("insufficient 20-session history")
    own = [data._asof(prices, sector, day, clock) for day in days[i-20:i+1]]
    peer = [data._asof(prices, parent, days[i-lag], clock) for lag in (5, 20, 0)]
    relative = [labels.sector_return(own[-lag-1]["tri_close"], own[-1]["tri_close"],
                                     start["tri_close"], peer[-1]["tri_close"])
                for lag, start in zip((5, 20), peer)]
    changes = [labels.total_return(prev["tri_close"], cur["tri_close"]) for prev, cur in zip(own, own[1:])]
    turnover = [bar["volume"] * bar["close"] for bar in own]
    previous_mean = statistics.mean(turnover[:-1])
    # The ranking comparator remains observable even when no turnover feature is available.
    volume_change = turnover[-1] / previous_mean - 1 if previous_mean else None
    return [*relative, statistics.pstdev(changes), volume_change], max(bar["published_at"] for bar in own + peer)


def _roll_up(section, parents):
    """Merge child moments into their technology parent without another member or minute scan."""
    for child, parent in sorted(parents.items()):
        source = section.get(child)
        if source is None:
            continue
        target = section.setdefault(parent, t1_samples._Summary())
        total = target.daily_count + source.daily_count
        if source.daily_count:
            delta = source.daily_mean - target.daily_mean
            target.daily_m2 += source.daily_m2 + delta ** 2 * target.daily_count * source.daily_count / total
            target.daily_mean += delta * source.daily_count / total
        target.daily_count = total
        target.advancing += source.advancing
        target.members += source.members
        target.minute_count += source.minute_count
        target.minute_return += source.minute_return
        target.minute_vol += source.minute_vol
        target.released = max(target.released, source.released)


def prepare_t2(root, *, cutoff=data.HARD_STOP, block_size=2048):
    """Construct one industry row per scheduled decision, retaining observable missingness."""
    if block_size < 1:
        raise ValueError("T2 block_size must be positive")
    root = safe_child(root)
    daily, limit, identity, parts, sectors, available, _ = _inputs(root, cutoff)
    loaded, _, sessions, members, prices = data._load(root, limit, account_fields=False)
    if loaded != daily:
        raise ValueError("Frozen daily delivery changed while preparing T2")
    days = sorted(sessions)
    first, final = daily["first_decision"], daily["last_decision"]
    if first not in sessions or final not in sessions or first > final or len(days) < 6 or final > days[-6]:
        raise ValueError("Calendar does not cover T2 decisions and their five-session horizons")
    indices = [i for i in range(days.index(first), days.index(final) + 1) if sessions[days[i]][2] >= available]
    if not indices:
        raise ValueError("No eligible T2 decision after the hierarchy becomes available")
    sector_order = sorted(sectors)
    codes = {sector: [float(key == sector) for key in sector_order] for sector in sector_order}
    parents = {sector: spec["parent"] for sector, spec in sectors.items() if spec["level"] == "tech_subindustry"}
    panels = t1_samples._panels(indices, days, sessions, members, prices, parts, limit, block_size)
    rows = []
    for i in indices:
        day = days[i]
        clock = sessions[day][2]
        section = panels.pop(day)
        section.pop(None, None)
        if section.keys() - sectors.keys():
            raise ValueError("PIT member has a benchmark missing from the frozen T2 hierarchy")
        _roll_up(section, parents)
        for sector in sector_order:
            parent = sectors[sector]["parent"]
            panel = section.get(sector) or t1_samples._Summary()
            row = dict(asset=sector, benchmark=parent, sample_id=f"T2|{sector}|{clock}", target="T2",
                       unit="return", decision_at=clock, available_at=sessions[days[i+1]][0],
                       end_at=sessions[days[i+5]][1], clock="daily_close_plus_five_minutes", horizon="5_sessions",
                       delivery_id=identity, feature_version=FEATURE_VERSION, label_version=LABEL_VERSION,
                       features=None, features_available_at=None, simple_baseline=None, missing_reason="",
                       y=None, own_return=None, parent_return=None, label_available_at=None, label_missing_reason="",
                       member_count=panel.members, minute_member_count=panel.minute_count)
            try:
                daily_features, released = _daily_features(prices, sector, parent, days, i, clock)
                row["simple_baseline"] = daily_features[1]
                if daily_features[-1] is None:
                    raise LookupError("zero historical dollar-volume denominator")
                row.update(features=[*daily_features, *panel.features(), 1.0, *codes[sector]],
                           features_available_at=max(released, panel.released, available))
            except LookupError as error:
                row["missing_reason"] = str(error)
            try:
                own_start, own_end, peer_start, peer_end = (
                    data._initial(prices, asset, days[j])
                    for asset in (sector, parent) for j in (i+1, i+5))
                maturity = max(bar["published_at"] for bar in (own_start, own_end, peer_start, peer_end))
                if maturity[:10] >= limit:
                    raise LookupError("label immature at development cutoff")
                start, end = own_start["tri_open"], own_end["tri_close"]
                parent_start, parent_end = peer_start["tri_open"], peer_end["tri_close"]
                row.update(own_return=labels.total_return(start, end),
                           parent_return=labels.total_return(parent_start, parent_end),
                           y=labels.sector_return(start, end, parent_start, parent_end),
                           label_available_at=maturity)
            except LookupError as error:
                row["label_missing_reason"] = str(error)
            rows.append(row)
    return rows

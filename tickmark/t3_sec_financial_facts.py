"""Read targeted consolidated monetary facts from one SEC XBRL instance."""

from __future__ import annotations

from collections import Counter
from datetime import date
from decimal import Decimal
from io import StringIO
import re
from xml.etree import ElementTree as ET


_INSTANCE = "{http://www.xbrl.org/2003/instance}"
_XSI_NIL = "{http://www.w3.org/2001/XMLSchema-instance}nil"
_CIK_SCHEMES = {"http://www.sec.gov/CIK", "https://www.sec.gov/CIK"}
_ISO_CURRENCY = "http://www.xbrl.org/2003/iso4217"

_US_GAAP = re.compile(r"https?://(?:fasb[.]org|xbrl[.]us)/us-gaap/[0-9]{4}(?:-[0-9]{2}-[0-9]{2})?")
_IFRS = re.compile(r"https?://xbrl[.]ifrs[.]org/taxonomy/[0-9]{4}-[0-9]{2}-[0-9]{2}/ifrs-full")
_CIK = re.compile(r"[0-9]{1,10}")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:[.][0-9]*)?|[.][0-9]+)")
_XML_DECLARATIONS = re.compile(r"<!DOCTYPE|<!ENTITY", re.IGNORECASE)

_GAAP_INSTANT = {
    "Assets",
    "CommercialPaper",
    "DebtCurrent",
    "Liabilities",
    "LiabilitiesAndStockholdersEquity",
    "LiabilitiesCurrent",
    "LongTermDebtAndCapitalLeaseObligationsCurrent",
    "LongTermDebtAndFinanceLeaseObligationsCurrent",
    "LongTermDebtCurrent",
    "ShortTermBorrowings",
    "ShortTermDebtCurrent",
    "StockholdersEquity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
}
_GAAP_DURATION = {
    "NetCashProvidedByUsedInOperatingActivities",
    "NetIncomeLoss",
    "ProfitLoss",
}
_IFRS_INSTANT = {
    "Assets",
    "CurrentBorrowings",
    "CurrentLiabilities",
    "CurrentPortionOfNoncurrentBorrowings",
    "Equity",
    "EquityAndLiabilities",
    "Liabilities",
}
_IFRS_DURATION = {
    "CashFlowsFromUsedInOperatingActivities",
    "NetCashFlowsFromUsedInOperatingActivities",
    "ProfitLoss",
}


def _instance(payload: bytes) -> tuple[ET.Element, set[ET.Element]]:
    # SEC instances are UTF-8. Reject declarations before handing text to the
    # parser so neither internal entity expansion nor external DTDs are used.
    xml = payload.decode("utf-8-sig")
    if "\x00" in xml or _XML_DECLARATIONS.search(xml):
        raise ValueError("Unsupported declaration in SEC XBRL instance")
    scopes: list[dict[str, str]] = [{}]
    pending: dict[str, str] = {}
    dollar_measures: set[ET.Element] = set()
    parsed = ET.iterparse(StringIO(xml), events=("start-ns", "start", "end"))
    for event, node in parsed:
        if event == "start-ns":
            prefix, namespace = node
            pending[prefix] = namespace
        elif event == "start":
            scopes.append(scopes[-1] | pending if pending else scopes[-1])
            pending.clear()
        else:
            scope = scopes.pop()
            if node.tag == _INSTANCE + "measure" and not len(node):
                text = (node.text or "").strip()
                prefix, separator, local = text.partition(":")
                if not separator:
                    prefix, local = "", prefix
                if scope.get(prefix) == _ISO_CURRENCY and local == "USD":
                    dollar_measures.add(node)
    if parsed.root.tag != _INSTANCE + "xbrl":
        raise ValueError("Expected an extracted SEC XBRL instance")
    return parsed.root, dollar_measures


def _date(node: ET.Element) -> str | None:
    value = (node.text or "").strip()
    if len(node) or not _DATE.fullmatch(value):
        return None
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError:
        return None


def _period(context: ET.Element, cik: int) -> tuple[str | None, str] | None:
    if [node.tag for node in context] != [_INSTANCE + "entity", _INSTANCE + "period"]:
        return None
    entity, period = context
    if [node.tag for node in entity] != [_INSTANCE + "identifier"]:
        return None
    identifier = entity[0]
    identifier_text = (identifier.text or "").strip()
    if (
        len(identifier)
        or identifier.get("scheme") not in _CIK_SCHEMES
        or not _CIK.fullmatch(identifier_text)
        or int(identifier_text) != cik
    ):
        return None

    period_tags = [node.tag for node in period]
    if period_tags == [_INSTANCE + "instant"]:
        end = _date(period[0])
        return (None, end) if end else None
    if period_tags == [_INSTANCE + "startDate", _INSTANCE + "endDate"]:
        start, end = map(_date, period)
        return (start, end) if start and end and start <= end else None
    return None


def _target_concept(tag: str, instantaneous: bool) -> bool:
    if not tag.startswith("{"):
        return False
    namespace, name = tag[1:].split("}", 1)
    if _US_GAAP.fullmatch(namespace):
        return name in (_GAAP_INSTANT if instantaneous else _GAAP_DURATION)
    if _IFRS.fullmatch(namespace):
        return name in (_IFRS_INSTANT if instantaneous else _IFRS_DURATION)
    return False


def extract(payload: bytes, issuer_cik: str) -> list[dict[str, str | None]]:
    """Return exact USD facts without imputing missing or ambiguous values.

    Each row has a Clark-notation tag, a report-period start and end, unit,
    and decimal text. An instant has no start date. The caller attaches the
    accession, disclosure time and security mapping from its source metadata.
    """
    if not _CIK.fullmatch(issuer_cik) or int(issuer_cik) == 0:
        raise ValueError("Expected the issuer's SEC CIK")
    cik = int(issuer_cik)
    root, dollar_measures = _instance(payload)
    contexts = root.findall(_INSTANCE + "context")
    context_counts = Counter(node.get("id") for node in contexts)
    periods = {
        node.get("id"): _period(node, cik)
        for node in contexts
        if node.get("id") and context_counts[node.get("id")] == 1
    }
    units = root.findall(_INSTANCE + "unit")
    unit_counts = Counter(node.get("id") for node in units)
    usd_unit_ids = {
        node.get("id")
        for node in units
        if node.get("id") and unit_counts[node.get("id")] == 1 and len(node) == 1
        and node[0] in dollar_measures
    }

    facts: dict[tuple[str, str | None, str], set[Decimal]] = {}
    for node in root:
        period = periods.get(node.get("contextRef"))
        if not period or node.get("unitRef") not in usd_unit_ids:
            continue
        start, end = period
        if (
            not _target_concept(node.tag, instantaneous=start is None)
            or node.get(_XSI_NIL, "false") not in {"false", "0"}
            or len(node)
        ):
            continue
        value = (node.text or "").strip()
        if _DECIMAL.fullmatch(value):
            facts.setdefault((node.tag, start, end), set()).add(Decimal(value))

    return [
        {
            "tag": tag,
            "start": start,
            "end": end,
            "unit": "USD",
            "value": format(next(iter(values)), "f"),
        }
        for (tag, start, end), values in facts.items()
        if len(values) == 1
    ]

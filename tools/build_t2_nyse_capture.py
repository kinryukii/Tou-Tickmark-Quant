"""Project an official NYSE BQT Trades A-feed PCAP onto the T2 closing window.

Use the XDP Common and BQT client specifications in the source receipt.
The output is a venue-specific, first-publication print series, never a SIP feed.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import io
import os
from pathlib import Path
import struct
import tempfile
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from tickmark import data, storage, t7_roster
from tickmark.layout import safe_child
from tickmark.pipeline import LAYOUT

NS = 1_000_000_000
MINUTE = 60 * NS
SOURCE = "NYSE_BQT_original_trades_at_bar_end"
HEADER = struct.Struct("<HBBIII")
PCAP = struct.Struct("<IIII")


def symbols_for_day(root, day):
    session = t7_roster.load(root, day, day).sessions[day]
    if session.exclusion:
        raise ValueError("No admitted roster for this session: " + session.exclusion)
    clock = (session.close_at + timedelta(minutes=5)).isoformat()
    table = storage.read(safe_child(root, "T2", "universe-proxy-v1.json"))
    row_groups = defaultdict(list)
    year = day[:4]
    prefix = year + "-01-01_" + year + "-12-31_" + year + "-12-31.parquet"
    part, = [p for p in table["partitions"] if Path(p["path"]).name == prefix]
    path = safe_child(root, "T2", part["path"])
    if storage.file_hash(path) != part["sha256"]:
        raise ValueError("PIT sector membership partition changed")
    fields = ["asset", "membership_id", "valid_from", "valid_to", "published_at", "benchmark"]
    for row in ds.dataset(path, format="parquet").to_table(columns=fields).to_pylist():
        row["published_at"] = data._stamp(row["published_at"])
        row["valid_from"], row["valid_to"] = map(data._day, (row["valid_from"], row["valid_to"]))
        row_groups[row["asset"]].append(row)
    out = {}
    for symbol, member in session.assets.items():
        known = data._membership(row_groups[member["asset"]], day, clock)
        if known is not None:
            out[symbol] = (member["asset"], known["benchmark"], "member")
    hierarchy = storage.read(safe_child(root, "t2-sector-hierarchy-v1.json"))
    start = max(data._stamp(hierarchy["published_at"]),
                data._stamp(hierarchy.get("effective_at", hierarchy["published_at"])))
    if clock < start:
        raise ValueError("Hierarchy unavailable at decision")
    for symbol, spec in hierarchy["sectors"].items():
        out[symbol] = (symbol, spec["parent"], "sector_etf")
    out["SPY"] = ("SPY", "SPY", "parent_etf")
    return out, int(session.close_at.timestamp()) * NS, part["sha256"]


def packets(stream, day, archive_lo, archive_hi):
    if stream.read(24) != bytes.fromhex("4d3cb2a1020004000000000000000000ffff000001000000"):
        raise ValueError("Expected nanosecond little-endian Ethernet PCAP")
    while header := stream.read(16):
        sec, nano, size, wire = PCAP.unpack(header)
        cap = sec * NS + nano
        if not archive_lo <= cap <= archive_hi or nano >= NS or wire != size or size > 65535:
            raise ValueError("Packet outside the declared capture or incomplete frame: " + day)
        frame = stream.read(size)
        if len(frame) != size:
            raise ValueError("Truncated frame")
        ip = 14
        while frame[ip-2:ip] in (b"\x81\x00", b"\x88\xa8"):
            ip += 4
        if frame[ip-2:ip] != b"\x08\x00" or frame[ip+9] != 17:
            continue
        udp = ip + 4 * (frame[ip] & 15)
        length = int.from_bytes(frame[udp+4:udp+6], "big")
        payload = frame[udp+8:udp+length]
        if len(payload) < HEADER.size:
            continue
        n, flag, count, seq, send_s, send_ns = HEADER.unpack_from(payload)
        if n != len(payload) or send_ns >= NS:
            raise ValueError("Incomplete or invalid XDP payload")
        channel = (frame[ip+16:ip+20], frame[udp+2:udp+4])
        yield cap, send_s * NS + send_ns, channel, flag, count, seq, payload


def project(bundle, spec, day, symbols, end):
    lo, hi = (spec[k] for k in ("declared_capture_start_unix_ns", "declared_capture_end_unix_ns"))
    begin = end - 30 * MINUTE
    names, previous, flows, bad, stats = {}, {}, defaultdict(list), set(), Counter()
    points = defaultdict(dict)
    amended = set()
    quarter = day[:4] + "Q" + str((int(day[5:7])-1)//3+1)
    with ZipFile(bundle) as z:
        info, = z.infolist()
        if info.filename != spec["inner_file"] or not (lo <= begin < end < hi):
            raise ValueError("Archive does not contain the expected session")
        with z.open(info) as raw, io.BufferedReader(raw, 2**20) as stream:
            for cap, sent, channel, flag, count, seq, payload in packets(stream, day, lo, hi):
                known = max(cap, sent)
                if flag not in (1, 11, 12):
                    continue
                prior = previous.get(channel)
                if prior and prior[0] <= end and known >= begin and (flag == 12 or prior[1] != seq):
                    bad.add(channel)
                previous[channel] = (known, seq + count)
                if begin - 2*MINUTE <= known <= end + 2*MINUTE:
                    times = flows[channel]
                    if not times:
                        times.extend((known, known, known, 0))
                    times[1] = max(times[1], known)
                    times[3] = max(times[3], known - times[2])
                    times[2] = known
                if flag != 11 or known > end:
                    continue
                cursor = HEADER.size
                for offset in range(count):
                    size, kind = struct.unpack_from("<HH", payload, cursor)
                    if size < 4 or cursor+size > len(payload):
                        raise ValueError("Invalid message size")
                    msg = payload[cursor:cursor+size]
                    cursor += size
                    if kind == 3:
                        index, = struct.unpack_from("<I", msg, 4)
                        symbol = msg[8:19].split(b"\x00")[0].decode("ascii").strip()
                        names[index] = (symbol, msg[24], known)
                        continue
                    if known < begin or kind not in (220, 221, 222):
                        continue
                    secs, ns, index, symbol_seq, original = struct.unpack_from("<IIIII", msg, 4)
                    if index not in names:
                        raise ValueError("Trade references an unknown symbol under this capture")
                    symbol, scale, mapped = names[index]
                    if symbol not in symbols:
                        continue
                    event = secs * NS + ns
                    if kind != 220:
                        # A bar freezes at its minute end. An amendment to an earlier minute
                        # cannot revise it. Remove a cancelled original in the still-open bar.
                        # For a correction the underlying event time is uncertain. Omit only
                        # the affected bar rather than assigning a replacement an invented time.
                        stats["amendments"] += 1
                        market_offset = 24 if kind == 221 else 40
                        market = struct.unpack_from("<H", msg, market_offset)[0]
                        key = symbol, known // MINUTE * MINUTE
                        pool = points.get(key, {})
                        if (market, original) in pool:
                            del pool[market, original]
                            stats["removed_original"] += 1
                            if kind == 222:
                                amended.add(key)
                        continue
                    if not begin <= event < end or event > known:
                        stats["outside_or_clock_skew"] += 1
                        continue
                    minute = event // MINUTE * MINUTE
                    if known >= minute+MINUTE:
                        stats["arrived_after_original_bar"] += 1
                        continue
                    at = 24
                    trade_id = original
                    price, qty = struct.unpack_from("<II",msg,at)
                    a,b,c,d = msg[at+8:at+12]
                    if a not in b"@ " or b not in b" F" or c != 32 or d not in b" @EI" or not price or not qty:
                        continue
                    market = struct.unpack_from("<H",msg,at+12)[0]
                    row = (event, symbol_seq, price/(10**scale), qty, sent, cap, mapped)
                    pool = points[symbol,minute]
                    if (market,trade_id) in pool:
                        raise ValueError("Duplicate original print in a minute")
                    pool[market,trade_id] = row
                if cursor != len(payload):
                    raise ValueError("XDP message count did not cover the packet")
    verified = len(flows) == 1 and not bad and all(
        t[0] <= begin and t[1] >= end and t[3] < 3*NS for t in flows.values())
    rows = []
    for (symbol,minute), pool in sorted(points.items()):
        if not pool or (symbol,minute) in amended:
            continue
        records = sorted(pool.values(), key=lambda r:(r[0],r[1]))
        prices = [r[2] for r in records]
        asset, benchmark, role = symbols[symbol]
        rows.append(dict(ts=datetime.fromtimestamp(minute//NS,timezone.utc),session=day,cusip=asset,
                         quarter=quarter,source=SOURCE,open=prices[0],high=max(prices),low=min(prices),
                         close=prices[-1],volume=sum(r[3] for r in records),
                         ticker=symbol,benchmark=benchmark,role=role,trade_count=len(records),
                         max_send_ns=max(r[4] for r in records),max_capture_ns=max(r[5] for r in records),
                         max_mapping_ns=max(r[6] for r in records)))
    if not rows:
        raise ValueError("No admitted closing-window prints")
    stats["bars_with_ambiguous_corrections"] = len(amended)
    count = Counter((r["role"],r["cusip"]) for r in rows)
    diagnostics = dict(sequence_complete=verified, observed_channels=len(flows), gap_channels=len(bad),
                       max_interpacket_gap_ns=max((v[3] for v in flows.values()),default=None),
                       bars=len(rows), complete_30_by_role=dict(Counter(role for (role,_),n in count.items() if n==30)),
                       filters=dict(stats), archive_crc32=f"{info.CRC:08x}")
    return rows,diagnostics


def main(day):
    root = LAYOUT.data
    folder = safe_child(root,"T2","nyse-bqt-capture")
    receipt = safe_child(folder,"source-receipt.json")
    source = storage.read(receipt)
    chosen, = [s for s in source["days"] if s["session"] == day]
    day = data._day(day)
    if day >= data.HARD_STOP or chosen["declared_capture_end_unix_ns"] >= int(
            datetime.fromisoformat(data.HARD_STOP+"T00:00:00+00:00").timestamp())*NS:
        raise ValueError("Capture exceeds development cutoff")
    zip_path = safe_child(folder, chosen["source_zip"])
    if zip_path.stat().st_size != chosen["compressed_bytes"]:
        raise ValueError("Incomplete source archive")
    symbols, close, membership_hash = symbols_for_day(root, day)
    chosen_id = storage.file_hash(zip_path)
    code = storage.file_hash(Path(__file__))
    file = safe_child(folder,day+".parquet")
    if (chosen.get("sha256")==chosen_id and chosen.get("tool_sha256")==code
            and chosen.get("membership_sha256")==membership_hash and file.is_file()
            and storage.file_hash(file)==chosen.get("window_sha256")):
        print(day,"reused verified projection")
        return
    rows,details = project(zip_path,chosen,day,symbols,close)
    with tempfile.NamedTemporaryFile(dir=folder,suffix=".tmp",delete=False) as handle:
        stage=Path(handle.name)
    try:
        pq.write_table(pa.Table.from_pylist(rows),stage,compression="zstd",row_group_size=512)
        digest=storage.file_hash(stage)
        if file.exists() and storage.file_hash(file)!=digest:
            raise ValueError("Existing verified projection differs; version separately")
        if not file.exists():
            os.rename(stage,file)
    finally:
        stage.unlink(missing_ok=True)
    chosen.update(full_archive_verified=True,sha256=chosen_id,window_file=file.name,
                  window_sha256=digest,tool_sha256=code,membership_sha256=membership_hash,
                  source_window_usable=details["sequence_complete"],diagnostics=details)
    source.update(status="three_real_capture_days_projected" if all(d["full_archive_verified"]
                  for d in source["days"]) else "partially_projected",trainable=False,
                  scope_of_projection="Original regular/ISO/automatic/odd-lot prints on NYSE BQT. "
                  "PIT symbol/sector join. Exchange event time determines the minute. "
                  "Only packets published and captured strictly before that minute ends enter its bar. "
                  "Later notices cannot revise closed bars. Projected volume is venue/condition-specific. "
                  "No carry-forward or artificial zeros. The shared daily delivery and training cohort are separate.",
                  tool="tools/build_t2_nyse_capture.py")
    storage.atomic_write(receipt,source)
    print(day,details,flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("session")
    main(parser.parse_args().session)

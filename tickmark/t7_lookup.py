"""Look up selected symbols in an official AlgoSeek day ZIP using bounded HTTPS ranges."""
import hashlib
import io
import re
import struct
import threading
import time
import zipfile
import zlib
from datetime import date
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from . import t7_sip

END = struct.Struct("<4s4H2IH")
LOCAL = struct.Struct("<4s5H3I2H")
FOLDER = "483hqdjokj5pmk6t72z0n"
MAX_SOURCE = 128 << 20
MAX_CENTRAL = 256 << 10
MAX_MEMBER = 1 << 20


class QueryBudget:
    """Share one byte, request and retry budget across all threads and days."""
    def __init__(self, max_bytes, max_requests, max_retries=2):
        if any(type(n) is not int or n < 0 for n in (max_bytes, max_requests, max_retries)):
            raise ValueError("Nonnegative integer query limits required")
        self.max_bytes, self.max_requests, self.max_retries = max_bytes, max_requests, max_retries
        self.bytes_used = self.requests = self.retries = self._reserved = 0
        self._lock = threading.Lock()

    def _take(self, key, limit):
        with self._lock:
            n = getattr(self, key)
            if n >= limit:
                raise ValueError("T7 lookup budget exhausted: " + key)
            setattr(self, key, n + 1)

    def _reserve(self, n):
        with self._lock:
            if self.bytes_used + self._reserved + n > self.max_bytes:
                raise ValueError("T7 lookup budget exhausted: bytes")
            self._reserved += n

    def _settle(self, n, used):
        with self._lock:
            self._reserved -= n
            self.bytes_used += used


class _ManualRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _host(url):
    target = urlsplit(url)
    host = target.hostname or ""
    if (target.scheme != "https" or target.port not in (None, 443) or target.username is not None
            or target.password is not None or target.fragment or not (
                host in {"www.dropbox.com", "dropbox.com", "dl.dropboxusercontent.com"}
                or host.endswith(".dl.dropboxusercontent.com"))):
        raise ValueError("Unapproved T7 source destination")
    return target


def _source_url(url, day):
    target = _host(url)
    stamp = date.fromisoformat(day)
    route = rf"/scl/fo/{FOLDER}/[A-Za-z0-9_-]+/{stamp.year}/{stamp:%Y%m%d}\.zip"
    query = parse_qs(target.query)
    if (not t7_sip.MIN_DAY <= day <= t7_sip.LAST_DAY or day != stamp.isoformat()
            or target.hostname != "www.dropbox.com" or not re.fullmatch(route, target.path)
            or query.get("dl") != ["1"] or not query.get("rlkey")):
        raise ValueError("URL must identify the requested approved AlgoSeek trading day")


def _fetch(url, spec, n, budget, stats, identity, opener):
    while True:
        used = 0
        budget._reserve(n)
        try:
            current = url
            for hop in range(5):
                _host(current)
                budget._take("requests", budget.max_requests)
                stats["http_requests"] += 1
                req = Request(current, headers={"Range": "bytes=" + spec, "Accept-Encoding": "identity",
                                                "User-Agent": "Mozilla/5.0"})
                try:
                    response = opener.open(req, timeout=25)
                except HTTPError as exc:
                    with exc:
                        if exc.code in {301, 302, 303, 307, 308} and exc.headers.get("Location"):
                            current = urljoin(current, exc.headers["Location"])
                            continue
                        if exc.code in {429, 500, 502, 503, 504}:
                            raise ConnectionError(f"Transient HTTP {exc.code}") from exc
                        raise ValueError(f"T7 source returned HTTP {exc.code}") from exc
                with response:
                    if response.status != 206:
                        raise ValueError(f"T7 needs HTTP 206; closed HTTP {response.status} without reading")
                    h = response.headers
                    cr = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", h.get("Content-Range", ""))
                    if not cr or h.get("Content-Encoding", "identity").lower() != "identity":
                        raise ValueError("Invalid Content-Range or HTTP transfer encoding")
                    lo, hi, size = map(int, cr.groups())
                    expected_lo = size - n if spec.startswith("-") else int(spec.split("-")[0])
                    if not (0 <= lo == expected_lo <= hi < size <= MAX_SOURCE and hi-lo+1 == n
                            and h.get("Content-Length") == str(n)):
                        raise ValueError("Source range or response length mismatch")
                    version = (size, h.get("ETag"), h.get("Last-Modified"))
                    if identity and identity[0] != version:
                        raise ValueError("Day ZIP changed between HTTP ranges")
                    if not identity:
                        identity.append(version)
                    out = bytearray()
                    while used < n:
                        try:
                            block = response.read(min(n - used, 64 << 10))
                        except IncompleteRead as exc:
                            used += len(exc.partial)
                            raise ConnectionError("Truncated ZIP range") from exc
                        if not block:
                            raise ConnectionError("Incomplete ZIP range")
                        used += len(block)
                        out.extend(block)
                    return bytes(out)
            raise ValueError("Too many redirects for a ZIP range")
        except (URLError, TimeoutError, ConnectionError):
            budget._take("retries", budget.max_retries)
            stats["retries"] += 1
            time.sleep(0.25)
        finally:
            budget._settle(n, used)
            stats["network_bytes"] += used


def _directory(read, identity):
    end = END.unpack(read("-22", END.size))
    sig, disk, cd_disk, n_disk, count, length, offset, comment = end
    if (sig != b"PK\x05\x06" or disk or cd_disk or comment or n_disk != count
            or not 0 < count <= 2048 or not 0 < length <= MAX_CENTRAL
            or offset + length + END.size != identity[0][0]):
        raise ValueError("Expected a bounded single-disk day ZIP with no comment")
    central = read(f"{offset}-{offset + length - 1}", length)
    image = central + END.pack(sig, 0, 0, count, count, length, 0, 0)
    records = {}
    pos = 0
    with zipfile.ZipFile(io.BytesIO(image)) as directory:
        infos = directory.infolist()
        if len(infos) != count:
            raise ValueError("Central directory entry count mismatch")
        for item in infos:
            if central[pos:pos+4] != b"PK\x01\x02" or item.header_offset in records:
                raise ValueError("Invalid or overlapping central entries")
            n = 46 + sum(struct.unpack_from("<3H", central, pos + 28))
            records[item.header_offset] = central[pos:pos+n]
            pos += n
    if pos != length:
        raise ValueError("Invalid central directory entry lengths")
    limits = sorted([*records, offset])
    if limits[0] != 0 or limits[-1] != offset:
        raise ValueError("Unexpected source member offsets")
    ends = dict(zip(limits[:-1], limits[1:]))
    return image, records, ends


def query_day(url, day, tickers, *, budget, expected_sha256=None, expected_size=None, direct=False, _opener=None):
    """Return an in-memory day ZIP and verifiable source and per-member digests."""
    _source_url(url, day)
    wanted = list(tickers)
    if (not wanted or len(set(wanted)) != len(wanted) or len(wanted) > 256 or
            any(not re.fullmatch(r"[A-Z0-9][A-Z0-9._-]{0,20}", s) for s in wanted)):
        raise ValueError("Expected distinct canonical T7 symbols")
    expected = expected_sha256 or {}
    if not set(expected) <= set(wanted) or any(not re.fullmatch(r"[0-9a-f]{64}", s) for s in expected.values()):
        raise ValueError("Invalid expected member SHA256")
    opener = _opener or build_opener(_ManualRedirect)
    stats = {"http_requests": 0, "network_bytes": 0, "retries": 0}
    identity = []

    endpoint = urlsplit(url)._replace(netloc="dl.dropboxusercontent.com").geturl() if direct else url

    def read(spec, n):
        data = _fetch(endpoint, spec, n, budget, stats, identity, opener)
        if expected_size is not None and identity[0][0] != expected_size:
            raise ValueError("Unexpected day ZIP size")
        return data

    directory, records, ends = _directory(read, identity)
    with zipfile.ZipFile(io.BytesIO(directory)) as z:
        available = t7_sip._inner(z, day)
    missing = sorted(set(wanted) - set(available))
    if set(missing) & set(expected):
        raise ValueError("Expected member missing from the source")
    output = io.BytesIO()
    new_central = bytearray()
    members = {}
    for ticker in wanted:
        if ticker not in available:
            continue
        item = available[ticker]
        start = item.header_offset
        length = ends[start] - start
        if (not 0 < item.compress_size <= MAX_MEMBER or not 30 <= length <= item.compress_size + 65536
                or item.compress_type not in (0, 8) or item.flag_bits & 1):
            raise ValueError("Unapproved ZIP member size or compression")
        buf = read(f"{start}-{start + length - 1}", length)
        local = LOCAL.unpack_from(buf)
        head = LOCAL.size + local[-2] + local[-1]
        name = buf[LOCAL.size:LOCAL.size+local[-2]].decode("ascii")
        if (local[0] != b"PK\x03\x04" or name != item.filename or local[2] != item.flag_bits
                or local[3] != item.compress_type or head + item.compress_size > length):
            raise ValueError("Local ZIP header does not match its central entry")
        record = records[start]
        new_central.extend(record[:42] + struct.pack("<I", output.tell()) + record[46:])
        output.write(buf)
        members[ticker] = {"name": name, "offset": start, "compressed_bytes": item.compress_size,
                           "bytes": item.file_size, "crc32": f"{item.CRC:08x}"}
    central_offset = output.tell()
    output.write(new_central)
    output.write(END.pack(b"PK\x05\x06", 0, 0, len(members), len(members), len(new_central), central_offset, 0))
    mini = output.getvalue()
    with zipfile.ZipFile(io.BytesIO(mini)) as z:
        for ticker, member in members.items():
            payload = z.read(member["name"])
            digest = hashlib.sha256(payload).hexdigest()
            if (len(payload) != member["bytes"] or f"{zlib.crc32(payload):08x}" != member["crc32"]
                    or ticker in expected and digest != expected[ticker]):
                raise ValueError("Selected ZIP member checksum or size mismatch")
            member["sha256"] = digest
    size, etag, modified = identity[0]
    return mini, dict(stats, url=url, day=day, source_size=size, etag=etag, last_modified=modified,
                      members=members, missing=missing, mini_sha256=hashlib.sha256(mini).hexdigest())
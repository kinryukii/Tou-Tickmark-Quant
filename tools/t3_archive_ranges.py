"""Column-bounded access to the two fixed, public, historical SEC dataset mirrors."""
from datetime import date
import hashlib
import io
import re
import struct
import time

import pyarrow.parquet as pq
import requests

from tickmark import data, pipeline, storage
from tickmark.layout import safe_child

PIN = 'a9ace4083d364415e6e558c3514d9e6aa3519519'
BASE = 'https://huggingface.co/datasets/trader298/sec-nport/resolve/' + PIN + '/'
INDEX = 'https://huggingface.co/datasets/DenyTranDFW/SEC_Master_Index_Files_Lists/resolve/558983063589e777975b41f07023262999f56b3a/'
YEARS = tuple(str(year) for year in range(2019, 2026))
CUTOFF = '2026-01-01'
QUARTERS = tuple(f'{y}Q{q}' for y in range(2019, 2026) for q in range(1, 5) if (y, q) >= (2019, 4))


def bounds(part):
    if part not in QUARTERS or data.HARD_STOP != CUTOFF or pipeline.CUTOFF != CUTOFF:
        raise ValueError('Only approved completed development quarters')
    y, q = int(part[:4]), int(part[5:])
    return date(y, q * 3 - 2, 1).isoformat(), date(y + q // 4, q % 4 * 3 + 1, 1).isoformat()


class Source:
    def __init__(self):
        self.session = requests.Session()
        self.reads = self.size = 0

    def chunk(self, link, start, end=None):
        if not link.startswith((BASE, INDEX)) or (end is None) != (start < 0):
            raise ValueError('Unexpected archive request')
        header = str(start) if end is None else f'{start}-{end - 1}'
        for attempt in range(4):
            pause = 1 << attempt
            try:
                with self.session.get(link, headers={'Range': 'bytes=' + header, 'Accept-Encoding': 'identity'},
                                      stream=True, timeout=(10, 45)) as r:
                    if r.status_code in (429, 503):
                        pause = max(pause, int(r.headers.get('Retry-After', 10)))
                    elif r.status_code == 206:
                        match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', r.headers.get('Content-Range', ''))
                        if not match:
                            raise ValueError('Missing archive byte boundaries')
                        a, b, n = map(int, match.groups())
                        if (a, b + 1) != ((max(n + start, 0), n) if end is None else (start, end)):
                            raise ValueError(f'Wrong range: {header} {(a,b,n)}')
                        buf = r.raw.read(b - a + 2)
                        if len(buf) == b - a + 1:
                            self.reads += 1
                            self.size += len(buf)
                            return n, buf
                    elif r.status_code < 500:
                        raise ValueError(f'Archive status {r.status_code}: {link}')
            except (requests.RequestException, OSError):
                pass
            if attempt < 3:
                time.sleep(pause)
        raise OSError(f'Archive range failed: {link} {header}')


class Columns(io.RawIOBase):
    """Serve only preselected chunks to PyArrow. No full-file fallback or local raw cache."""
    def __init__(self, source, role, part):
        self.source, self.role = source, role
        if role == 'MASTER':
            if part not in YEARS or data.HARD_STOP != CUTOFF or pipeline.CUTOFF != CUTOFF:
                raise ValueError('Unexpected EDGAR index year')
            self.link = INDEX + f'{part}/{part}.parquet'
        else:
            bounds(part)
            if role not in ('SUBMISSION', 'REGISTRANT', 'FUND_REPORTED_INFO', 'FUND_REPORTED_HOLDING'):
                raise ValueError('Unexpected SEC role')
            self.link = BASE + f'{role}/year={part[:4]}/quarter={part[5:]}/data.parquet'
        self.size, tail = source.chunk(self.link, -32768)
        length = 8 + struct.unpack('<I', tail[-8:-4])[0]
        if tail[-4:] != b'PAR1' or not 8 < length <= min(16 << 20, self.size - 4):
            raise ValueError('Unexpected footer or archive version')
        if length > len(tail):
            _, tail = source.chunk(self.link, -length)
        self.meta = pq.read_metadata(io.BytesIO(b'PAR1' + tail[-length:]))
        self.footer = hashlib.sha256(tail[-length:]).hexdigest()
        self.buffers, self.pos = [], 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = [0, self.pos, self.size][whence] + offset
        return self.pos

    def read(self, n=-1):
        for lo, hi, buf in self.buffers:
            if lo <= self.pos and 0 <= n <= hi - self.pos:
                start = self.pos - lo
                self.pos += n
                return buf[start:start + n]
        raise ValueError(f'Unplanned read {self.role} {self.pos} {n}')

    def col(self, i, name):
        return self.meta.row_group(i).column(self.meta.schema.names.index(name))

    def ranges(self, i, names):
        blocks = []
        for name in names:
            c = self.col(i, name)
            start = min(c.dictionary_page_offset or c.data_page_offset, c.data_page_offset)
            blocks.append((start, start + c.total_compressed_size))
        out = []
        for start, stop in sorted(blocks):
            if out and start == out[-1][1]:
                out[-1] = (out[-1][0], stop)
            else:
                out.append((start, stop))
        return out

    def group(self, i, names):
        self.buffers = [(a, b, self.source.chunk(self.link, a, b)[1]) for a, b in self.ranges(i, names)]
        try:
            with pq.ParquetFile(self, metadata=self.meta, pre_buffer=False) as reader:
                return reader.read_row_group(i, columns=names, use_threads=False)
        finally:
            self.buffers.clear()

    def rows(self, names):
        for i in range(self.meta.num_row_groups):
            yield from self.group(i, names).to_pylist()


def as_date(value):
    return date.fromisoformat(str(value)[:10]).isoformat()


def verified(dest, key, part):
    meta = storage.read(safe_child(dest, 'manifest.json'))
    path = safe_child(dest, 'rows.json')
    if meta['key'] != key or meta['part'] != part or meta['sha256'] != storage.file_hash(path):
        raise ValueError(f'Changed fund partition {part}')
    return meta


def publish(dest, key, part, make, *, origin=BASE):
    def build(temp):
        source = Source()
        try:
            rows, provenance = make(source, part)
            storage.write(temp / 'rows.json', rows)
            storage.write(temp / 'manifest.json', dict(key=key, part=part, rows=len(rows),
                          sha256=storage.file_hash(temp / 'rows.json'), archive=origin, sources=provenance,
                          requests=source.reads, download_bytes=source.size, code=storage.file_hash(__file__)))
        finally:
            source.session.close()
    fresh = storage.publish(dest, build)
    return verified(dest, key, part), fresh

"""Read-only zarr store over a ``ZIP_STORED`` archive, lock-free, local or in a bucket.

zarr's ``ZipStore`` serialises every read behind one lock and goes through
``zipfile`` for each member, so a cell's chunk reads run one at a time. For a
stored (uncompressed) zip every member is a plain byte range of the file, so
this store resolves keys to ``(offset, size)`` once -- from the
``.zipindex.json`` member written by :mod:`bench.zarr_compact`, or by reading
local headers -- and serves reads with ``os.pread`` from worker threads, like
``LocalStore`` does for files.

For a gs:// or s3:// URI it uses obstore (Rust ``object_store``): the last
1 MiB of the object is fetched once (central directory + index, usually one
GET), then every key is a ranged GET, and batched reads use
``obstore.get_ranges_async``, which coalesces nearby ranges.
"""
from __future__ import annotations

import asyncio
import json
import os
import struct
import zipfile
from collections.abc import AsyncIterator, Iterable

from zarr.abc.store import ByteRequest, OffsetByteRequest, RangeByteRequest, Store, SuffixByteRequest
from zarr.core.buffer import Buffer, BufferPrototype

ZIP_INDEX = ".zipindex.json"


class _TailFile:
    """Minimal read-only file object over a remote object for ``zipfile``:
    serves reads from a cached tail block, falling back to ranged GETs."""

    def __init__(self, store, key: str, tail: int = 2 << 20):
        import obstore

        self._obs, self._store, self._key = obstore, store, key
        # one suffix-range GET: no HEAD needed, the response carries the size
        r = obstore.get(store, key, options={"range": {"suffix": tail}})
        self._tail = bytes(r.bytes())
        self._t0 = r.range[0]
        self.size = r.meta["size"]
        self._pos = 0

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, pos, whence=0):
        self._pos = {0: pos, 1: self._pos + pos, 2: self.size + pos}[whence]
        return self._pos

    def read(self, n=-1):
        end = self.size if n is None or n < 0 else min(self.size, self._pos + n)
        if self._pos >= self._t0:
            b = self._tail[self._pos - self._t0:end - self._t0]
        else:
            b = bytes(self._obs.get_range(self._store, self._key, start=self._pos, end=end))
        self._pos = end
        return b


def _index_from_comment(tail: bytes, read_range) -> dict[str, tuple[int, int]] | None:
    """Fast path: the compactor stores "zipindex:<offset>:<size>" as the archive
    comment, so the index is found from the end-of-central-directory record
    without parsing the central directory. ``tail`` = last bytes of the file,
    ``read_range(start, end)`` reads any other range."""
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0 or len(tail) - eocd < 22:
        return None
    n_comment = struct.unpack("<H", tail[eocd + 20:eocd + 22])[0]
    comment = tail[eocd + 22:eocd + 22 + n_comment]
    if not comment.startswith(b"zipindex:"):
        return None
    off, size = (int(x) for x in comment[9:].split(b":"))
    return {k: (int(o), int(n)) for k, (o, n) in json.loads(read_range(off, off + size)).items()}


def read_zip_index(path: str, fh=None) -> dict[str, tuple[int, int]]:
    """{member: (data_offset, size)} for a ZIP_STORED archive (local path, or
    any seekable file object ``fh``)."""
    import contextlib

    if fh is None:
        with open(path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            t0 = max(0, size - 65558)
            tail = os.pread(f.fileno(), size - t0, t0)
            ix = _index_from_comment(tail, lambda a, b: os.pread(f.fileno(), b - a, a))
    else:
        ix = _index_from_comment(fh._tail, lambda a, b: (fh.seek(a), fh.read(b - a))[1]) \
            if hasattr(fh, "_tail") else None
    if ix is not None:
        return ix
    with (contextlib.nullcontext(fh) if fh is not None else open(path, "rb")) as fh, zipfile.ZipFile(fh) as zf:
        infos = {i.filename: i for i in zf.infolist() if not i.is_dir()}
        for i in infos.values():
            if i.compress_type != zipfile.ZIP_STORED:
                raise ValueError(f"{path}: member {i.filename} is compressed; expected ZIP_STORED")
        ix = infos.pop(ZIP_INDEX, None)
        if ix is not None:
            raw = json.loads(zf.read(ix))
            return {k: (int(o), int(n)) for k, (o, n) in raw.items() if k in infos}
        out = {}
        for name, i in infos.items():
            fh.seek(i.header_offset)
            n_name, n_extra = struct.unpack("<HH", fh.read(30)[26:30])
            out[name] = (i.header_offset + 30 + n_name + n_extra, i.file_size)
        return out


class IndexedZipStore(Store):
    supports_writes = False
    supports_deletes = False
    supports_partial_writes = False
    supports_listing = True

    def __init__(self, path: str, read_only: bool = True) -> None:
        super().__init__(read_only=True)
        self.path = str(path)
        self._index: dict[str, tuple[int, int]] | None = None
        self._fd: int | None = None
        self._remote = "://" in self.path
        self._obs = None

    def _sync_open(self) -> None:
        if self._index is None:
            if self._remote:
                from bench import fsutil

                self._obs, self._key = fsutil.obstore_for(self.path)
                tf = _TailFile(self._obs, self._key)
                self._index = read_zip_index(self.path, fh=tf)
                self._tail, self._tail_t0 = tf._tail, tf._t0
            else:
                self._index = read_zip_index(self.path)
                self._fd = os.open(self.path, os.O_RDONLY)
        self._is_open = True

    def _span(self, key: str, byte_range: ByteRequest | None) -> tuple[int, int] | None:
        """Absolute [start, end) of ``key`` (and ``byte_range``) in the zip."""
        if self._index is None:
            self._sync_open()
        loc = self._index.get(key)
        if loc is None:
            return None
        off, size = loc
        if byte_range is None:
            start, end = 0, size
        elif isinstance(byte_range, RangeByteRequest):
            start, end = byte_range.start, min(byte_range.end, size)
        elif isinstance(byte_range, OffsetByteRequest):
            start, end = byte_range.offset, size
        elif isinstance(byte_range, SuffixByteRequest):
            start, end = max(0, size - byte_range.suffix), size
        else:
            raise TypeError(f"Unexpected byte_range, got {byte_range}.")
        return off + start, off + max(start, end)

    async def _open(self) -> None:
        self._sync_open()

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        super().close()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, IndexedZipStore) and other.path == self.path

    def __repr__(self) -> str:
        return f"IndexedZipStore({self.path!r})"

    def _read(self, key: str, byte_range: ByteRequest | None) -> bytes | None:
        span = self._span(key, byte_range)
        if span is None:
            return None
        return os.pread(self._fd, span[1] - span[0], span[0])

    async def get(self, key: str, prototype: BufferPrototype, byte_range: ByteRequest | None = None) -> Buffer | None:
        if self._remote:
            import obstore

            span = self._span(key, byte_range)
            if span is None:
                return None
            if span[1] == span[0]:
                return prototype.buffer.from_bytes(b"")
            if span[0] >= self._tail_t0:  # metadata, index: already in memory
                return prototype.buffer.from_bytes(self._tail[span[0] - self._tail_t0:span[1] - self._tail_t0])
            b = await obstore.get_range_async(self._obs, self._key, start=span[0], end=span[1])
            return prototype.buffer.from_bytes(memoryview(b))
        b = await asyncio.to_thread(self._read, key, byte_range)
        return None if b is None else prototype.buffer.from_bytes(b)

    async def get_partial_values(self, prototype: BufferPrototype,
                                 key_ranges: Iterable[tuple[str, ByteRequest | None]]) -> list[Buffer | None]:
        key_ranges = list(key_ranges)
        if not self._remote:
            return await asyncio.gather(*(self.get(k, prototype, r) for k, r in key_ranges))
        import obstore

        spans = [self._span(k, r) for k, r in key_ranges]
        want = [s for s in spans if s is not None and s[1] > s[0] and s[0] < self._tail_t0]
        got = iter(await obstore.get_ranges_async(self._obs, self._key, starts=[s[0] for s in want],
                                                 ends=[s[1] for s in want])) if want else iter(())
        out = []
        for s in spans:
            if s is None:
                out.append(None)
            elif s[1] == s[0]:
                out.append(prototype.buffer.from_bytes(b""))
            elif s[0] >= self._tail_t0:
                out.append(prototype.buffer.from_bytes(self._tail[s[0] - self._tail_t0:s[1] - self._tail_t0]))
            else:
                out.append(prototype.buffer.from_bytes(memoryview(next(got))))
        return out

    async def exists(self, key: str) -> bool:
        if self._index is None:
            self._sync_open()
        return key in self._index

    async def set(self, key: str, value: Buffer) -> None:
        raise NotImplementedError("IndexedZipStore is read-only")

    async def delete(self, key: str) -> None:
        raise NotImplementedError("IndexedZipStore is read-only")

    async def list(self) -> AsyncIterator[str]:
        if self._index is None:
            self._sync_open()
        for k in list(self._index):
            yield k

    async def list_prefix(self, prefix: str) -> AsyncIterator[str]:
        async for k in self.list():
            if k.startswith(prefix):
                yield k

    async def list_dir(self, prefix: str) -> AsyncIterator[str]:
        if self._index is None:
            self._sync_open()
        prefix = prefix.rstrip("/")
        seen = set()
        for k in self._index:
            if prefix:
                if not k.startswith(prefix + "/"):
                    continue
                k = k[len(prefix) + 1:]
            head = k.split("/")[0]
            if head and head not in seen:
                seen.add(head)
                yield head

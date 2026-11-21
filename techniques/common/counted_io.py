"""Per-query I/O and distance counting.

A QueryIO object is created INSIDE retrieve_one() for every query and thrown
away at the end, so nothing survives between queries. Every byte that leaves a
file goes through one of its read methods and is added to `bytes_read`; every
similarity computation is reported with `dist()`.

    with QueryIO() as io:
        cents = io.read(path, 0, k * 64, np.float32).reshape(k, 64)
        io.dist(k, 256)
        ...
        return result, io.bytes_read, io.dist_bytes
"""
import os

import numpy as np

DIM = 64
ROW_BYTES = DIM * 4


class QueryIO:
    def __init__(self):
        self.bytes_read = 0
        self.dist_bytes = 0
        self._files = {}
        self._pool = None              # worker threads for parallel reads (this query only)

    # -- lifetime: files are opened lazily and all closed at the end of the query
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for f in self._files.values():
            f.close()
        self._files.clear()
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None

    def _file(self, path):
        f = self._files.get(path)
        if f is None:
            f = open(path, "rb")
            self._files[path] = f
        return f

    # -- reads -------------------------------------------------------------
    def read(self, path, offset_bytes, count, dtype):
        """One contiguous read of `count` items of `dtype` starting at a byte offset."""
        f = self._file(path)
        f.seek(int(offset_bytes))
        a = np.fromfile(f, dtype=dtype, count=int(count))
        self.bytes_read += a.nbytes
        return a

    def read_all(self, path, dtype):
        """Reads a whole (small) file, e.g. a centroid file."""
        n = os.path.getsize(path) // np.dtype(dtype).itemsize
        return self.read(path, 0, n, dtype)

    def read_ranges(self, path, starts, counts, dtype):
        """Reads several item ranges [start, start+count) of one file.

        `starts` must be sorted. Adjacent ranges are merged into one read.
        Returns the items of all ranges concatenated in the given order.
        """
        starts = np.asarray(starts, dtype=np.int64)
        counts = np.asarray(counts, dtype=np.int64)
        item = np.dtype(dtype).itemsize
        parts = []
        i, n = 0, len(starts)
        while i < n:
            s, e = starts[i], starts[i] + counts[i]
            j = i + 1
            while j < n and starts[j] == e:
                e += counts[j]
                j += 1
            if e > s:
                parts.append(self.read(path, s * item, e - s, dtype))
            i = j
        if not parts:
            return np.empty(0, dtype=dtype)
        return np.concatenate(parts)

    def gather(self, path, index, dtype, item_shape=()):
        """Random reads of single items (e.g. rows by id). Counts only the items read,
        like the reference _read_rows with step > 1."""
        index = np.asarray(index, dtype=np.int64)
        item = np.dtype(dtype).itemsize * int(np.prod(item_shape, dtype=np.int64))
        total = os.path.getsize(path) // item
        mm = np.memmap(path, dtype=dtype, mode="r", shape=(total,) + tuple(item_shape))
        out = np.array(mm[index])
        del mm
        self.bytes_read += out.nbytes
        return out

    def gather_parallel(self, path, index, item_bytes, workers=8):
        """Random reads of fixed-size records, issued from several threads at once.

        Same bytes and same count as gather(); only faster on an SSD, which serves
        many outstanding requests in parallel (a memory map faults pages in one at a
        time). `index` must be sorted. Returns a (len(index), item_bytes) uint8 array.
        Each worker uses its own file handle, opened and closed inside this call."""
        index = np.asarray(index, dtype=np.int64)
        out = np.empty((len(index), item_bytes), dtype=np.uint8)
        if len(index) == 0:
            return out
        parts = np.array_split(np.arange(len(index)), min(workers, len(index)))

        def work(rows):
            with open(path, "rb", buffering=0) as f:
                for r in rows.tolist():
                    f.seek(int(index[r]) * item_bytes)
                    f.readinto(memoryview(out[r]))

        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(max_workers=workers)
        list(self._pool.map(work, parts))
        self.bytes_read += out.nbytes
        return out

    # -- distance computations ----------------------------------------------
    def dist(self, n, bytes_each):
        """n similarity computations, each using `bytes_each` bytes of vector data."""
        self.dist_bytes += int(n) * int(bytes_each)


def exact_rerank(io, db_path, ids, query, top_k, workers=None):
    """Reads the candidate rows from the raw database and returns the exact top_k ids.

    Scores are float64 dot products of the float32 rows (vectors are unit length,
    so this is cosine), counted as 256 bytes per comparison exactly like the
    reference brute force. Ties: lowest id first.
    """
    ids = np.unique(np.asarray(ids, dtype=np.int64))      # sorted, no duplicates
    if len(ids) == 0:
        return []
    if workers:
        rows = io.gather_parallel(db_path, ids, ROW_BYTES, workers).view(np.float32)
    else:
        rows = io.gather(db_path, ids, np.float32, (DIM,))
    io.dist(len(ids), ROW_BYTES)
    scores = rows.astype(np.float64) @ np.asarray(query, dtype=np.float64)
    order = np.lexsort((ids, -scores))[:top_k]
    return [int(i) for i in ids[order]]


def top_n(scores, n):
    """Indices of the n largest scores (unordered), safe when n >= len(scores)."""
    if n >= len(scores):
        return np.arange(len(scores))
    return np.argpartition(-scores, n)[:n]

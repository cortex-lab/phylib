# -*- coding: utf-8 -*-

"""EphysReader class."""


#------------------------------------------------------------------------------
# Imports
#------------------------------------------------------------------------------

import copy
import logging
from collections import OrderedDict
from functools import reduce
from math import ceil
import multiprocessing as mp
from operator import index, mul
from pathlib import Path
import sys
import threading

import numpy as np
from numpy.lib.format import (write_array_header_1_0, dtype_to_descr)
import mtscomp
from tqdm import tqdm

from .array import _index_of

logger = logging.getLogger(__name__)


# NOTE: no real need for chunking unless with mtscomp compressed datasets
DEFAULT_CHUNK_DURATION = 600.0  # seconds


EPHYS_RAW_EXTENSIONS = ('.dat', '.bin', '.raw', '.mda')
SPIKEINTERFACE_EXTENSIONS = ('.json', '.zarr')


#------------------------------------------------------------------------------
# Utils
#------------------------------------------------------------------------------

def prod(l):
    return reduce(mul, l, 1)


def _get_subitems(bounds, item):
    """Given a list of part/chunk bounds and an item passed to __getitem__(), return
    a list (part_or_chunk_idx, subitem) to be concatenated over the first axis.
    subitem is either a slice or a list/array of indices.

    https://github.com/cortex-lab/phylib/blob/master/phylib/io/array.py
    """
    if isinstance(item, slice):
        start, stop, step = item.start, item.stop, item.step
        start = start or bounds[0]
        stop = stop or bounds[-1]
        if start < 0:
            start = start % bounds[-1]
        start = min(start, bounds[-1])
        if stop < 0:
            stop = stop % bounds[-1]
        stop = min(stop, bounds[-1])
        step = step or 1
        # NOTE: only support step == 1 for now
        assert step == 1
        assert 0 <= start <= bounds[-1]
        assert 0 <= stop <= bounds[-1]
        first_chunk, last_chunk = _find_chunks(bounds, [start, stop - 1])
        out = []
        for chunk in range(first_chunk, last_chunk + 1):
            i0, i1 = bounds[chunk:chunk + 2]
            chunk_start = max(0, start - i0)
            chunk_stop = min(i1 - i0, stop - i0)
            assert chunk_start >= 0
            assert chunk_stop <= i1
            out.append((chunk, slice(chunk_start, chunk_stop, step)))
        return out
    elif isinstance(item, (list, np.ndarray)):
        item = np.asarray(item, dtype=np.int64)
        # NOTE: only support ordered lists for now
        if len(item) >= 2:
            assert np.all(np.diff(item))
        bounds = np.asarray(bounds)
        chunks = _find_chunks(bounds, item)
        out = []
        for chunk in np.unique(chunks):
            if chunk >= len(bounds) - 1:
                raise IndexError()
            i0, i1 = bounds[chunk:chunk + 2]
            out.append((chunk, item[(i0 <= item) & (item < i1)] - i0))
        return out
    elif isinstance(item, tuple):
        return _get_subitems(bounds, item[0])
    elif isinstance(item, (int, np.generic)):
        item = int(item)
        if item < 0:
            item = item % bounds[-1]
        chunk = _find_chunks(bounds, [item])[0]
        if chunk >= len(bounds) - 1:
            raise IndexError()
        return [(chunk, item - bounds[chunk])]


def _item_length(bounds, item):  # pragma: no cover
    """Return the size of the __getitem__() output as a function of its input."""
    total = bounds[-1] - bounds[0]
    if isinstance(item, slice):
        start = item.start or bounds[0]
        stop = item.stop or total
        if stop < 0:
            stop += total
        if stop > total:
            stop = total
        step = item.step or 1
        return ceil((stop - start) / float(step))
    elif isinstance(item, (list, np.ndarray)):
        return len(item)
    elif isinstance(item, tuple):
        return _item_length(bounds, item[0])
    elif isinstance(item, (int, np.generic)):
        return 1


def _find_chunks(bounds, arr):
    """Return the chunk index of each element in arr, given the chunk bounds."""
    return np.searchsorted(bounds, arr, 'right') - 1


def _get_part_bounds(arrs):
    """Return the part bounds for multiple NumPy-like arrays."""
    return [0] + list(np.cumsum([arr.shape[0] for arr in arrs]))


def _get_chunk_bounds(arr_sizes, chunk_size):
    """Get regular chunks from multiple concatenated NumPy-like arrays."""
    assert chunk_size > 0
    b = []
    n = 0
    for arr_size in arr_sizes:
        ch = list(range(n, n + arr_size + 1, chunk_size))
        if b and ch and ch[0] == b[-1]:
            ch = ch[1:]
        b.extend(ch)
        if b[-1] != n + arr_size:
            b.append(n + arr_size)
        n += arr_size
    return b


def _apply_op(op, arg, arr):
    if op == 'cols':
        return arr[:, arg]
    f = getattr(arr, '__%s__' % op)
    return f(arg) if arg is not None else f()


def _memmap_flat(path, dtype=None, n_channels=None, offset=0, mode='r+'):
    path = Path(path)
    # Find the number of samples.
    assert n_channels > 0
    fsize = path.stat().st_size
    item_size = np.dtype(dtype).itemsize
    if (fsize - offset) % (item_size * n_channels) != 0:
        logger.warning('Inconsistent number of channels between the '
                       'params file and the binary dat file')
    n_samples = (fsize - offset) // (item_size * n_channels)
    shape = (n_samples, n_channels)
    return np.memmap(path, dtype=dtype, offset=offset, shape=shape, mode=mode)


#------------------------------------------------------------------------------
# EphysReader
#------------------------------------------------------------------------------

class BaseEphysReader(object):
    # To be set in child classes:
    sample_rate = 0
    n_channels = 0
    chunk_bounds = ()  # [0, ..., n_samples]
    part_bounds = ()  # [0, ..., part_size_0, ..., part_size_n]
    dtype = None
    name = 'default'
    dir_path = None

    ndim = 2
    sample_onset = 0
    sample_offset = None

    def __init__(self):
        self._ops = []

    @property
    def n_chunks(self):
        return max(0, len(self.chunk_bounds) - 1)

    @property
    def n_samples(self):
        # TODO: take subset interval into account
        return self.chunk_bounds[-1]

    @property
    def n_parts(self):
        return max(0, len(self.part_bounds) - 1)

    @property
    def shape(self):
        return (self.n_samples, self.n_channels)

    @property
    def duration(self):
        return self.n_samples / float(self.sample_rate)

    def _get_part(self, part_idx, subitem):
        """Return the requested item[] of a part of the data. To be overriden."""
        raise NotImplementedError()

    def prefetch(self, sample):
        """Suggest a sample to prepare for navigation; readers may ignore this hint."""
        pass

    def cancel_prefetch(self):
        """Withdraw a navigation hint; readers without lookahead have no work to cancel."""
        pass

    def __getitem__(self, item):
        if isinstance(item, tuple):
            if len(item) == 1:  # pragma: no cover
                item = item[0]
            elif len(item) == 2:
                # Lazy indexing on the second axis, e.g. for channel mapping.
                cols = item[1]
                # NOTE the self = here.
                self = self._append_op('cols', cols)
                if item[0] == slice(None, None, None):
                    # traces[:, cols] should return a cloned EphysReader instance.
                    return self
                item = item[0]
            else:
                raise NotImplementedError()
        # TODO: take interval into account
        # item = _subset_interval(interval, item)
        to_concat = []
        # Obtain the requested parts.
        for part_idx, subitem in _get_subitems(self.part_bounds, item):
            to_concat.append(self._get_part(part_idx, subitem))
        # Concatenate the parts.
        out = np.vstack(to_concat)
        return self._apply_ops(out)

    def _append_op(self, op, arg=None):
        clone = copy.copy(self)
        # NOTE: make sure the clone instance has its own ops list so as to avoid side effects.
        clone._ops = list(self._ops)
        clone._ops.append((op, arg))
        return clone

    def _apply_ops(self, arr):
        for op, arg in self._ops:
            arr = _apply_op(op, arg, arr)
        return arr

    def __add__(self, arg):
        return self._append_op('add', arg)

    def __radd__(self, arg):
        return self._append_op('radd', arg)

    def __sub__(self, arg):
        return self._append_op('sub', arg)

    def __rsub__(self, arg):
        return self._append_op('rsub', arg)

    def __mul__(self, arg):
        return self._append_op('mul', arg)

    def __rmul__(self, arg):
        return self._append_op('rmul', arg)

    def __div__(self, arg):  # pragma: no cover
        return self._append_op('div', arg)

    def __rdiv__(self, arg):  # pragma: no cover
        return self._append_op('rdiv', arg)

    def __floordiv__(self, arg):
        return self._append_op('floordiv', arg)

    def __truediv__(self, arg):
        return self._append_op('truediv', arg)

    def __rfloordiv__(self, arg):
        return self._append_op('rfloordiv', arg)

    def __rtruediv__(self, arg):
        return self._append_op('rtruediv', arg)

    def __pos__(self):
        return self._append_op('pos')

    def __neg__(self):
        return self._append_op('neg')

    def __pow__(self, arg):
        return self._append_op('pow', arg)

    def __rpow__(self, arg):
        return self._append_op('rpow', arg)

    def subset_time_range(self, interval):
        raise NotImplementedError()

    def iter_chunks(self, cache=True):
        for i0, i1 in zip(self.chunk_bounds[:-1], self.chunk_bounds[1:]):
            yield i0, i1


class FlatEphysReader(BaseEphysReader):
    def __init__(self, paths, sample_rate=None, dtype=None, offset=0, n_channels=None, mode='r',
                 **kwargs):
        super(FlatEphysReader, self).__init__()
        if isinstance(paths, (str, Path)):
            paths = [paths]
        self._paths = [Path(p) for p in paths]
        assert all(p.exists() for p in self._paths)
        self.name = paths[0].stem
        self.dir_path = paths[0].parent
        self._mmaps = [
            _memmap_flat(path, dtype=dtype, n_channels=n_channels, offset=offset, mode=mode)
            for path in paths]

        self.sample_rate = sample_rate
        self.dtype = dtype
        self.n_channels = n_channels
        chunk_size = int(round(DEFAULT_CHUNK_DURATION * sample_rate))
        self.part_bounds = _get_part_bounds(self._mmaps)
        self.chunk_bounds = _get_chunk_bounds(
            [arr.shape[0] for arr in self._mmaps], chunk_size=chunk_size)

        assert self.sample_rate > 0
        assert self.n_channels >= 0

    def _get_part(self, part_idx, subitem):
        """To be overriden."""
        return self._mmaps[part_idx][subitem]


class MtscompEphysReader(BaseEphysReader):
    def __init__(self, reader, **kwargs):
        super(MtscompEphysReader, self).__init__()
        if isinstance(reader, (tuple, list)):  # pragma: no cover
            assert reader
            # TODO: support concatenation of multiple .cbin files. Currently, only take the first.
            if len(reader) >= 2:
                logger.warning(
                    "Support of multiple concatenate .cbin files is not supported yet. "
                    "Taking the first file only.")
            reader = reader[0]
        assert isinstance(reader, mtscomp.Reader)
        self.reader = reader
        self.name = reader.cdata.name
        self.dir_path = Path(self.name).parent
        self.sample_rate = reader.sample_rate
        self.dtype = reader.dtype
        self.n_channels = reader.n_channels
        self.part_bounds = [0, reader.n_samples]  # TODO: support multiple concatenated readers
        self.chunk_bounds = reader.chunk_bounds

    def _get_part(self, part_idx, subitem):
        assert part_idx == 0
        return self.reader[subitem]

    def iter_chunks(self, cache=True):
        """Iterate over multiple chunks that are decompressed in parallel."""
        reader = self.reader

        if cache:
            # Create the thread pool.
            reader.start_thread_pool()
            # Make sure all chunks from a batch are cached.
            reader.set_cache_size(reader.n_batches + 2)

        for batch in range(reader.n_batches):
            first_chunk = reader.batch_size * batch  # first included
            last_chunk = min(reader.batch_size * (batch + 1), reader.n_chunks)  # last excluded
            assert 0 <= first_chunk < last_chunk <= reader.n_chunks

            if cache:
                logger.debug(
                    "Processing batch #%d/%d with chunks %s.",
                    batch + 1,
                    reader.n_batches, ', '.join(map(str, range(first_chunk, last_chunk))))
                # Decompress all chunks in the batch.
                reader.decompress_chunks(range(first_chunk, last_chunk), reader.pool)

            # Do not include the last chunk so as to cache the next chunk (useful when extracting
            # waveforms).
            first_chunk = max(first_chunk - 1, 0)
            last_chunk = max(first_chunk, last_chunk - 1)
            yield reader.chunk_bounds[first_chunk], reader.chunk_bounds[last_chunk]
        # Last chunk.
        yield reader.chunk_bounds[last_chunk], reader.chunk_bounds[last_chunk + 1]

        # Close the thread pool.
        if cache:
            reader.stop_thread_pool()


class ArrayEphysReader(BaseEphysReader):
    def __init__(self, arr, **kwargs):
        super(ArrayEphysReader, self).__init__()
        self._arr = arr
        self.sample_rate = kwargs.pop('sample_rate', None)
        assert self.sample_rate > 0
        self.dtype = arr.dtype
        self.n_channels = arr.shape[1]
        self.part_bounds = [0, arr.shape[0]]
        chunk_size = int(round(DEFAULT_CHUNK_DURATION * self.sample_rate))
        self.chunk_bounds = _get_chunk_bounds([arr.shape[0]], chunk_size=chunk_size)

    def _get_part(self, part_idx, subitem):
        assert part_idx == 0
        return self._arr[subitem]


class NpyEphysReader(ArrayEphysReader):
    def __init__(self, path, **kwargs):
        if isinstance(path, (tuple, list)):
            if len(path) != 1:
                raise ValueError("There should be exactly one path to a npy file.")
            path = path[0]
        path = Path(path)
        self.name = path.stem
        self.dir_path = path.parent
        self._arr = np.load(path, mmap_mode='r')  # TODO: support for multiple npy files
        super(NpyEphysReader, self).__init__(self._arr, **kwargs)


def _is_spikeinterface_recording(obj):
    """Whether obj is a SpikeInterface recording, without importing SpikeInterface."""
    core = sys.modules.get('spikeinterface.core')
    return core is not None and isinstance(obj, core.BaseRecording)


def _load_spikeinterface(path):
    try:
        from spikeinterface import load
    except ImportError:  # spikeinterface < 0.102
        from spikeinterface import load_extractor as load
    if str(path).endswith('.json'):
        # Resolves the JSON's relative paths against its own folder; a zarr rejects base_folder.
        return load(path, base_folder=True)
    return load(path)


class _SpikeInterfaceBlocks:
    """Shared LRU cache and one serialized backend lane for a reader and its views.

    The condition protects all mutable state. Backend computation happens outside it,
    with ``_busy`` reserving the lane. Demand waiters take priority over the single hint.
    There are no queued tasks or completion callbacks: the worker consumes the latest hint
    only when the lane is free. Closing atomically disables storage and clears the hint.
    """

    def __init__(self, compute, capacity):
        self._compute = compute
        self._capacity = capacity
        self.cache = OrderedDict()
        self._condition = threading.Condition()
        self._worker = None
        self._hint = None
        self._active = None
        self._busy = False
        self._demands = {}
        self._closed = False

    def _cached(self, i):
        block = self.cache.get(i)
        if block is not None:
            self.cache.move_to_end(i)
        return block

    def _store(self, i, block):
        if self._closed or block is None:
            return
        self.cache[i] = block
        self.cache.move_to_end(i)
        while len(self.cache) > self._capacity:
            self.cache.popitem(last=False)

    def get(self, i):
        with self._condition:
            if self._closed:
                raise RuntimeError("The SpikeInterface reader is closed.")
            block = self._cached(i)
            if block is not None:
                return block
            self._demands[i] = self._demands.get(i, 0) + 1
            self._condition.notify_all()
        try:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or not self._busy)
                if self._closed:
                    raise RuntimeError("The SpikeInterface reader is closed.")
                # Another demand, or a running prefetch, may have filled this block.
                block = self._cached(i)
                if block is not None:
                    return block
                self._busy = True
            block = None
            try:
                block = self._compute(i)
                return block
            finally:
                with self._condition:
                    self._store(i, block)
                    self._busy = False
                    self._condition.notify_all()
        finally:
            with self._condition:
                self._demands[i] -= 1
                if not self._demands[i]:
                    del self._demands[i]
                self._condition.notify_all()

    def prefetch(self, i):
        with self._condition:
            if self._closed:
                return
            self._hint = i if i not in self.cache else None
            if self._hint is not None and self._worker is None:
                self._worker = threading.Thread(
                    target=self._run, name='phylib-si-prefetch', daemon=True)
                self._worker.start()
            self._condition.notify_all()

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or (
                    self._hint is not None and not self._busy and not self._demands))
                if self._closed:
                    return
                i = self._hint
                # Demand may have filled a hinted block while the worker was waiting.
                if i in self.cache:
                    self._hint = None
                    self._condition.notify_all()
                    continue
                self._active = i
                self._busy = True
            block = None
            try:
                block = self._compute(i)
            except Exception:
                logger.debug("SpikeInterface prefetch failed for block %d.", i, exc_info=True)
            finally:
                with self._condition:
                    relevant = self._hint == i
                    if relevant:
                        self._hint = None
                    # Demand can reuse a running block even if navigation withdrew its hint.
                    if relevant or i in self._demands:
                        self._store(i, block)
                    self._active = None
                    self._busy = False
                    self._condition.notify_all()

    def close(self):
        with self._condition:
            self._closed = True
            self._hint = None
            self.cache.clear()
            self._condition.notify_all()


class SpikeInterfaceEphysReader(BaseEphysReader):
    """Read traces from a single-segment SpikeInterface recording, lazily.

    Accepts a recording, or a path that SpikeInterface loads: a provenance `.json` (paths in it
    may be relative to it) or a saved `.zarr` folder. A preprocessing chain over remote data is
    thus read without being exported; to use one from params.py, set `dat_path` to its JSON.

    Traces are raw: unscaled, in the recording's dtype, as a flat binary file would give them.
    They are computed in blocks of `block_duration` seconds, and the most recently used blocks
    are cached, up to `cache_size` bytes, since computing a block can be slow.

    Ordinary reads compute only requested blocks. Navigation callers can explicitly call
    `prefetch(sample)` to warm the block containing a sample beyond the visible window.
    There is at most one running prefetch and one replaceable hint; obsolete results are
    discarded. Lazy channel views share the cache, hints, and lifecycle.

    All calls to the recording are serialized, so backends need not support concurrent
    get_traces calls. A demand read can wait for the single running prefetch, but never for
    a queue of speculative reads. The recording must permit access from a worker thread.

    The recording sets the sample rate, channel count and dtype. Values passed from params.py
    are only checked against it, since phy computes trace windows with its own.
    """

    def __init__(
            self, recording, block_duration=0.5, cache_size=256 * 1024 ** 2,
            **kwargs):
        if sys.version_info < (3, 11):
            raise ImportError(
                "SpikeInterfaceEphysReader requires Python >= 3.11 and the optional "
                "SpikeInterface dependencies (pip install 'phylib[spikeinterface]'); "
                "running Python %d.%d, where SpikeInterface support is unavailable."
                % sys.version_info[:2])
        super(SpikeInterfaceEphysReader, self).__init__()
        if isinstance(recording, (tuple, list)):
            if len(recording) != 1:
                raise ValueError("There should be exactly one SpikeInterface recording.")
            recording = recording[0]
        if isinstance(recording, (str, Path)):
            self.name = Path(recording).stem
            self.dir_path = Path(recording).parent
            # The original string, as Path() would turn a URL such as s3://... into s3:/...
            recording = _load_spikeinterface(recording)
        if not _is_spikeinterface_recording(recording):
            raise TypeError(
                "Expected a SpikeInterface recording, got %s." % type(recording).__name__)
        if recording.get_num_segments() != 1:
            raise ValueError("Only single-segment SpikeInterface recordings are supported.")
        self.recording = recording
        self.sample_rate = recording.sampling_frequency
        self.dtype = np.dtype(recording.get_dtype())
        self.n_channels = recording.get_num_channels()
        self._check_params(kwargs)
        n_samples = recording.get_num_samples(segment_index=0)
        self.part_bounds = [0, n_samples]
        chunk_size = int(round(DEFAULT_CHUNK_DURATION * self.sample_rate))
        self.chunk_bounds = _get_chunk_bounds([n_samples], chunk_size=chunk_size)
        self._block_size = max(1, int(round(block_duration * self.sample_rate)))
        block_bytes = self._block_size * max(1, self.n_channels) * self.dtype.itemsize
        self._n_cached_blocks = max(1, cache_size // block_bytes)
        # Shared by the clones that lazy operations make, so they share one cache.
        self._blocks = _SpikeInterfaceBlocks(self._compute, self._n_cached_blocks)
        self._cache = self._blocks.cache

    def _check_params(self, kwargs):
        n_channels = kwargs.get('n_channels', kwargs.get('n_channels_dat'))
        given = {
            'sample_rate': (kwargs.get('sample_rate'), self.sample_rate),
            'n_channels': (n_channels, self.n_channels),
            'dtype': (kwargs.get('dtype'), self.dtype),
        }
        for name, (value, actual) in given.items():
            if value is None:
                continue
            same = np.dtype(value) == actual if name == 'dtype' else value == actual
            if not same:
                logger.warning(
                    "The params %s %s differs from the SpikeInterface recording's %s.",
                    name, value, actual)
        if kwargs.get('offset'):
            logger.warning("The params offset is ignored for a SpikeInterface recording.")

    def _compute(self, i):
        start = i * self._block_size
        stop = min(start + self._block_size, self.part_bounds[-1])
        return self.recording.get_traces(start_frame=start, end_frame=stop, segment_index=0)

    def _block(self, i):
        return self._blocks.get(i)

    def prefetch(self, sample):
        """Warm the block containing an integer sample index; return immediately.

        Each call replaces the previous hint. Out-of-range samples cancel the hint.
        Only this explicit call opts into worker-thread access to the recording.
        Running calls finish, but obsolete results are cached only if a demand needs them.
        Failures are logged at debug level; a later demand retries the block normally.
        Hints after close are ignored.
        """
        sample = index(sample)
        i = sample // self._block_size if 0 <= sample < self.n_samples else None
        self._blocks.prefetch(i)

    def cancel_prefetch(self):
        """Withdraw the hint without interrupting a running backend call or clearing the cache."""
        self._blocks.prefetch(None)

    def _read(self, start, stop):
        if stop <= start:
            return np.zeros((0, self.n_channels), dtype=self.dtype)
        bs = self._block_size
        b0, b1 = start // bs, (stop - 1) // bs
        out = np.concatenate([self._block(i) for i in range(b0, b1 + 1)], axis=0)
        return out[start - b0 * bs:stop - b0 * bs]

    def _get_part(self, part_idx, subitem):
        assert part_idx == 0
        if isinstance(subitem, slice):
            return self._read(subitem.start, subitem.stop)
        # Read each block an index falls in, not every block between the first and last index.
        idx = np.atleast_1d(np.asarray(subitem, dtype=np.int64))
        blocks = idx // self._block_size
        out = np.empty((idx.size, self.n_channels), dtype=self.dtype)
        for i in np.unique(blocks):
            in_block = blocks == i
            out[in_block] = self._block(int(i))[idx[in_block] - i * self._block_size]
        return out

    def close(self):
        """Close all shared views, rejecting new reads and dropping the cache and hint.

        Idempotent and nonblocking: an active backend call finishes without caching its result,
        then the worker exits. Waiting demand reads fail immediately.
        """
        self._blocks.close()


class RandomEphysReader(BaseEphysReader):
    name = 'random'

    def __init__(self, n_samples, n_channels, sample_rate=None, **kwargs):
        super(RandomEphysReader, self).__init__()
        self.sample_rate = sample_rate
        assert self.sample_rate > 0
        self.dtype = np.float32
        self.n_channels = n_channels
        self.part_bounds = [0, n_samples]
        chunk_size = int(round(DEFAULT_CHUNK_DURATION * self.sample_rate))
        self.chunk_bounds = _get_chunk_bounds([n_samples], chunk_size=chunk_size)

    def _get_part(self, part_idx, subitem):
        assert part_idx == 0
        n = _item_length(self.chunk_bounds, subitem)
        return np.random.randn(n, self.n_channels).astype(np.float32)


#------------------------------------------------------------------------------
# High-level functions
#------------------------------------------------------------------------------

def _get_ephys_constructor(obj, **kwargs):
    """Return the class, argument, and kwargs to create an Ephys instance from any
    compatible Python object."""
    if 'n_channels_dat' in kwargs:  # pragma: no cover
        kwargs['n_channels'] = kwargs.pop('n_channels_dat')
    if isinstance(obj, mtscomp.Reader):
        return (MtscompEphysReader, obj, kwargs)
    elif isinstance(obj, (str, Path)):
        path = Path(obj)
        if not path.exists():  # pragma: no cover
            logger.warning("File %s does not exist.", path)
            return None, None, {}
        assert path.exists()
        ext = path.suffix
        # Mtscomp file
        if ext == '.cbin':
            reader = mtscomp.Reader(n_threads=mp.cpu_count() // 2)
            reader.open(path)
            return (MtscompEphysReader, reader, kwargs)
        # Flat binary file
        elif ext in EPHYS_RAW_EXTENSIONS:
            return (FlatEphysReader, path, kwargs)
        elif ext == '.npy':
            return (NpyEphysReader, obj, kwargs)
        elif ext in SPIKEINTERFACE_EXTENSIONS:
            return (SpikeInterfaceEphysReader, obj, kwargs)
            # TODO: other standard binary formats
        else:  # pragma: no cover
            logger.warning("Unknown file extension: `%s`, of type `%s`", path, ext)
            return None, None, {}
    elif isinstance(obj, (tuple, list)):
        if obj:
            # Concatenate the main argument to the constructor.
            klass, arg, kwargs = _get_ephys_constructor(obj[0], **kwargs)
            arg = [_get_ephys_constructor(o)[1] for o in obj]
            return (klass, arg, kwargs)
    elif _is_spikeinterface_recording(obj):
        return (SpikeInterfaceEphysReader, obj, kwargs)
    else:
        return (ArrayEphysReader, obj, kwargs)


def get_ephys_reader(obj, **kwargs):
    """Get an EphysReader instance from any NumPy-like object of file path.

    Return None if data file(s) not available.

    """
    klass, arg, kwargs = _get_ephys_constructor(obj, **kwargs)
    if not klass:
        return
    return klass(arg, **kwargs)


#------------------------------------------------------------------------------
# Waveform extractor
#------------------------------------------------------------------------------

def _get_spike_waveforms_legacy(
        spike_ids_rel, channel_ids, spike_waveforms, n_samples_waveforms):
    """Extract sparse waveforms with the historical per-spike algorithm."""
    ns = len(spike_ids_rel)
    nc = len(channel_ids)
    out = np.zeros(
        (ns, n_samples_waveforms, nc), dtype=spike_waveforms.waveforms.dtype)
    for i, sid in enumerate(spike_ids_rel):
        ind = spike_waveforms.spike_channels[sid, :]
        channel_common = np.intersect1d(channel_ids, ind)
        if len(channel_ids) > 0:
            cols0 = _index_of(channel_common, channel_ids)
            cols1 = _index_of(channel_common, ind)
            assert len(cols0) == len(cols1)
            out[i, :, cols0] = spike_waveforms.waveforms[sid, :, cols1]
    return out


def _get_spike_ids_rel(spike_ids, available_spike_ids):
    """Resolve spike IDs without allocating by the largest global spike ID.

    The search-sorted path is used only for the normal strictly increasing,
    unique integer index. Other layouts retain _index_of()'s historical
    behavior, including its last-occurrence rule for duplicate lookup IDs.
    """
    spike_ids_array = np.asarray(spike_ids)
    available_spike_ids_array = np.asarray(available_spike_ids)
    use_searchsorted = (
        spike_ids_array.ndim == 1 and
        available_spike_ids_array.ndim == 1 and
        spike_ids_array.dtype.kind in 'iu' and
        available_spike_ids_array.dtype.kind in 'iu' and
        np.result_type(
            spike_ids_array.dtype, available_spike_ids_array.dtype).kind in 'iu' and
        (len(available_spike_ids_array) < 2 or
         np.all(available_spike_ids_array[1:] > available_spike_ids_array[:-1]))
    )
    if use_searchsorted:
        positions = np.searchsorted(available_spike_ids_array, spike_ids_array)
        valid = positions < len(available_spike_ids_array)
        if len(available_spike_ids_array):
            clipped = np.minimum(positions, len(available_spike_ids_array) - 1)
            valid &= available_spike_ids_array[clipped] == spike_ids_array
        assert np.all(valid)
        return positions

    assert np.all(np.isin(spike_ids, available_spike_ids))
    return _index_of(spike_ids, available_spike_ids)


def _get_spike_waveforms_fast(
        spike_ids_rel, channel_ids, spike_waveforms, n_samples_waveforms):
    """Extract integer-channel sparse waveforms, or return None if unsupported.

    Spike-channel columns need not be sorted. Applying their columns from left
    to right preserves the legacy behavior when a sparse row contains the same
    channel more than once: the last waveform column wins.
    """
    channel_ids = np.asarray(channel_ids)
    spike_ids_rel = np.asarray(spike_ids_rel)
    spike_channels = np.asarray(spike_waveforms.spike_channels)
    waveforms = spike_waveforms.waveforms

    # _index_of(), used by the legacy implementation, assumes channel IDs are
    # int32-compatible integers (with -1 optionally used for sparse padding).
    if channel_ids.ndim != 1 or spike_ids_rel.ndim != 1:
        return None
    if channel_ids.dtype.kind not in 'iu' or spike_channels.dtype.kind not in 'iu':
        return None
    if np.result_type(channel_ids.dtype, spike_channels.dtype).kind not in 'iu':
        return None
    if spike_channels.ndim != 2 or np.ndim(waveforms) != 3:
        return None
    if (waveforms.shape[0] != spike_channels.shape[0] or
            waveforms.shape[2] != spike_channels.shape[1]):
        return None
    int32_max = np.iinfo(np.int32).max
    if channel_ids.dtype.kind == 'i' and channel_ids.min() < -1:
        return None
    if spike_channels.size and spike_channels.dtype.kind == 'i' and spike_channels.min() < -1:
        return None
    if channel_ids.max() > int32_max:
        return None
    if spike_channels.size and spike_channels.max() > int32_max:
        return None

    channel_ids = channel_ids.astype(np.int64, copy=False)
    selected_channels = spike_channels[spike_ids_rel].astype(np.int64, copy=False)
    ns = len(spike_ids_rel)
    nc = len(channel_ids)
    out = np.zeros(
        (ns, n_samples_waveforms, nc), dtype=waveforms.dtype)

    # np.intersect1d() sorts and deduplicates. Reversing before np.unique()
    # reproduces _index_of()'s last-requested-column behavior for duplicates.
    unique_channels, reverse_indices = np.unique(
        channel_ids[::-1], return_index=True)
    output_cols = nc - 1 - reverse_indices

    # Search only the sorted unique requested IDs. Sparse channel rows remain
    # in their original (often amplitude-ranked) order, including -1 padding.
    positions = np.searchsorted(unique_channels, selected_channels)
    valid = positions < len(unique_channels)
    positions = np.minimum(positions, len(unique_channels) - 1)
    valid &= unique_channels[positions] == selected_channels
    mapped_output_cols = output_cols[positions]

    # A sparse waveform file is normally memory-mapped. Reading one source
    # channel at a time turns a small display request into dozens of separate
    # random file operations, so gather the requested rows once in that case.
    selected_waveforms = (
        np.asarray(waveforms[spike_ids_rel])
        if isinstance(waveforms, np.memmap)
        else None
    )

    # This loop scales with sparse channel count, rather than spike count.
    # Left-to-right assignment also preserves last-stored-column semantics.
    for source_col in range(selected_channels.shape[1]):
        rows = np.flatnonzero(valid[:, source_col])
        if len(rows):
            cols = mapped_output_cols[rows, source_col]
            source = (
                selected_waveforms[rows, :, source_col]
                if selected_waveforms is not None
                else waveforms[spike_ids_rel[rows], :, source_col]
            )
            out[rows, :, cols] = source
    return out


def get_spike_waveforms(spike_ids, channel_ids, spike_waveforms=None, n_samples_waveforms=None):
    """Get spike waveforms from precomputed doubly sparse spike waveforms array.

    The `spike_waveforms` object is a Bunch with attributes
    `spike_ids`, `spike_channels`, `waveforms`.

    """
    assert spike_waveforms
    # Make sure the requested spikes all belong to the spike_waveforms object.
    spike_ids_rel = _get_spike_ids_rel(spike_ids, spike_waveforms.spike_ids)
    nsw = n_samples_waveforms
    assert nsw > 0
    nc = len(channel_ids)
    assert nc > 0

    out = _get_spike_waveforms_fast(
        spike_ids_rel, channel_ids, spike_waveforms, nsw)
    if out is not None:
        return out
    return _get_spike_waveforms_legacy(
        spike_ids_rel, channel_ids, spike_waveforms, nsw)


def _npy_header(shape, dtype, order='C'):  # pragma: no cover
    d = {'shape': shape}
    if order == 'C':
        d['fortran_order'] = False
    elif order == 'F':
        d['fortran_order'] = True
    else:
        # Totally non-contiguous data. We will have to make it C-contiguous
        # before writing. Note that we need to test for C_CONTIGUOUS first
        # because a 1-D array is both C_CONTIGUOUS and F_CONTIGUOUS.
        d['fortran_order'] = False
    d['descr'] = dtype_to_descr(dtype)
    return d


class NpyWriter(object):
    def __init__(self, path, shape, dtype, axis=0):
        assert axis == 0  # only concatenation along the first axis is supported right now
        # Only C order is supported at the moment.
        self.shape = shape
        self.dtype = np.dtype(dtype)
        header = _npy_header(self.shape, self.dtype)
        self.fp = open(path, 'wb')
        write_array_header_1_0(self.fp, header)

    def append(self, chunk):
        if chunk.ndim == len(self.shape):
            assert chunk.shape[1:] == self.shape[1:]
        else:  # pragma: no cover
            assert chunk.shape == self.shape[1:]
        self.fp.write(chunk.tobytes())

    def close(self):
        self.fp.close()


def _extract_waveform(traces, sample, channel_ids=None, n_samples_waveforms=None):
    """Extract a single spike waveform."""
    nsw = n_samples_waveforms
    assert traces.ndim == 2
    dur = traces.shape[0]
    a = nsw // 2
    b = nsw - a
    assert nsw > 0
    assert a + b == nsw
    if channel_ids is None:  # pragma: no cover
        channel_ids = slice(None, None, None)
        n_channels = traces.shape[1]
    else:
        n_channels = len(channel_ids)
    t0, t1 = int(sample - a), int(sample + b)
    # Extract the waveforms.
    w = traces[max(0, t0):t1][:, channel_ids]
    if not isinstance(channel_ids, slice):
        w[:, channel_ids == -1] = 0
    # Deal with side effects.
    if t0 < 0:
        w = np.vstack((np.zeros((nsw - w.shape[0], n_channels), dtype=w.dtype), w))
    if t1 > dur:
        w = np.vstack((w, np.zeros((nsw - w.shape[0], n_channels), dtype=w.dtype)))
    assert w.shape == (nsw, n_channels)
    return w


def extract_waveforms(traces, spike_samples, channel_ids, n_samples_waveforms=None):
    """Extract waveforms for a given set of spikes, on certain channels."""
    # Create the output array.
    ns = len(spike_samples)
    nsw = n_samples_waveforms
    assert nsw > 0, "Please specify n_samples_waveforms > 0"
    nc = len(channel_ids)
    # Extract the spike waveforms.
    out = np.zeros((ns, nsw, nc), dtype=traces.dtype)
    for i, ts in enumerate(spike_samples):
        out[i] = _extract_waveform(
            traces, ts, channel_ids=channel_ids, n_samples_waveforms=nsw)[np.newaxis, ...]
    return out


def iter_waveforms(traces, spike_samples, spike_channels, n_samples_waveforms=None, cache=False):
    """Iterate over trace chunks and yield batches of spike waveforms."""
    spike_samples = np.asarray(spike_samples)
    spike_channels = np.asarray(spike_channels)

    assert spike_channels.ndim == 2
    assert spike_samples.shape[0] == spike_channels.shape[0]

    n_samples_waveforms = n_samples_waveforms
    n_channels_loc = spike_channels.shape[1]

    pb = tqdm(desc="Extracting waveforms", total=traces.duration)
    for i0, i1 in traces.iter_chunks(cache=cache):
        # Get spikes in chunk.
        ind = _find_chunks([i0, i1], spike_samples) == 0
        ss = spike_samples[ind]
        sc = spike_channels[ind]
        ns = len(ss)
        pb.update((i1 - i0) / traces.sample_rate)
        if ns == 0:
            continue
        # Extract the spike waveforms within the chunk.
        waveforms = np.zeros((ns, n_samples_waveforms, n_channels_loc), dtype=traces.dtype)
        for i, s in enumerate(ss):
            channel_ids = sc[i, :]
            waveforms[i, ...] = _extract_waveform(
                traces, int(s), channel_ids=channel_ids,
                n_samples_waveforms=n_samples_waveforms)
        yield waveforms
    pb.close()


def export_waveforms(
        path, traces, spike_samples, spike_channels, n_samples_waveforms=None, cache=False,
        sample2unit=1):
    """Export a selection of spike waveforms to a npy file by iterating over the data on a chunk
    by chunk basis."""
    n_spikes = len(spike_samples)
    spike_channels = np.asarray(spike_channels, dtype=np.int32)
    n_channels_loc = spike_channels.shape[1]
    shape = (n_spikes, n_samples_waveforms, n_channels_loc)
    dtype = traces.dtype if sample2unit is None else float
    writer = NpyWriter(path, shape, dtype)
    size_written = 0
    for waveforms in iter_waveforms(
            traces, spike_samples, spike_channels, n_samples_waveforms=n_samples_waveforms,
            cache=cache):
        writer.append(waveforms * sample2unit)
        size_written += waveforms.size
    writer.close()
    assert prod(shape) == size_written

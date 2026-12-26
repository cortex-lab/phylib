# phylib
[![CI](https://github.com/cortex-lab/phylib/actions/workflows/ci.yml/badge.svg)](https://github.com/cortex-lab/phylib/actions/workflows/ci.yml)
[![codecov.io](https://img.shields.io/codecov/c/github/cortex-lab/phylib.svg)](http://codecov.io/github/cortex-lab/phylib?branch=master)

Electrophysiological data analysis library used by [phy](https://github.com/kwikteam/phy/), a spike sorting visualization software, and [ibllib](https://github.com/int-brain-lab/ibllib/).


## Raw data through SpikeInterface

Core phylib supports Python 3.10 and later. The SpikeInterface reader requires
Python 3.11 or later. On Python 3.10, the development and SpikeInterface extras
omit the integration dependencies, and opening a SpikeInterface recording
raises an import error.

With `pip install phylib[spikeinterface]`, `dat_path` in `params.py` can name a
[SpikeInterface](https://github.com/SpikeInterface/spikeinterface) recording instead of a flat
binary file: a provenance `.json` (from `recording.dump_to_json()`) or a `.zarr` folder (from
`recording.save(format='zarr')`). The recording's preprocessing chain is computed lazily, so
remote data is read without being downloaded or exported. Traces are raw and unscaled, in the
recording's dtype. The recording sets the sample rate and channel count, so keep `sample_rate`
and `n_channels_dat` in `params.py` consistent with it.

Reads compute only the requested blocks and share a bounded cache. Navigation code can opt
into background lookahead by calling `traces.prefetch(sample)` with a sample beyond the visible
window, for example half a second ahead when moving forward or behind when moving backward.
Each hint warms the block containing that sample; a newer hint replaces obsolete lookahead,
and `traces.cancel_prefetch()` withdraws the hint. Out-of-range samples also withdraw the hint.
Waveform extraction does not generate hints. This API requires navigation callers (such as
phy) to supply hints before scrolling benefits from prefetching.

The reader serializes demand and prefetch calls to the recording, so the backend need not
support concurrent reads, but it must permit reads from a worker thread when hints are used.
A demand read may wait for one running prefetch; new prefetch work waits for demand reads.
`TemplateModel.close()` closes the reader. A running backend call finishes in the background
and cannot refill the cache after close. Closing is terminal for all shared views: new reads
raise `RuntimeError` and later hints are ignored. Other reader types accept navigation hints
as no-ops, so callers can use the same API.

```python
visible = traces[start:stop]
lookahead = int(0.5 * traces.sample_rate)
traces.prefetch(stop + lookahead)  # Forward navigation; does not wait.
# On a jump or when navigation stops:
traces.cancel_prefetch()
```

## Pickle data files

`phylib.utils.load_pickle()` accepts uncompressed joblib files containing plain Python
containers and NumPy arrays or scalars without object dtype. It requires joblib 1.5 or later.
Custom objects and object-dtype arrays raise `pickle.UnpicklingError`; compressed files
raise `ValueError`. This changes the previous behavior, which used unrestricted `joblib.load()`.

`save_pickle()` still uses joblib's full writer: it can save custom objects and object arrays,
and filenames ending in `.z`, `.gz`, `.bz2`, `.xz`, `.lzma`, or `.lz4` select compression
(the latter requires joblib's optional lz4 dependency). Those files cannot be read back with
`load_pickle()`. For round trips, use a filename such as `data.pkl` and supported data types.

To migrate existing files, regenerate them from their original source as uncompressed files,
converting object arrays to appropriate numeric arrays or plain containers. If regeneration
is unavailable, only use joblib's unrestricted loader on files whose origin and contents you
trust, then convert the data and save it under an uncompressed filename. Renaming a compressed
file does not convert its contents. Files containing arbitrary custom objects need an explicit
application-specific conversion; `load_pickle()` has no unrestricted loading option.

## Contribution

- participation in phylib is governed by the project [Code of Conduct](CODE_OF_CONDUCT.md)
- create a local environment with `uv sync --extra dev`
- run all tests using `uv run pytest phylib`
- PR to master
- keep `phylib/__init__.py` on the next development version (for example,
  `2.7.1.dev0`)
- for a release, follow the steps below
- after publishing, immediately bump `phylib/__init__.py` to the next
  `.dev0` version

## Release

Before merging the release PR, confirm maintainer approval and green CI. Update
`CHANGELOG.md` with all changes since the previous release, replace the pending
release date with the actual release date, and remove the `.dev0` suffix from
`phylib/__init__.py`.

Validate the final release checkout in a dedicated environment:

```shell
uv venv --python 3.12 .venv-release
uv pip install --python .venv-release -e ".[dev]" build twine
.venv-release/bin/python -m flake8 phylib
.venv-release/bin/python -m pytest phylib
```

After the approved PR is merged, create an annotated tag from the merged release
commit (for example, `git tag -a 2.7.1 -m "phylib 2.7.1"`). Build fresh artifacts
from that tagged checkout into an empty output directory:

```shell
.venv-release/bin/python -m build --outdir dist/2.7.1
.venv-release/bin/python -m twine check dist/2.7.1/*
```

Install the wheel in a separate clean environment and verify its version and
imports. Verify the downstream phy template-less waveform regression against
this wheel before publishing. Upload only the artifacts just checked:

```shell
.venv-release/bin/python -m twine upload dist/2.7.1/*
```

Verify installation of the published version from PyPI in another clean
environment. Then bump `master` to `2.7.2.dev0` and add an `Unreleased` changelog
section. Substitute the appropriate version numbers for subsequent releases.

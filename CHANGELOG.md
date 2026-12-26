# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] - 2.7.2.dev0

### Added
- Raw data can be read through SpikeInterface: set `dat_path` in `params.py` to a recording's
  provenance `.json` or a saved `.zarr` folder, or pass a recording object. A preprocessing
  chain over remote data is read lazily, without exporting it. Install with
  `pip install phylib[spikeinterface]`.
- SpikeInterface readers accept explicit `prefetch(sample)` navigation hints, with
  bounded background work and serialized backend access. Ordinary reads remain demand driven,
  and closing a model shuts down its reader without retaining late prefetch results.

### Changed
- The optional SpikeInterface reader requires Python 3.11 or later to use
  patched numcodecs releases. Core phylib still supports Python 3.10.
  Python 3.14 uses SpikeInterface 0.106.2 or later for Zarr 3 support.
- Python configuration files (`params.py` and probe `.prb` files) now use a restricted
  expression evaluator by default. Literal assignments, common helpers and comprehensions
  remain supported; imports, function definitions and other unsupported Python raise an
  error identifying the file and line. Convert legacy files to supported assignments, or,
  only for files you trust, explicitly pass `allow_python_execution=True` to `read_python`,
  `load_probe`, `get_template_params`, `load_model`, `Merger`, or
  `EphysAlfCreator.convert`. This option executes the file as Python and logs a warning;
  there is no automatic fallback. The default evaluator has practical per-object size and
  work limits, not a hard total memory or runtime bound; services loading untrusted files
  should also use process isolation and external resource limits.
- Packaging moved from `setup.py` and `requirements*.txt` to `pyproject.toml` with the
  hatchling build backend. Development dependencies are installed with
  `pip install -e ".[dev]"` or `uv sync --extra dev`.
- Python 3.10 or later is now required.
- joblib 1.5 or later is required for restricted pickle loading. `load_pickle()` now accepts
  only uncompressed files containing plain containers and NumPy data without object dtype;
  compressed files and custom objects are refused. `save_pickle()` retains joblib's full
  writer behavior. See the README for migration guidance.

### Removed
- Unused `dask` and `toolz` dependencies.

### Fixed
- Feature requests with no matching stored waveforms return zero-filled features instead of
  attempting PCA on an empty array. Empty spike or channel selections also retain their
  expected output shape.

## [2.7.1] - 2026-10-08

### Added
- Added a Code of Conduct for project participation and incident reporting.

### Changed
- Optimized spike selection and stored sparse-waveform extraction for large datasets,
  including bounded display sampling and batched memory-mapped reads.
- Unknown raw-data file extensions now emit a warning instead of preventing the dataset
  from loading.

### Fixed
- Prevented geometry range searches from hanging with `float32` input.
- Development checkouts now report a development version with a Git commit suffix.
- Fixed reloading curated template-less datasets after cluster assignments change.
- Derived the waveform sample count from stored spike-waveform subsets when templates are
  unavailable.
- Treated a blank `dat_path` in `params.py` as no raw-data file instead of the dataset
  directory (#57).
- Made cluster-assignment, TSV, JSON, text, and `params.py` writes atomic to prevent
  truncation if saving is interrupted.
- Corrected wheel metadata to advertise Python 3 only.
- Included the changelog and test dependency list in source distributions.

### Development
- Enforced flake8 checks in CI and fixed existing lint violations.
- Made copied test datasets writable when the source cache is read-only, supporting
  sandboxed distribution builds (#66).

## [2.7.0] 2025-12-10

### Added
- `phylib.alf.io` reverse Alf to Phy conversion to get AU amplitudes ala kilosort from true units amplitudes.

## [2.6.4] 2025-12-07

### Fixed
- #53 channel_ids is often provided as a list, cast numpy arrayW

## [2.6.3]  2025-11-03

### Added

- Add `iblsorter_parameters.yaml` as a dataset to be copied during ALF export. 

## [2.6.2]  2025-10-21

### Added

- Contribution instructions (pypi, changelog, tests...)

### Fixed

- Compatibility with numpy 2

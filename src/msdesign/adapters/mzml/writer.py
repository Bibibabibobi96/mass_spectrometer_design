"""Lossless numerical exchange of supported MS1 profile and picked spectra."""

import json
import os
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from psims.controlled_vocabulary.controlled_vocabulary import OBOCache
from psims.mzml import MzMLWriter

from ...physics.quantities import integer
from ...measurement.spectra import MASS, THOMSON, CentroidSpectrum, SampledSpectrum
from .reader import LEVEL, RETENTION


_UNITS = {"MS:1000131": "number of detector counts", "MS:1000132": "percent of base peak"}


def _metadata(s):
    if not isinstance(s, (SampledSpectrum, CentroidSpectrum)):
        raise ValueError("Expected sampled or centroid mass spectrum")
    coords = dict(s.coordinates)
    if (s.axis != MASS
            or s.flags or s.exposure_s is not None or s.unit not in _UNITS
            or set(coords)-{RETENTION, LEVEL} or coords.get(LEVEL) != 1
            or s.measure not in ("sample", "height", "area", "unknown")
            or not s.origins or s.polarity is None):
        raise ValueError("Require complete MS1 mass spectra with supported metadata and units")
    if any(not isinstance(v, float) for v in coords.values()) or not (s.values == s.values).all():
        raise ValueError("Cannot export gaps or per-row metadata as one scan")
    origins = [(o.source, o.record, o.channel) for o in s.origins]
    params = ["MS1 spectrum", {"ms level": 1}, {"MSDesign measure": s.measure},
              {"MSDesign sources": json.dumps(origins)}]
    if s.condition:
        params.append({"MSDesign condition": s.condition})
    if s.processing:
        params.append({"MSDesign processing": json.dumps(s.processing)})
    return params, coords.get(RETENTION)


def write_spectra(path, spectra, *, run, count=None, sources=None):
    """Stream once. Only materialized lists and tuples can supply their own file header."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if count is None and sources is None and isinstance(spectra, (list, tuple)):
        count = len(spectra)
        sources = dict.fromkeys(o.source for s in spectra for o in s.origins)
    if not run or count is None or integer(count) < 1 or sources is None or isinstance(sources, str):
        raise ValueError("Specify acquisition ID, positive scan count and sources")
    sources = tuple(sources)
    if not sources or any(not isinstance(k, str) or not k.strip() for k in sources) or len(set(sources)) != len(sources):
        raise ValueError("Specify distinct source names")
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp)/"scans.mzML"
        _write(staged, spectra, run, count, sources)
        if os.name == "nt":
            staged.rename(path)  # Windows refuses replacement, including on removable media.
        else:
            path.hardlink_to(staged)  # POSIX rename would replace a concurrent export.


def _write(path, spectra, run, count, sources):
    resolver = OBOCache(enabled=False, use_remote=False)
    with open(path, "xb") as stream, MzMLWriter(stream, vocabulary_resolver=resolver) as w:
        w.controlled_vocabularies()
        w.file_description(["MS1 spectrum"], [
            dict(id=f"source{i}", name=name, location="urn:msdesign:source")
            for i, name in enumerate(sources)])
        w.software_list([w.Software(id="psims", version=version("psims"),
                                    params=["custom unreleased software tool"])])
        config = w.InstrumentConfiguration(id="IC1", component_list=[], params=["instrument model"])
        config.component_list = None  # Optional in mzML. Never invent a detector or analyzer.
        w.instrument_configuration_list([config])
        w.data_processing_list([w.DataProcessing(id="DP1", processing_methods=[
            dict(order=0, software_reference="psims", params=["Conversion to mzML"])])])
        with w.run(id=run, instrument_configuration="IC1"), w.spectrum_list(count=count):
            seen, n = set(), 0
            for n, s in enumerate(spectra, 1):
                if n > count:
                    raise ValueError("More spectra than declared")
                params, time = _metadata(s)
                seen.update(o.source for o in s.origins)
                w.write_spectrum(s.x/THOMSON, s.values, id=f"index={n-1}", params=params,
                                 polarity=s.polarity, centroided=isinstance(s, CentroidSpectrum),
                                 intensity_unit=_UNITS[s.unit], encoding={"m/z array": 64, "intensity array": 64},
                                 scan_start_time=None if time is None else time/60)
            if n != count or seen != set(sources):
                raise ValueError("Spectrum count or source identities differ from the mzML header")

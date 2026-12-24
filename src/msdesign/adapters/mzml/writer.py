"""Lossless numerical exchange of supported MS1 profile and picked spectra."""

import json
from importlib.metadata import version

from psims.controlled_vocabulary.controlled_vocabulary import OBOCache
from psims.mzml import MzMLWriter

from ...measurement.spectra import MASS, THOMSON, CentroidSpectrum, SampledSpectrum
from .reader import LEVEL, RETENTION


def write_spectra(path, spectra, *, run):
    """Do not fabricate an instrument, precursor, intensity unit or unobserved samples."""
    units = {"MS:1000131": "number of detector counts", "MS:1000132": "percent of base peak"}
    rows = []
    for s in spectra:
        coords = dict(s.coordinates)
        if (not isinstance(s, (SampledSpectrum, CentroidSpectrum)) or s.axis != MASS
                or s.flags or s.exposure_s is not None or s.unit not in units
                or set(coords)-{RETENTION, LEVEL} or coords.get(LEVEL) != 1
                or s.measure not in ("sample", "height", "area", "unknown")
                or not s.origins or s.polarity is None):
            raise ValueError("Require complete MS1 mass spectra with supported metadata and units")
        if any(not isinstance(v, float) for v in coords.values()) or not (s.values == s.values).all():
            raise ValueError("Cannot export gaps or per-row metadata as one scan")
        sources = [(o.source, o.record, o.channel) for o in s.origins]
        params = ["MS1 spectrum", {"ms level": 1}, {"MSDesign measure": s.measure},
                  {"MSDesign sources": json.dumps(sources)}]
        if s.condition:
            params.append({"MSDesign condition": s.condition})
        if s.processing:
            params.append({"MSDesign processing": json.dumps(s.processing)})
        rows.append((s, params, coords.get(RETENTION)))
    if not rows or not run:
        raise ValueError("Specify one or more spectra and an acquisition ID")
    resolver = OBOCache(enabled=False, use_remote=False)
    with open(path, "xb") as stream, MzMLWriter(stream, vocabulary_resolver=resolver) as w:
        w.controlled_vocabularies()
        sources = dict.fromkeys(o.source for s, _, _ in rows for o in s.origins)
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
        with w.run(id=run, instrument_configuration="IC1"), w.spectrum_list(count=len(rows)):
            for i, (s, params, time) in enumerate(rows):
                w.write_spectrum(s.x/THOMSON, s.values, id=f"index={i}", params=params,
                                 polarity=s.polarity, centroided=isinstance(s, CentroidSpectrum),
                                 intensity_unit=units[s.unit], encoding={"m/z array": 64, "intensity array": 64},
                                 scan_start_time=None if time is None else time/60)

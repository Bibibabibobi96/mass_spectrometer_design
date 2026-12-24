"""Read a single scan by native ID or stream physical scans. Never infer missing peak modes."""

import gzip
import json
from contextlib import contextmanager
from functools import cache

import numpy as np
from psims.controlled_vocabulary.controlled_vocabulary import OBOCache
from pyteomics import mzml

from ...physics.quantities import Axis
from ...measurement.acquisition import Origin
from ...measurement.spectra import MASS, THOMSON, CentroidSpectrum, SampledSpectrum

LEVEL = Axis("ms_level", "1")
RETENTION = Axis("retention_time", "s")
PRECURSOR = Axis("selected_mass_per_charge", "kg/C")


@cache
def _vocabulary():
    return OBOCache(enabled=False, use_remote=False).load("http://purl.obolibrary.org/obo/ms/psi-ms.obo")


@contextmanager
def _open(path, indexed):
    cv = _vocabulary()
    with open(path, "rb") as raw:
        compressed = raw.read(2) == b"\x1f\x8b"
        raw.seek(0)
        if compressed:
            with gzip.GzipFile(fileobj=raw) as data, mzml.MzML(data, use_index=False, cv=cv) as f:
                yield f, False
        elif indexed:
            with mzml.PreIndexedMzML(raw, cv=cv) as f:
                yield f, True
        else:
            with mzml.MzML(raw, use_index=False, cv=cv) as f:
                yield f, False


def _decode(row, source):
    profile = "profile spectrum" in row
    if profile == ("centroid spectrum" in row):
        raise ValueError("Ambiguous spectrum representation")
    positive, negative = "positive scan" in row, "negative scan" in row
    if positive and negative:
        raise ValueError("Conflicting polarities")
    units = {str(k): getattr(k, "unit_accession", None) for k in row if k.endswith(" array")}
    if units.get("m/z array") not in (None, "MS:1000040"):
        raise ValueError("Unrecognized mass unit")
    x = np.asarray(row["m/z array"], dtype=float)*THOMSON
    if x.size != int(row["defaultArrayLength"]):
        raise ValueError("Truncated mass array")
    coords = [(LEVEL, row["ms level"])]
    scans = row.get("scanList", {}).get("scan", [])
    if len(scans) > 1:
        raise ValueError("Select a single acquisition before interpreting combined scans")
    if scans and "scan start time" in scans[0]:
        time = scans[0]["scan start time"]
        factor = {"minute": 60., "second": 1., "millisecond": .001}.get(time.unit_info)
        if factor is None:
            raise ValueError("Missing or unsupported scan clock")
        coords.append((RETENTION, float(time)*factor))
    for i, p in enumerate(row.get("precursorList", {}).get("precursor", [])):
        for j, ion in enumerate(p.get("selectedIonList", {}).get("selectedIon", [])):
            if "selected ion m/z" in ion:
                axis = PRECURSOR._replace(target=(str(i), str(j), p.get("spectrumRef", "external")))
                coords.append((axis, float(ion["selected ion m/z"])*THOMSON))
    for name, unit in units.items():
        if name not in ("m/z array", "intensity array"):
            if name == "charge array":
                coords.append((Axis("charge_state", "1"), row[name]))
            elif "mobility" in name and unit == "UO:0000028":
                coords.append((Axis("drift_time", "s"), np.asarray(row[name], float)*.001))
            else:
                raise ValueError(f"Unsupported aligned array: {name} ({unit})")
    kind = SampledSpectrum if profile else CentroidSpectrum
    measure = row.get("MSDesign measure", "sample" if profile else "unknown")
    origins = [Origin(source, row["id"])]
    for name, key, channel in json.loads(row.get("MSDesign sources", "[]")):
        origins.append(Origin(name, key, tuple(channel) if channel is not None else None))
    steps = tuple(json.loads(row.get("MSDesign processing", "[]")))
    if "dataProcessingRef" in row:
        steps += (row["dataProcessingRef"],)
    return kind(MASS, x, row["intensity array"], units.get("intensity array") or "unknown",
                measure, tuple(origins), row.get("MSDesign condition"),
                1 if positive else -1 if negative else None, coordinates=tuple(coords), processing=steps)


def read_spectrum(path, spectrum_id, *, source):
    """Use a file identity supplied by the caller. No filename-derived scientific IDs."""
    if not isinstance(spectrum_id, str) or not spectrum_id:
        raise ValueError("Supply a native spectrum ID")
    with _open(path, True) as (reader, indexed):
        if indexed:
            return _decode(reader[spectrum_id], source)
        for row in reader:
            if row["id"] == spectrum_id:
                return _decode(row, source)
    raise KeyError(spectrum_id)


def spectra(path, *, source):
    with _open(path, False) as (reader, _):
        for row in reader:
            yield _decode(row, source)

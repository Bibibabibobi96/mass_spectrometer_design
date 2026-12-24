"""Named linear electric responses on installed Cartesian grids."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property, partial
from math import fsum
from types import MappingProxyType

import numpy as np

from ..geometry.electrodes import Body
from ..geometry.placement import Placement
from ..geometry.shapes import ObservationPlane, box_faces
from ..physics.quantities import Channel, array64, channel_key, immutable, real64
from .coverage import Coverage
from .drive import StaticDrive
from .grid import batch_nodes, interpolate, missing_cuts, nodes_at
from .query import Region, sample_regions
from .samples import FieldSample, FieldStatus
from .wiring import DriveTable, Wiring


def _steps(baseline, endpoints):
    base = {k: real64(v) for k, v in baseline.items()}
    for axis, row in endpoints.items():
        if set(row) != set(base) or {k for k in base if real64(row[k]) != base[k]} != {axis}:
            raise ValueError("response endpoint changes the wrong electrode")
        yield axis, real64(real64(row[axis])-base[axis])


def endpoint_weights(baseline, endpoints, voltages_v):
    """Affine coefficients for full solves, baseline first then the declared endpoint order."""
    if not endpoints or set(endpoints) != set(voltages_v):
        raise ValueError("Operating voltages must match response axes")
    weights = [real64((real64(voltages_v[k])-real64(baseline[k]))/step)
               for k, step in _steps(baseline, endpoints)]
    return (real64(fsum([1., *(-w for w in weights)])), *weights)


@dataclass(frozen=True, eq=False)
class GridDomain:
    """Local SI nodes in x,y,z order. Static vector map or electric response basis."""

    name: str
    axes_m: tuple[np.ndarray, np.ndarray, np.ndarray]
    fixed_v_m: np.ndarray | None = None
    per_volt: Mapping[Channel, np.ndarray] = field(default_factory=dict)
    solids: tuple[Body, ...] = ()
    placement: Placement = field(default_factory=Placement)
    reference_v: Mapping[Channel, float] | None = None
    magnetic_t: np.ndarray | None = None
    problem: str | None = None
    breaks_s = ()
    _cuts: tuple[ObservationPlane, ...] = field(init=False, repr=False)

    @classmethod
    def from_samples(cls, name, axes_m, points_m, *, electric_v_m=None, magnetic_t=None,
                     solids=(), placement=Placement(), problem=None):
        """One static Cartesian snapshot, local SI coordinates, last axis varies fastest."""
        axes = tuple(array64(a) for a in axes_m)
        if len(axes) != 3 or any(a.ndim != 1 for a in axes) or (electric_v_m is None) == (magnetic_t is None):
            raise ValueError("Specify three axes and one static vector field")
        shape = tuple(map(len, axes))
        p = array64(points_m)
        values = array64(electric_v_m if magnetic_t is None else magnetic_t, allow_missing=True)
        if p.shape != (np.prod(shape), 3) or values.shape != p.shape:
            raise ValueError("Align field samples with complete grid")
        xyz = p.reshape(*shape, 3)
        for i, a in enumerate(axes):
            expected = a.reshape(tuple(-1 if j == i else 1 for j in range(3)))
            if not np.allclose(xyz[..., i], expected, rtol=8*np.finfo(float).eps, atol=0.):
                raise ValueError("Field points differ from xyz coordinates or order")
        grid = values.reshape(*shape, 3)
        return cls(name, axes, fixed_v_m=grid if magnetic_t is None else None,
                   magnetic_t=grid if magnetic_t is not None else None,
                   solids=solids, placement=placement, problem=problem)

    @classmethod
    def from_endpoints(cls, name, axes_m, *, baseline_v, baseline_v_m, endpoints_v, endpoints_v_m,
                       solids=(), placement=Placement(), problem=None):
        """One shared boundary problem and grid. Convert full solves to differences once."""
        if not endpoints_v or set(endpoints_v) != set(endpoints_v_m):
            raise ValueError("Match endpoints to voltage axes")
        base = array64(baseline_v_m, allow_missing=True)
        increments = {}
        for key, step in _steps(baseline_v, endpoints_v):
            value = array64(endpoints_v_m[key], allow_missing=True)
            if value.shape != base.shape:
                raise ValueError("Full endpoints must share baseline grid")
            increments[key] = (value-base)/step
        reference = {key: baseline_v[key] for key in increments}
        return cls(name, axes_m, base, increments, solids, placement, reference, problem=problem)

    def __post_init__(self):
        if self.problem is not None and (type(self.problem) is not str or not self.problem.strip()):
            raise ValueError("Joint physical problem requires definite revision")
        if type(self.name) is not str or not self.name.strip() or type(self.placement) is not Placement:
            raise ValueError("Specify field domain name and rigid pose")
        solids = tuple(self.solids)
        if any(type(s) is not Body for s in solids):
            raise ValueError("Field domain accepts local solids only, no design callbacks")
        for solid in solids:
            solid.contains((0., 0., 0.))  # Reject unsupported point queries before tracking.
        axes = tuple(immutable(array64(axis)) for axis in self.axes_m)
        if len(axes) != 3 or any(a.ndim != 1 or len(a) < 2 or np.any(np.diff(a) <= 0) for a in axes):
            raise ValueError("Specify three increasing axes with two points each")
        shape = (*map(len, axes), 3)
        cuts = set()

        def snapshot(data):
            values = array64(data, allow_missing=True)
            if values.shape != shape:
                raise ValueError("Expected three components per xyz node, NaN for missing")
            # A thin invalid stencil can fit entirely between two RK stages.
            if np.isnan(values).any():
                missing = np.isnan(values).any(axis=-1)
                cuts.update(missing_cuts(missing))
            return immutable(values)

        if not isinstance(self.per_volt, Mapping):
            raise ValueError("Specify per-volt responses by channel")
        responses = {channel_key(k): snapshot(v) for k, v in self.per_volt.items()}
        reference = self.reference_v if self.reference_v is not None else dict.fromkeys(responses, 0.)
        if not isinstance(reference, Mapping) or reference.keys() != responses.keys():
            raise ValueError("Reference voltages must match per-volt responses")
        object.__setattr__(self, "reference_v", MappingProxyType({k: real64(v) for k, v in reference.items()}))
        object.__setattr__(self, "solids", solids)
        object.__setattr__(self, "axes_m", axes)
        if self.magnetic_t is not None:
            if self.fixed_v_m is not None or responses:
                raise ValueError("Electric and magnetic maps require separate coverage")
            object.__setattr__(self, "magnetic_t", snapshot(self.magnetic_t))
        elif self.fixed_v_m is not None:
            object.__setattr__(self, "fixed_v_m", snapshot(self.fixed_v_m))
        else:
            raise ValueError("Specify electric or magnetic field, unknown cannot default to zero")
        object.__setattr__(self, "per_volt", MappingProxyType(responses))
        planes = []
        for i, j in sorted(cuts):
            point = np.zeros(3)
            point[i] = axes[i][j]
            face = ObservationPlane(f"axis{i}-{j}", point, normal=np.eye(3)[i])
            planes.append(face.placed(self.placement, instance=self.name))
        object.__setattr__(self, "_cuts", tuple(planes))

    def _region(self, drives=None, window=None):
        if drives is None and self.per_volt:
            raise ValueError("Bind all drives before using voltage response")
        faces = box_faces(self.axes_m, self.placement, self.name) if window is None else window.active_faces
        return Region(tuple(faces),
                      partial(self._sample, drives=drives),
                      tuple(s.placed(self.placement) for s in self.solids), self._cuts,
                      batch=partial(self._batch, drives=drives), channels=len(self.per_volt))

    @cached_property
    def regions(self):
        return (self._region(),)

    def sample(self, position_m, time_s):
        return sample_regions(self.regions, position_m, time_s)

    def _nodes(self, position_m):
        point = self.placement.local_position(position_m)
        return nodes_at(self.axes_m, point, self.placement.local_roundoff_m(position_m))

    def _batch(self, positions, times, quantity, *, drives):
        magnetic = self.magnetic_t is not None
        if quantity != ("magnetic_t" if magnetic else "electric_v_m"):
            return None
        local = self.placement.local_position(positions)
        inside, nodes = batch_nodes(self.axes_m, local, self.placement.local_roundoff_m(positions))
        status = np.where(inside, "valid", "outside")
        values = np.full_like(positions, np.nan)
        if not inside.any():
            return values, status

        rows = np.flatnonzero(inside)
        terms = [interpolate(self.magnetic_t if magnetic else self.fixed_v_m, nodes, rows)]
        if drives:
            for key, volts in drives.series_v(times[rows]).items():
                delta = volts - self.reference_v[key]
                active = np.flatnonzero(delta)
                if len(active):
                    term = np.zeros_like(terms[0])
                    term[active] = delta[active, None] * interpolate(self.per_volt[key], nodes, rows[active])
                    terms.append(term)
        result = terms[0]
        if len(terms) > 1:
            entries = zip(*(a.flat for a in terms), strict=True)
            result = np.fromiter(map(fsum, entries), float, result.size).reshape(result.shape)
        missing = np.isnan(result).any(axis=1)
        status[rows[missing]] = "missing"
        values[rows[~missing]] = self.placement.vector(result[~missing])
        return values, status

    def _sample(self, position_m, time_s, *, drives):
        nodes = self._nodes(position_m)
        if not nodes:
            return FieldSample(FieldStatus.OUTSIDE)

        def interpolate(data):
            return sum(weight * data[index] for index, weight in nodes)

        magnetic = self.magnetic_t is not None
        terms = [interpolate(self.magnetic_t if magnetic else self.fixed_v_m)]
        for key, voltage in (drives.voltages_v(time_s).items() if drives else ()):
            voltage -= self.reference_v[key]
            if voltage:
                terms.append(voltage * interpolate(self.per_volt[key]))
        # Near a field null the residual must not depend on channel insertion order.
        result = tuple(map(fsum, zip(*terms, strict=True)))
        if np.isnan(result).any():
            return FieldSample(FieldStatus.MISSING)
        lab = self.placement.vector(result)
        if magnetic:
            return FieldSample(FieldStatus.VALID, magnetic_t=lab)
        return FieldSample(FieldStatus.VALID, electric_v_m=lab)


@dataclass(frozen=True)
class ResponseBasis:
    """Multiple grids require an explicit, independently checked joint coverage."""

    domains: tuple[GridDomain, ...]
    wiring: Wiring | None = None
    coverage: Coverage | None = None

    def __post_init__(self):
        domains = tuple(self.domains)
        if not domains or any(type(d) is not GridDomain or d.fixed_v_m is None for d in domains):
            raise ValueError("Response basis needs independent domains")
        if len({d.name for d in domains}) != len(domains):
            raise ValueError("Duplicate domain name")
        if any(d.per_volt.keys() != domains[0].per_volt.keys() for d in domains[1:]):
            raise ValueError("All domains must share response channels")
        if self.coverage is None:
            if len(domains) != 1:
                raise ValueError("Multiple grids require joint problem and trusted coverage")
        else:
            by_name = {d.name: d for d in domains}
            if by_name.keys() != {w.source for w in self.coverage.windows}:
                raise ValueError("Field windows differ from grids")
            domains = tuple(by_name[w.source] for w in self.coverage.windows)
            for d, w in zip(domains, self.coverage.windows):
                if d.problem != w.problem:
                    raise ValueError("Missing or mismatched joint problem revision in map")
                h = np.array([np.max(np.diff(axis)) for axis in d.axes_m])
                rotation = np.abs(d.placement.rotation)
                step = rotation @ h if np.all((rotation == 0) | (rotation == 1)) else np.full(3, max(h))
                if (not all(d._nodes(p) for p in w.computed.corners_m)
                        or np.any(step > np.add(w.spacing_m, 4*np.spacing(step)))):
                    raise ValueError("Extent or declared resolution differs from grid")
        object.__setattr__(self, "domains", domains)
        if self.wiring is not None:
            if type(self.wiring) is not Wiring or self.wiring.inputs != domains[0].per_volt.keys():
                raise ValueError("Spatial wiring must match the solved responses")

    def require_reuse(self, problem, *, accuracy=None):
        """Check a requested revision once per reuse, before binding new voltages."""
        if problem is None or problem != self.domains[0].problem:
            raise ValueError("Reuse requires the same confirmed field problem revision")
        if accuracy is not None:
            if self.coverage is None:
                raise ValueError("Checking requested accuracy requires trusted field coverage")
            self.coverage.require(accuracy)

    def at_voltages(self, voltages_v):
        if not isinstance(voltages_v, Mapping):
            raise ValueError("Specify operating voltages by channel")
        return self.driven_by(DriveTable({k: StaticDrive(v) for k, v in voltages_v.items()}, self.wiring))

    def driven_by(self, drives, *, projection=None):
        return SampledField(self, drives, projection)


def _require_projection(spatial, projection, physical):
    """Prove equivalence for every possible input, including offsets and tiny corrections."""
    if (type(projection) is not Wiring or projection.locks or spatial is None or physical is None
            or spatial.rows.keys() != physical.rows.keys() or spatial.inputs != projection.rows.keys()):
        raise ValueError("Response projection must cover exactly the spatial modes and groups")
    for key, row in spatial.rows.items():
        offset, gains = Fraction(row.offset_v), {}
        for mode, factor in row.gains.items():
            term = projection.rows[mode]
            offset += Fraction(factor) * Fraction(term.offset_v)
            for k, gain in term.gains.items():
                gains[k] = gains.get(k, 0) + Fraction(factor) * Fraction(gain)
        if (offset != physical.rows[key].offset_v
                or {k: v for k, v in gains.items() if v} != physical.rows[key].gains):
            raise ValueError(f"Spatial modes do not reproduce the full wiring for {key}")


@dataclass(frozen=True)
class SampledField:
    """A working point shares the response arrays. No scan-specific full grid copy."""

    basis: ResponseBasis
    drives: DriveTable
    projection: Wiring | None = None
    _coefficients: DriveTable = field(init=False, repr=False)

    def __post_init__(self):
        if type(self.basis) is not ResponseBasis or type(self.drives) is not DriveTable:
            raise ValueError("Specify response basis and named drives")
        coefficients = self.drives
        if self.projection is not None:
            _require_projection(self.basis.wiring, self.projection, self.drives.wiring)
            coefficients = self.projection.bind(self.drives.channels)
        elif self.basis.wiring is not None:
            if self.drives.wiring is None or self.drives.wiring.rows != self.basis.wiring.rows:
                raise ValueError("Independent response wiring or common offset changed")
            # The spatial increments already contain the signed electrode gains.
            coefficients = DriveTable(self.drives.channels)
        coefficients.require_channels(self.basis.domains[0].per_volt)
        object.__setattr__(self, "_coefficients", coefficients)

    @property
    def breaks_s(self):
        return self.drives.breaks_s

    @cached_property
    def regions(self):
        if self.basis.coverage is None:
            return (self.basis.domains[0]._region(self._coefficients),)
        return tuple(d._region(self._coefficients, w)
                     for d, w in zip(self.basis.domains, self.basis.coverage.windows))

    def sample(self, position_m, time_s):
        return sample_regions(self.regions, position_m, time_s)

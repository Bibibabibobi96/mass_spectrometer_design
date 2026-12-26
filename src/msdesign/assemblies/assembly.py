"""Hierarchical installation of independent designs, without a prescribed flight route."""

from collections.abc import Mapping
from dataclasses import dataclass, field, is_dataclass, replace
from functools import cached_property
from types import MappingProxyType

import numpy as np

from ..fields.wiring import DriveTable, PartialDrives, PhaseLock, Wiring
from ..geometry.electrodes import BodySet, potential_groups
from ..geometry.layout import Instance, Layout
from ..geometry.placement import Placement, align
from ..physics.parameters import input_types
from ..physics.quantities import Channel, channel_key, real64, vector


def geometry_only(design):
    """Project only declared geometric inputs. Preserve shared definitions by identity."""
    memo = {}

    def project(value):
        key = id(value)
        if key not in memo:
            if getattr(type(value), "geometric_inputs_only", False):
                return value
            if not hasattr(type(value), "project_geometry"):
                raise TypeError("Select an editable physical design for a geometry delivery")
            memo[key] = value, value.project_geometry(project)
        return memo[key][1]

    return project(design)


def installed_design(design):
    """Expand a named installation only for operations on its physical children."""
    result = getattr(design, "assembly", design)
    if result is not design and type(result) is not Assembly:
        raise TypeError("Expected a physical assembly")
    return result


def as_assembly(design, *, instance="part"):
    """Offer the same installed operations for a component, free or named assembly."""
    installed = installed_design(design)
    if isinstance(installed, Assembly):
        return installed
    return Assembly((Mount(instance, design),))


def design_inputs(item, drives=None):
    """Select an editable design and its independent settings, never overriding an operating point."""
    design = getattr(item, "design", item)
    if design is not item:
        if drives is not None:
            raise ValueError("The operating point already specifies its own supplies")
        drives = item.drives
    if drives is None:
        return design, None
    wiring = as_assembly(design).wiring()
    if not wiring or type(drives) not in (DriveTable, PartialDrives):
        raise ValueError("Select installed supply settings")
    if drives.wiring is None:
        wiring.settings(drives.channels)
    elif drives.wiring != wiring:
        raise ValueError("Select drives with matching installed wiring")
    return design, drives.channels


def _edit_links(design, replacements=None):
    """Walk free mounts once per definition. Preserve internal aliases and untouched branches."""
    detach = replacements is None
    memo = {} if detach else replacements

    def edit(part):
        if id(part) not in memo:
            if isinstance(part, Assembly):
                mounts = tuple(m if (child := edit(m.part)) is m.part else replace(m, part=child)
                               for m in part.mounts)
                changed = detach or any(a is not b for a, b in zip(mounts, part.mounts))
                result = replace(part, mounts=mounts) if changed else part
            else:
                result = replace(part) if detach else part
            memo[id(part)] = result
        return memo[id(part)]

    return edit(design)


def independent_design(design):
    """Separate the free definitions from other uses without copying immutable scientific arrays."""
    return _edit_links(design)


def renamed_path(path, instance, name):
    """Only the exact occurrence and its descendants change names."""
    if path == instance or path.startswith(instance + "/"):
        return instance[:instance.rfind("/") + 1] + name + path[len(instance):]
    return path


def datums(part):
    """Local reference frames, qualified through nested installations."""
    child = installed_design(part)
    if not isinstance(child, Assembly):
        return getattr(child, "frames", {})
    nested = {f"{m.name}/{key}": m.placement.compose(pose)
              for m in child.installed.values() for key, pose in datums(m.part).items()}
    return {**getattr(part, "frames", {}), **nested}


@dataclass(frozen=True)
class Alignment:
    """Keep one local frame relative to the frame of an earlier sibling."""
    relative_to: str
    reference: str
    local: str
    gap_m: float = 0.
    lateral_m: tuple[float, float] = (0., 0.)
    roll_rad: float = 0.
    opposed: bool = False

    def __post_init__(self):
        if type(self.opposed) is not bool or not all(name.strip() for name in (self.relative_to, self.reference, self.local)):
            raise ValueError("An alignment needs a sibling and two frame names")
        object.__setattr__(self, "lateral_m", vector(self.lateral_m, 2))
        real64(self.gap_m)
        real64(self.roll_rad)

    def resolve(self, mounted, part):
        anchor = mounted[self.relative_to]
        target = anchor.placement.compose(datums(anchor.part)[self.reference])
        return align(datums(part)[self.local], target, gap_m=self.gap_m,
                     lateral_m=self.lateral_m, roll_rad=self.roll_rad, opposed=self.opposed)


@dataclass(frozen=True)
class Mount:
    name: str
    part: object
    placement: Placement | Alignment = field(default_factory=Placement)

    def __post_init__(self):
        if (type(self.name) is not str or self.name.strip() != self.name or not self.name
                or "/" in self.name or self.name in {".", ".."} or type(self.placement) not in (Placement, Alignment)):
            raise ValueError("Mount requires one local name and placement or alignment")
        cls = type(self.part)
        params = getattr(cls, "__dataclass_params__", None)
        physical = callable(getattr(cls, "wiring", None)) or any(
            hasattr(cls, key) for key in ("assembly", "electrodes", "frames"))
        if not physical or params is None or not params.frozen:
            raise ValueError("Mount requires an immutable physical design")

    def project_geometry(self, project):
        return replace(self, part=project(self.part))


@dataclass(frozen=True)
class Assembly:
    mounts: tuple[Mount, ...]
    shared: tuple[tuple[Channel, Channel], ...] | None = ()
    locks: tuple[PhaseLock, ...] = ()
    platform: Channel | None = None

    def __post_init__(self):
        mounts = tuple(self.mounts)
        if not mounts or any(type(m) is not Mount for m in mounts):
            raise ValueError("Install one or more mounts")
        if len({m.name for m in mounts}) != len(mounts):
            raise ValueError("Duplicate local mount name")
        object.__setattr__(self, "mounts", mounts)
        if any(isinstance(m.placement, Alignment) for m in mounts):
            self.installed
        if self.shared is not None:
            object.__setattr__(self, "shared", tuple((channel_key(k), channel_key(v)) for k, v in self.shared))
        elif self.locks or self.platform is not None:
            raise ValueError("Phase locks and a platform need a wiring design")
        if self.platform is not None and channel_key(self.platform)[0] not in self.instances:
            raise ValueError("Name the platform at an installed instance")
        object.__setattr__(self, "locks", tuple(self.locks))
        if any(type(t) is not PhaseLock for t in self.locks):
            raise ValueError("Expected oscillator locks")

    @cached_property
    def installed(self):
        placed = {}
        for m in self.mounts:
            if isinstance(m.placement, Alignment):
                try:
                    m = replace(m, placement=m.placement.resolve(placed, m.part))
                except (KeyError, AttributeError) as error:
                    raise ValueError("Alignment requires named frames on an earlier sibling and this part") from error
            placed[m.name] = m
        return MappingProxyType(placed)

    def _leaves(self, prefix, pose):
        for m in self.installed.values():
            name = prefix + m.name
            installed = pose.compose(m.placement)
            part = installed_design(m.part)
            if isinstance(part, Assembly):
                yield from part._leaves(name + "/", installed)
            else:
                yield name, (m.part, installed)

    @cached_property
    def instances(self):
        return MappingProxyType(dict(self._leaves("", Placement())))

    def frame(self, instance, name):
        """Resolve the same local datum accepted by Alignment, including nested mounts."""
        if "/" in name:
            path, name = name.rsplit("/", 1)
            instance += "/" + path
        mount = self.extract(instance, installed=True)
        return mount.placement.compose(mount.part.frames[name])

    def extract(self, instance, *, installed=False):
        """Follow one explicit installation, preserving the composed pose only on request."""
        pose, part = Placement(), self
        for key in instance.split("/"):
            part = installed_design(part)
            if not isinstance(part, Assembly):
                raise KeyError(instance)
            mount = part.installed[key]
            pose, part = pose.compose(mount.placement), mount.part
        return Mount(key, part, pose) if installed else part

    def _free(self, prefix=""):
        for m in self.mounts:
            path = prefix + m.name
            yield path, m.part
            if isinstance(m.part, Assembly):
                yield from m.part._free(path + "/")

    def uses(self, design):
        """Preview the exact free installations affected by a shared edit."""
        return (path for path, part in self._free() if part is design)

    def renamed(self, instance, name):
        """Rename one free occurrence, including exact frame and terminal references at every ancestor."""
        key, _, rest = instance.partition("/")
        child = self.extract(key)
        if rest:
            if not isinstance(child, Assembly):
                raise ValueError("Rename only free installations")
            child = child.renamed(rest, name)
        def path(s):
            return renamed_path(s, instance, name)

        def channel(k):
            return path(k[0]), k[1]

        mounts = []
        for m in self.mounts:
            pose = m.placement
            if isinstance(pose, Alignment):
                anchor, ref = path(pose.relative_to + "/" + pose.reference).split("/", 1)
                local = path(m.name + "/" + pose.local).split("/", 1)[1]
                pose = replace(pose, relative_to=anchor, reference=ref, local=local)
            mounts.append(Mount(path(m.name), child if m.name == key else m.part, pose))
        return Assembly(tuple(mounts),
                        None if self.shared is None else tuple((channel(a), channel(b)) for a, b in self.shared),
                        tuple(PhaseLock(channel(t.reference), channel(t.follower), t.phase_rad) for t in self.locks),
                        channel(self.platform) if self.platform else None)

    def detached(self, instance):
        """Break the chosen link, retaining sharing within the separated branch."""
        return self.with_part(instance, independent_design(self.extract(instance)))

    def with_part(self, instance, part, *, shared=False):
        """Replace one occurrence, or all explicit uses of one shared design."""
        name, sep, rest = instance.partition("/")
        current = self.extract(name)
        if shared:
            original = self.extract(instance)
            if instance not in self.uses(original):
                raise ValueError("Edit named designs by their independent inputs")
            return _edit_links(self, {id(original): part})
        if sep:
            if not isinstance(current, Assembly):
                raise KeyError(instance)
            part = current.with_part(rest, part)
        return replace(self, mounts=tuple(replace(m, part=part) if m.name == name else m for m in self.mounts))

    def births(self, instance, local):
        """Install original birth states once, preserving IDs, times, weights and cohort."""
        if local.state_kind not in {"birth", "cloud", "flux"}:
            raise ValueError("Install only original sources, never restart an intermediate crossing")
        _, pose = self.instances[instance]
        return replace(local, position_m=pose.position(local.position_m),
                       velocity_m_s=pose.vector(local.velocity_m_s))

    def refinements(self, instance, **settings):
        part, pose = self.instances[instance]
        return tuple(r.placed(pose, instance=instance) for r in part.refinements(**settings))

    @cached_property
    def body_members(self):
        """Placed physical bodies, empty on a reference-only installation."""
        members = []
        for key, (part, pose) in self.instances.items():
            bodies = getattr(part, "bodies", None)
            if bodies is None:
                bodies = (e.body for e in part.electrodes)
            members.extend((key, body.placed(pose)) for body in bodies)
        return tuple(members)

    @property
    def envelope_m(self):
        """Conservative bounds of all installed bodies and ideal grids, or no geometry."""
        boxes = [b.bounds_m for _, b in self.body_members] + [g.bounds_m for g in self.ideal_grids]
        if not boxes:
            return None
        points = np.asarray(boxes).reshape(-1, 3)
        return points.min(axis=0), points.max(axis=0)

    def solids(self, name):
        """Mechanical projection for editing, viewing and exchange."""
        return BodySet(name, self.body_members)

    @cached_property
    def mechanical_keys(self):
        """Nonconducting hardware, including parts installed alongside electrodes."""
        return frozenset((key, body.name) for key, (part, _) in self.instances.items()
                         for body in (part.bodies if getattr(part, "mechanical", False)
                                      else getattr(part, "mechanical_bodies", ())))

    @cached_property
    def ideal_grids(self):
        return tuple(replace(g, plane=g.plane.placed(pose, instance=key))
                     for key, (part, pose) in self.instances.items()
                     for g in getattr(part, "ideal_grids", ()))

    @property
    def required_bores(self):
        return tuple((key, body) for key, (part, _) in self.instances.items()
                     for body in getattr(part, "required_bores", ()))

    def electrical(self, name):
        """Check installed conductors, transparent surfaces and public connections together."""
        electrodes = self.layout(name).electrode_geometry
        wiring = self.wiring()
        groups = potential_groups(electrodes.members, self.ideal_grids)
        if not wiring or set(groups) != wiring.rows.keys():
            raise ValueError("Installed electrical boundaries and potential groups differ")
        return electrodes, wiring

    def layout(self, name, *, electrodes=True, planes=False):
        """Project only requested facts. Missing capabilities must never drop an instance."""
        if not (electrodes or planes):
            raise ValueError("Specify geometry or observations")
        return Layout(name, tuple(
            Instance(key, pose, electrodes=part.electrodes if electrodes else (),
                     planes=part.planes if planes else ())
            for key, (part, pose) in self.instances.items()))

    def wiring(self, instance=None):
        """Only exposed inputs of each child may be connected at the parent."""
        if self.shared is None:
            raise ValueError("Missing assembly wiring")
        prefix = "" if instance is None else instance + "/"

        def scoped(key):
            return prefix + key[0], key[1]

        parts = []
        for mount in self.mounts:
            name = prefix + mount.name
            child = installed_design(mount.part)
            part = child.wiring(name)
            if part == ():
                if not isinstance(child, Assembly) and child.electrodes != ():
                    raise ValueError(f"Unwired electrodes on {name}")
                continue
            if not isinstance(child, Assembly) and any(
                    k[0] != name for k in part.rows.keys() | part.inputs):
                raise ValueError(f"Wiring must be local to installed instance {name}")
            parts.append(part)
        if not parts and not (self.shared or self.locks or self.platform):
            return ()
        w = Wiring.join(*parts, shared=((scoped(k), scoped(v)) for k, v in self.shared),
                        locks=(PhaseLock(scoped(t.reference), scoped(t.follower), t.phase_rad)
                               for t in self.locks))
        return w.referenced_to(scoped(self.platform)) if self.platform else w

    def project_geometry(self, project):
        return Assembly(tuple(project(m) for m in self.mounts), shared=None)

    def _links(self):
        groups = {}
        for path, part in self._free():
            groups.setdefault(id(part), []).append(path)
        return {path: paths for paths in groups.values() for path in paths}


def differences(left, right, path=()):
    """Yield paths of unequal independent inputs, ignoring file and definition names."""
    if left is right:
        return
    if isinstance(left, np.generic):
        left = left.item()
    if isinstance(right, np.generic):
        right = right.item()
    if type(left) is type(right) and is_dataclass(type(left)):
        if isinstance(left, Assembly):
            before, after = left._links(), right._links()
            for name in before:
                if name in after and before[name] != after[name]:
                    yield path+("shared_design", name)
        for k in input_types(type(left)):
            yield from differences(getattr(left, k), getattr(right, k), path+(k,))
    elif isinstance(left, Mapping) and isinstance(right, Mapping) and left.keys() == right.keys():
        for k in left:
            yield from differences(left[k], right[k], path+(k,))
    elif type(left) is type(right) is tuple and len(left) == len(right):
        for i, (a, b) in enumerate(zip(left, right)):
            yield from differences(a, b, path+(i,))
    elif type(left) is not type(right) or isinstance(left, (tuple, Mapping)) or not np.array_equal(left, right):
        yield path

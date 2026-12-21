"""Hierarchical installation of independent designs, without a prescribed flight route."""

from dataclasses import dataclass, field, replace
from functools import cached_property
from types import MappingProxyType

from ..fields.wiring import Channel, PhaseLock, Wiring, channel_key
from ..geometry.layout import Instance, Layout
from ..geometry.placement import Placement


@dataclass(frozen=True)
class Mount:
    name: str
    part: object
    placement: Placement = field(default_factory=Placement)

    def __post_init__(self):
        if (type(self.name) is not str or self.name.strip() != self.name or not self.name
                or "/" in self.name or self.name in {".", ".."} or type(self.placement) is not Placement):
            raise ValueError("Mount requires one local name and a rigid placement")
        params = getattr(type(self.part), "__dataclass_params__", None)
        if params is None or not params.frozen:
            raise ValueError("Mount requires an immutable design")


@dataclass(frozen=True)
class Assembly:
    mounts: tuple[Mount, ...]
    shared: tuple[tuple[Channel, Channel], ...] = ()
    locks: tuple[PhaseLock, ...] = ()

    def __post_init__(self):
        mounts = tuple(self.mounts)
        if not mounts or any(type(m) is not Mount for m in mounts):
            raise ValueError("Install one or more mounts")
        if len({m.name for m in mounts}) != len(mounts):
            raise ValueError("Duplicate local mount name")
        object.__setattr__(self, "mounts", mounts)
        object.__setattr__(self, "shared", tuple((channel_key(k), channel_key(v)) for k, v in self.shared))
        object.__setattr__(self, "locks", tuple(self.locks))
        if any(type(t) is not PhaseLock for t in self.locks):
            raise ValueError("Expected oscillator locks")

    def _leaves(self, prefix, pose):
        for m in self.mounts:
            name = prefix + m.name
            installed = pose.compose(m.placement)
            if isinstance(m.part, Assembly):
                yield from m.part._leaves(name + "/", installed)
            else:
                yield name, (m.part, installed)

    @cached_property
    def instances(self):
        return MappingProxyType(dict(self._leaves("", Placement())))

    def frame(self, instance, name):
        part, pose = self.instances[instance]
        return pose.compose(part.frames[name])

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
        prefix = "" if instance is None else instance + "/"

        def scoped(key):
            return prefix + key[0], key[1]

        parts = []
        for mount in self.mounts:
            name = prefix + mount.name
            part = mount.part.wiring(name)
            if part == ():
                if not isinstance(mount.part, Assembly) and mount.part.electrodes != ():
                    raise ValueError(f"Unwired electrodes on {name}")
                continue
            if not isinstance(mount.part, Assembly) and any(
                    k[0] != name for k in part.rows.keys() | part.inputs):
                raise ValueError(f"Wiring must be local to installed instance {name}")
            parts.append(part)
        if not parts and not (self.shared or self.locks):
            return ()
        return Wiring.join(*parts, shared=((scoped(k), scoped(v)) for k, v in self.shared),
                           locks=(PhaseLock(scoped(t.reference), scoped(t.follower), t.phase_rad)
                                  for t in self.locks))

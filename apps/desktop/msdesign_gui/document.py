"""One immutable editor snapshot. Scientific validation remains callable without Qt."""
from dataclasses import dataclass, replace
from functools import cached_property
from types import MappingProxyType

from msdesign.assemblies.assembly import Assembly, Mount, as_assembly, installed_design, renamed_path
from msdesign.assemblies.designs.coaxial_oa_tof.instrument import OperatingPoint
from msdesign.assemblies.designs.wehnelt_gun.design import GunSetup
from msdesign.components.part.part import Part
from msdesign.fields.wiring import DriveTable
from msdesign.geometry.electrodes import Body, Electrode, potential_groups
from msdesign.geometry.solids import external_members
from msdesign.model_io import Contents, geometry_only, save_model, save_package


@dataclass(frozen=True)
class Document:
    design: object
    channels: object = None

    def __post_init__(self):
        if isinstance(self.design, Body):
            object.__setattr__(self, "design", Part((self.design,)))
        elif isinstance(self.design, Electrode):
            object.__setattr__(self, "design", Part((self.design.body,), group=self.design.group))
        channels = dict(self.channels or {})
        object.__setattr__(self, "channels", MappingProxyType(channels))
        if self.design is None:
            if channels:
                raise ValueError("A supply requires a design")
            return
        for part, _ in self.assembly.instances.values():
            if not hasattr(part, "bodies") and not hasattr(part, "electrodes"):
                raise ValueError(f"{type(part).__name__} is not an editable physical design")
        if channels:
            w = self.wiring
            if channels.keys() == w.inputs:
                w.bind(channels)
                return
            DriveTable(channels)
            obsolete = channels.keys() - w.inputs
            if obsolete:
                raise ValueError(f"Unbind affected supplies before changing topology: {sorted(obsolete)}")
            for lock in w.locks:
                if {lock.reference, lock.follower} <= channels.keys():
                    lock.require(channels)

    @cached_property
    def assembly(self):
        if self.design is None:
            raise ValueError("Add or open a design first")
        return as_assembly(self.design)

    @cached_property
    def wiring(self):
        w = self.assembly.wiring()
        if not w:
            raise ValueError("No potential groups")
        return w

    def electrical(self):
        assembly = self.assembly
        geometry, w = assembly.electrical("Instrument")
        groups = potential_groups(geometry.members, assembly.ideal_grids)
        return geometry, w, groups, w.input_order(groups)

    def references(self):
        if self.design is None:
            return ()
        return tuple(dict.fromkeys(m for _, b in self.assembly.body_members for m in external_members(b.shape)))

    def table(self):
        return self.wiring.bind(self.channels)

    def assign(self, changes):
        channels = dict(self.channels)
        for k, drive in changes.items():
            if drive is None:
                channels.pop(k, None)
            else:
                channels[k] = drive
        return replace(self, channels=channels)

    def replace_part(self, path, part, *, shared=False):
        if not path:
            return replace(self, design=part)
        if not isinstance(self.design, Assembly):
            raise ValueError("Edit the independent design inputs")
        return replace(self, design=self.design.with_part(path, part, shared=shared))

    def renamed(self, path, name):
        return Document(self.design.renamed(path, name),
                        {(renamed_path(k, path, name), s): d for (k, s), d in self.channels.items()})

    def insert(self, m):
        if self.design is None:
            return Document(Assembly((m,)))
        a = self.design
        if not isinstance(a, Assembly):
            if installed_design(a) is a:
                a = self.assembly
            else:
                if self.channels:
                    raise ValueError("Save the wired instrument and insert it as a subassembly")
                a = Assembly((Mount("instrument", a),))
        return replace(self, design=replace(a, mounts=(*a.mounts, m)))

    def save(self, path, *, scope="document"):
        if path.exists():
            raise FileExistsError("Choose a new revision. Existing files are never overwritten.")
        self.assembly
        model = self.design
        if scope == "geometry":
            model = geometry_only(model)
        elif scope == "document" and self.channels:
            settings = (self.table() if self.channels.keys() == self.wiring.inputs
                        else DriveTable(self.channels))
            model = Contents(dict(design=model, drives=settings))
        elif scope not in ("design", "document"):
            raise ValueError("Unknown delivery scope")
        if path.name.lower().endswith(".msd.zip"):
            save_package(path, model)
        elif path.name.lower().endswith(".msd.json"):
            save_model(path, model)
        else:
            raise ValueError("Use .msd.json or .msd.zip")

    @classmethod
    def selected(cls, read, key=None, drive_key=None):
        keys = (key, drive_key) if drive_key else (key,)
        if key is None:
            design, drives = read(), None
        else:
            selected = read(keys).items
            design, drives = selected[key], selected.get(drive_key)
        if isinstance(design, GunSetup):
            if drives is not None:
                raise ValueError("A gun setup owns the bias selection")
            return cls(design.design, design.bias.channels() if design.bias else None)
        if isinstance(design, OperatingPoint):
            if drives is not None:
                raise ValueError("The operating point already contains drives")
            design, drives = design.design, design.drives
        if drives is not None:
            if not isinstance(drives, DriveTable) or (drives.wiring is not None
                    and drives.wiring != as_assembly(design).wiring()):
                raise ValueError("Select drives with matching installed wiring")
        return cls(design, drives.channels if drives is not None else None)

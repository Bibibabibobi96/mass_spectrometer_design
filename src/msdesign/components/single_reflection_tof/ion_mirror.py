"""Independent one- or two-stage reflectron with a field-free flight interval."""

from dataclasses import dataclass

import numpy as np

from ...fields.electric import AxialField
from ...geometry.electrodes import Electrode
from ...geometry.shapes import ObservationPlane


@dataclass(frozen=True)
class Reflectron:
    field: AxialField
    planes: tuple[ObservationPlane, ...]
    electrodes: tuple[Electrode, ...]
    potentials_v: dict

    def trace(self, source, *, tracer, stop_s):
        has_detector = any(e.name == "detector" for e in self.electrodes)
        return tracer(source, self.field, planes=self.planes, stop_s=stop_s,
                      backplate=True, stop_on=(("tof", "detector"), -1) if has_detector else None)


def reflectron(*, drift_m, stages_m, potentials_v, entrance_z_m=0., center_m=(0., 0.),
               bore_radius_m=None, ring_radius_m=None, ring_thickness_m=None, ring_counts=None,
               shield_radius_m=None, shield_wall_m=None, shield_back_z_m=None,
               shield_cap_m=None, shield_gap_m=None, detector_z_m=None, detector_center_m=(0., 0.),
               detector_radius_m=None, detector_thickness_m=None):
    """Drift and mirror fields are idealized; supplied mechanical dimensions define solid bodies."""
    lengths = np.asarray((drift_m, *stages_m), dtype=np.float64)
    volts = np.asarray(potentials_v, dtype=np.float64)
    if lengths.shape not in ((2,), (3,)) or volts.shape != lengths.shape or np.any(lengths <= 0):
        raise ValueError("须指定正漂移、一级或两级反射长度及各反射端点电势")
    edges = np.r_[entrance_z_m, entrance_z_m + np.cumsum(lengths)]
    field = AxialField(edges, np.r_[0., -np.diff(volts)/lengths[1:]])
    planes = [ObservationPlane("mirror_entrance", edges[1], instance="tof",
                               radius_m=bore_radius_m, center_m=center_m)]
    if len(lengths) == 3:
        planes.append(ObservationPlane("reflectron_midgrid", edges[2], instance="tof",
                                       radius_m=bore_radius_m, center_m=center_m))
    solids = []
    groups = {"common_ground": 0., "reflectron_entry_grid": volts[0],
              "reflectron_backplate": volts[-1]}
    if len(lengths) == 3:
        groups["reflectron_midgrid"] = volts[1]

    def solid(name, low, high, radius, *, group=None, inner=None, center=center_m):
        solids.append(Electrode(name, group or name, low, high, radius, center, inner))

    if ring_radius_m is not None:
        if bore_radius_m is None or ring_thickness_m is None:
            raise ValueError("反射镜实体须指定孔径和厚度")
        counts = tuple(ring_counts) if ring_counts is not None else (0,) * (len(edges)-2)
        if len(counts) != len(edges)-2 or any(type(n) is not int or n < 0 for n in counts):
            raise ValueError("各级须有非负整数环数")
        for stage, count in enumerate(counts, 1):
            spacing = lengths[stage]/(count+1)
            if count and ring_thickness_m >= spacing:
                raise ValueError("环厚度须小于环间距")
            for index in range(1, count+1):
                name = f"reflectron_stage{stage}_ring_{index}"
                z = edges[stage] + index*spacing
                groups[name] = volts[stage-1] + (volts[stage]-volts[stage-1])*index/(count+1)
                solid(name, z-ring_thickness_m/2, z+ring_thickness_m/2, ring_radius_m,
                      inner=bore_radius_m)
        solid("reflectron_backplate", edges[-1], edges[-1]+ring_thickness_m, ring_radius_m)

    if any(v is not None for v in (shield_radius_m, shield_wall_m, shield_back_z_m,
                                    shield_cap_m, shield_gap_m)):
        if (any(v is None or not np.isfinite(v) for v in
                (shield_radius_m, shield_wall_m, shield_back_z_m, shield_cap_m, shield_gap_m))
                or min(shield_radius_m, shield_wall_m, shield_cap_m) <= 0 or shield_gap_m < 0):
            raise ValueError("屏蔽须有正半径、壁厚、端盖厚度，有限起点及非负轴向间隔")
        far = edges[-1] + (ring_thickness_m or 0.) + shield_gap_m
        near = shield_back_z_m + shield_cap_m
        outer = shield_radius_m + shield_wall_m
        solid("shield_rear_cap", shield_back_z_m, near, outer, group="common_ground")
        solid("shield_wall", near, far, outer, inner=shield_radius_m, group="common_ground")
        solid("shield_front_cap", far, far+shield_cap_m, outer, group="common_ground")

    detector_z = entrance_z_m if detector_z_m is None else detector_z_m
    planes.append(ObservationPlane("detector", detector_z, instance="tof",
                                   radius_m=detector_radius_m, center_m=detector_center_m))
    if detector_thickness_m is not None:
        if detector_radius_m is None:
            raise ValueError("实体探测器需要半径")
        solid("detector", detector_z-detector_thickness_m, detector_z, detector_radius_m,
              group="common_ground", center=detector_center_m)
    return Reflectron(field, tuple(planes), tuple(solids), groups)

"""Bind the installed SIMION HS1 example inside its own adjustable scope."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re

from ...physics.quantities import integer
from ...physics.species import ATOMIC_MASS_KG
from ..gas import ElasticBath
from .inputs import _absolute, _number


@dataclass(frozen=True)
class HS1:
    bath: ElasticBath
    program: Path
    seed: int
    steps_per_mfp: int

    def __post_init__(self):
        object.__setattr__(self, "program", _absolute(self.program))
        if (type(self.bath) is not ElasticBath or not 0 <= integer(self.seed) < 2**31-1
                or integer(self.steps_per_mfp) < 1):
            raise ValueError("须指定均匀气浴、有效的 HS1 种子和平均自由程细分数")

    def settings(self, source):
        self.bath.require_projectile(source)
        gas = self.bath.gas
        x, y, z = (v/1000 for v in gas.velocity_m_s)
        return dict(_mean_free_path_mm=-1, _gas_mass_amu=gas.species.mass_kg/ATOMIC_MASS_KG,
                    _temperature_k=gas.temperature_k, _sigma_m2=self.bath.channel.area_m2,
                    _pressure_pa=gas.ideal_pressure_pa,
                    _vx_bar_gas_mmusec=x, _vy_bar_gas_mmusec=y, _vz_bar_gas_mmusec=z,
                    _steps_per_MFP=self.steps_per_mfp, _random_seed=self.seed+1,
                    _mark_collisions=1, _trace_level=0, _trace_skip=100)

    def bind(self, source):
        raw = self.program.read_bytes()
        if sha256(raw).hexdigest() != "c8f6ef6ce6ee3252e89af68de6dea31d32685ba5f0165494c63673d8ddb58acb":
            raise ValueError("未知 HS1 版本，须核对内部参数、种子及碰撞回调")
        text = raw.decode("ascii").replace("\r\n", "\n")
        values = self.settings(source)
        for key, value in values.items():
            text, n = re.subn(rf"^adjustable {key}\s*=.*$", f"adjustable {key} = {_number(value)}",
                              text, flags=re.MULTILINE)
            if n != 1:
                raise ValueError(f"HS1 参数无法唯一对应 {key}")
        change = "ion_vx_mm, ion_vy_mm, ion_vz_mm = vx, vy, vz"
        if text.count(change) != 1 or text.count("return HS1") != 1:
            raise ValueError("HS1 缺少唯一的碰撞或模块出口")
        text = text.replace(change, "HS1.incident()\n    "+change)
        query = ",".join(f"{key}={key}" for key in values)
        return text.replace("return HS1", "function HS1.bound() return {"+query+"} end\nreturn HS1")

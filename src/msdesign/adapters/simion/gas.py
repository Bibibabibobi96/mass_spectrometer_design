"""Bind the installed SIMION HS1 example inside its own adjustable scope."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re

from ...particles.streams import particle_rngs
from ...physics.quantities import integer
from ...physics.species import ATOMIC_MASS_KG
from ..gas import ElasticBath
from .inputs import _absolute, _number


@dataclass(frozen=True)
class HS1:
    bath: ElasticBath
    program: Path
    sample_group: str
    seed: int
    steps_per_mfp: int

    def __post_init__(self):
        object.__setattr__(self, "program", _absolute(self.program))
        if (type(self.bath) is not ElasticBath or not 0 <= integer(self.seed) < 2**31-1
                or type(self.sample_group) is not str or not self.sample_group.strip()
                or integer(self.steps_per_mfp) < 1):
            raise ValueError("须指定气浴、样本组、有效的 HS1 种子和平均自由程细分数")

    def settings(self, source):
        self.bath.require_projectile(source)
        gas = self.bath.states[0]
        x, y, z = (v/1000 for v in gas.velocity_m_s)
        values = dict(_mean_free_path_mm=-1, _gas_mass_amu=gas.species.mass_kg/ATOMIC_MASS_KG,
                      _temperature_k=gas.temperature_k, _sigma_m2=self.bath.channel.area_m2,
                      _pressure_pa=gas.ideal_pressure_pa,
                      _vx_bar_gas_mmusec=x, _vy_bar_gas_mmusec=y, _vz_bar_gas_mmusec=z,
                      _steps_per_MFP=self.steps_per_mfp, _random_seed=self.seed,
                      _mark_collisions=1, _trace_level=0, _trace_skip=100)

        if len(self.bath.states) > 1:
            profile = self.bath.gas
            for i, x in enumerate(profile.knots_m, 1):
                values[f"_gas_{profile.axis}{i}_mm"] = x*1000
            for i, state in enumerate(profile.states[1:], 2):
                values[f"_pressure{i}_pa"] = state.ideal_pressure_pa
                for axis, v in zip("xyz", state.velocity_m_s):
                    values[f"_v{axis}{i}_gas_mmusec"] = v/1000
        return values

    def bind(self, source):
        raw = self.program.read_bytes()
        if sha256(raw).hexdigest() != "c8f6ef6ce6ee3252e89af68de6dea31d32685ba5f0165494c63673d8ddb58acb":
            raise ValueError("未知 HS1 版本，须核对内部参数、种子及碰撞回调")
        text = raw.decode("ascii").replace("\r\n", "\n")
        values = self.settings(source)
        # A previous ion must not advance the next ion's draws or constrain its first step.
        text = text.replace("local max_timestep", _streams(source, self.seed, self.sample_group))
        text = text.replace("max_timestep", "streams[ion_number][3]")
        text = text.replace("if _random_seed ~= 0 then seed(_random_seed-1) end",
                            f"assert(_random_seed == {self.seed}, 'HS1 seed differs from prepared streams')")
        if len(self.bath.states) > 1:
            text = text.replace("return HS1", _profile(self.bath.gas)+"\nreturn HS1")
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


def _streams(source, seed, sample_group):
    # L'Ecuyer / RANECU. Integer products fit exactly in Lua doubles.
    streams = particle_rngs(seed, source.particle_id, "hs1-ranecu", sample_group=sample_group)
    pairs = (r.integers(1, (2147483563, 2147483399)) for r in streams)
    states = ",\n".join(f"{{{a},{b}}}" for a, b in pairs)
    return """local streams = {
""" + states + """
}
local function rand()
    local s = streams[ion_number]
    s[1] = (40014*s[1]) % 2147483563
    s[2] = (40692*s[2]) % 2147483399
    local x = s[1]-s[2]
    if x < 1 then x = x+2147483562 end
    return x/2147483563
end"""


def _profile(gas):
    knots = [f"_gas_{gas.axis}{i+1}_mm" for i in range(len(gas.knots_m))]
    rows = [["_pressure_pa", *(f"_v{a}_bar_gas_mmusec" for a in "xyz")]]
    rows.extend([f"_pressure{i}_pa", *(f"_v{a}{i}_gas_mmusec" for a in "xyz")]
                for i in range(2, len(gas.states)+1))
    lines = [f"adjustable {key} = 0" for key in knots+sum(rows[1:], [])]
    lines += ["local function sample(...)", f"  local x = ion_p{gas.axis}_mm",
              "  local a = select(1, ...)", f"  if x < {knots[0]} then return a end"]
    for i, knot in enumerate(knots[1:], 1):
        lines.append(f"  local b = select({i+1}, ...)")
        value = "b" if gas.interpolation == "step" else f"a+(b-a)*((x-{knots[i-1]})/({knot}-{knots[i-1]}))"
        lines += [f"  if x < {knot} then return {value} end", "  a = b"]
    calls = ["sample("+",".join(col)+")" for col in zip(*rows)]
    lines += [f"  return select({len(rows)}, ...)", "end",
              f"function HS1.pressure() return {calls[0]} end",
              f"function HS1.velocity() return {','.join(calls[1:])} end"]
    return "\n".join(lines)

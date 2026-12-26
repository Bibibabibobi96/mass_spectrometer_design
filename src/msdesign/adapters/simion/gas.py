"""Particle-local random streams and the installed SIMION HS1 collision model."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re

from ...particles.streams import particle_rngs
from ...physics.quantities import integer
from ...physics.species import ATOMIC_MASS_KG
from ..gas import ElasticBath, step_edge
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
            raise ValueError("Specify gas, sample group, valid HS1 seed and mean-free-path subdivisions")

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
            values.update(_coordinates(profile)[0])
            for i, state in enumerate(profile.states[1:], 2):
                values[f"_pressure{i}_pa"] = state.ideal_pressure_pa
                for axis, v in zip("xyz", state.velocity_m_s):
                    values[f"_v{axis}{i}_gas_mmusec"] = v/1000
        return values

    def bind(self, source):
        raw = self.program.read_bytes()
        if sha256(raw).hexdigest() != "c8f6ef6ce6ee3252e89af68de6dea31d32685ba5f0165494c63673d8ddb58acb":
            raise ValueError("Unknown HS1 version, check parameters, seeds and collision callbacks")
        text = raw.decode("ascii").replace("\r\n", "\n")
        values = self.settings(source)
        # Keep the vendor collision and step algorithms intact. Only UI declarations
        # are configured. Local callbacks below isolate the module's shared state.
        head, _, body = text.partition("simion.workbench_program()")
        body, _, tail = body.rpartition("return HS1")
        if not body or tail.strip():
            raise ValueError("Missing HS1 module boundaries")
        profile = _profile(self.bath.gas) if len(self.bath.states) > 1 else ""
        text = "\n".join((head+"simion.workbench_program()", _streams(source, self),
                          _CALLBACKS.format(seed=self.seed), body, profile, _STEPS))
        for key, value in values.items():
            text, n = re.subn(rf"^adjustable {key}\s*=.*$", f"adjustable {key} = {_number(value)}",
                              text, flags=re.MULTILINE)
            if n != 1:
                raise ValueError(f"Ambiguous HS1 parameter {key}")
        query = ",".join(f"{key}={key}" for key in values)
        return text + "\nfunction HS1.bound() return {" + query + "} end\nreturn HS1\n"


_CALLBACKS = """
local function seed(n)
  assert(n == {seed}-1, 'HS1 seed differs from prepared streams')
end
local native_mark, collided = mark, false
local function mark()
  collided = true
  native_mark()
end
"""

_STEPS = """
local step, advance = HS1.segment.tstep_adjust, HS1.segment.other_actions
function HS1.segment.tstep_adjust()
  max_timestep = streams[ion_number][3]
  step()
end
function HS1.segment.other_actions()
  local vx,vy,vz = ion_vx_mm,ion_vy_mm,ion_vz_mm
  max_timestep,collided = nil,false
  advance()
  streams[ion_number][3] = max_timestep
  assert(collided == (vx~=ion_vx_mm or vy~=ion_vy_mm or vz~=ion_vz_mm), 'HS1 mark and velocity disagree')
  if collided then HS1.incident(vx,vy,vz) end
end
"""


def _streams(source, hs1):
    # HS1 only sets the next limit after an accepted step. Prime the first one in us.
    limits = (1e6/(rate*hs1.steps_per_mfp) if rate else None
              for rate in hs1.bath.birth_rates_s_inv(source))
    return ranecu(source, seed=hs1.seed, process="hs1-ranecu", sample_group=hs1.sample_group,
                  step_limits_us=limits)


def ranecu(source, *, seed, process, sample_group, step_limits_us=None):
    """Lua rand() for one workbench stream per stable birth ID. Integer products fit in doubles."""
    streams = particle_rngs(seed, source.particle_id, process, sample_group=sample_group)
    pairs = (r.integers(1, (2147483563, 2147483399)) for r in streams)
    if step_limits_us is None:
        states = ",\n".join(f"{{{a},{b}}}" for a, b in pairs)
    else:
        states = ",\n".join(f"{{{a},{b},{_number(limit) if limit is not None else 'nil'}}}"
                           for (a, b), limit in zip(pairs, step_limits_us, strict=True))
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


def _coordinates(gas):
    params = {}
    if isinstance(gas.axis, str):
        axis, coord = gas.axis, f"ion_p{gas.axis}_mm"
    else:
        params = {f"_gas_n{a}": n for a, n in zip("xyz", gas.normal)}
        axis, coord = "s", "+".join(f"ion_p{a}_mm*_gas_n{a}" for a in "xyz")
    knots = [f"_gas_{axis}{i+1}_mm" for i in range(len(gas.knots_m))]
    params.update((key, x*1000) for key, x in zip(knots, gas.knots_m))
    return params, knots, coord


def _profile(gas):
    params, knots, coord = _coordinates(gas)
    knots = [step_edge(gas, k, ("ion_px_mm", "ion_py_mm", "ion_pz_mm"), "math.abs") for k in knots]
    rows = [["_pressure_pa", *(f"_v{a}_bar_gas_mmusec" for a in "xyz")]]
    rows.extend([f"_pressure{i}_pa", *(f"_v{a}{i}_gas_mmusec" for a in "xyz")]
                for i in range(2, len(gas.states)+1))
    lines = [f"adjustable {key} = 0" for key in [*params, *sum(rows[1:], [])]]
    lines += ["local function sample(...)", f"  local x = {coord}",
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

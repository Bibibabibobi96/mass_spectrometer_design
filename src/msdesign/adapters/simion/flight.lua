-- SIMION 2020 workbench callbacks. All native wire data uses mm and us.
simion.workbench_program()
local here = assert(debug.getinfo(1,'S').source:sub(2):match('^(.*[/\\])'))
local cfg = dofile(here..'config.lua')
local out, stopped, active, last_splat, last_instance
local function rf_voltage()
  if not cfg.rf then return 0 end
  local t = assert(cfg.births[ion_number]) + ion_time_of_flight
  local angle = cfg.rf.omega*(t-cfg.rf.epoch) + cfg.rf.phase
  local wave = cfg.rf.waveform == 'sine' and math.sin or math.cos
  return cfg.rf.amplitude * wave(angle)
end
local function record(kind, splat, instance)
  assert(active[ion_number], 'callback has no source row')
  out:write(string.format('%s,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%d,%d,%.17g\n',
      kind,ion_number,ion_time_of_flight,ion_px_mm,ion_py_mm,ion_pz_mm,
      ion_vx_mm,ion_vy_mm,ion_vz_mm,instance,splat,rf_voltage()))
end
local function integrate_static(pa, terms)
  if #terms == 0 then return end
  local started, fields = os.clock(), {}
  for i, term in ipairs(terms) do
    local response = assert(simion.pas:open(term[1]))
    assert(pa.nx == response.nx and pa.ny == response.ny and pa.nz == response.nz
        and pa.symmetry == response.symmetry and pa.mirror == response.mirror
        and pa.dx_mm == response.dx_mm and pa.dy_mm == response.dy_mm
        and pa.dz_mm == response.dz_mm and pa.potential_type == 'electric' and response.potential_type == 'electric',
        'static response grid differs from its fixed term')
    fields[i] = response
  end
  local loaded = os.clock()
  for x,y,z in pa:points() do
    local v, metal = pa:point(x,y,z)
    for i, field in ipairs(fields) do
      local dv, response_metal = field:point(x,y,z)
      assert(metal == response_metal, 'response electrode mask differs')
      v = v + terms[i][2] * dv
    end
    pa:point(x,y,z,v,metal)
  end
  for _,field in ipairs(fields) do field:close() end
  print(string.format('MSDESIGN_STATIC_IN_RAM load_cpu_s=%.9g compose_cpu_s=%.9g', loaded-started, os.clock()-loaded))
end
function segment.initialize_run()
  local opened = assert(io.open(cfg.started, 'wb'))
  assert(opened:write('started\n')); assert(opened:close())
  print('MSDESIGN_FLY_STARTED')
  io.stdout:flush()
  sim_trajectory_quality = cfg.quality
  sim_grouped = 0
  sim_repulsion = 'none'
  sim_relativity = 0
  sim_segment_global = 1
  active, stopped, last_splat, last_instance = {}, {}, {}, {}
  for slot, domain in ipairs(cfg.domains) do
    integrate_static(simion.wb.instances[slot].pa, domain.terms)
  end
  local samples = assert(io.open(cfg.probe_csv,'w'))
  samples:write('x_mm,y_mm,z_mm,potential_v,ex_v_mm,ey_v_mm,ez_v_mm\n')
  for _, point in ipairs(cfg.probes) do
    local instance = simion.wb.instances[assert(point[4])]
    local pa = instance.pa
    local x,y,z = instance:wb_to_pa_coords(point[1],point[2],point[3])
    assert(pa:inside_vc(x,y,z), 'requested field point outside PA')
    local v = pa:potential_vc(x,y,z)
    local ex,ey,ez = pa:field_vc(x,y,z)
    samples:write(string.format('%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n',
      point[1],point[2],point[3],v,ex/pa.dx_mm,ey/pa.dy_mm,ez/pa.dz_mm))
  end
  assert(samples:close())
  out = assert(io.open(cfg.raw_csv,'w'))
  out:write('kind,ion,tof_us,x_mm,y_mm,z_mm,vx_mm_us,vy_mm_us,vz_mm_us,instance,splat,rf_voltage_v\n')
end
function segment.initialize()
  local velocity = assert(cfg.velocities[ion_number])
  assert(not active[ion_number], 'duplicate source row in a Fly')
  ion_vx_mm,ion_vy_mm,ion_vz_mm = unpack(velocity)
  active[ion_number] = true
  record('birth', 0, ion_instance)
end
function segment.tstep_adjust()
  local remaining = cfg.duration - ion_time_of_flight
  if remaining > 0 then ion_time_step = math.min(ion_time_step, cfg.step, remaining) end
end
if cfg.regional then
  local gradient = assert(dofile(here..'regional.lua')(here))
  function segment.efield_adjust()
    if ion_instance == 0 then return end
    ion_dvoltsx_gu,ion_dvoltsy_gu,ion_dvoltsz_gu =
      gradient(assert(simion.wb.instances[ion_instance]),ion_px_mm,ion_py_mm,ion_pz_mm)
  end
elseif cfg.rf then
  function segment.efield_adjust()
    local voltage = rf_voltage()
    ion_dvoltsx_gu = ion_dvoltsx_gu * voltage
    ion_dvoltsy_gu = ion_dvoltsy_gu * voltage
    ion_dvoltsz_gu = ion_dvoltsz_gu * voltage
  end
end
if cfg.domains[1].fast_adjust then
  function segment.fast_adjust()
    local voltages = cfg.domains[ion_instance] and cfg.domains[ion_instance].fast_adjust
    if voltages then
      for index, value in pairs(voltages) do adj_elect[index] = value end
    end
  end
end
function segment.other_actions()
  local splat, instance = ion_splat, ion_instance
  last_splat[ion_number], last_instance[ion_number] = splat, instance
  record('step', splat, instance)
  if ion_splat == 0 and ion_time_of_flight >= cfg.duration*(1-1e-12) then
    stopped[ion_number] = true
    ion_splat = 1
  end
end
function segment.terminate()
  local splat = last_splat[ion_number] or 0
  local instance = splat == 0 and ion_instance or last_instance[ion_number]
  record(stopped[ion_number] and 'duration' or 'terminal', splat, instance)
  active[ion_number] = false
end
function segment.terminate_run()
  assert(out:close())
  local finished = assert(io.open(cfg.finished, 'wb'))
  assert(finished:write('completed\n')); assert(finished:close())
  print('MSDESIGN_FLY_COMPLETED')
end


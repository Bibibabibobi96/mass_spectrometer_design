-- SIMION 2020 workbench callbacks. All native wire data uses mm and us.
simion.workbench_program()
-- settings
local here = assert(debug.getinfo(1,'S').source:sub(2):match('^(.*[/\\])'))
local cfg = dofile(here..'config.lua')
local out, terminal, separator, stopped, active, last_splat, last_instance
local function rf_voltage(time_us)
  if not cfg.rf then return 0 end
  local angle = 2*math.pi*rf_frequency_hz*1e-6*((time_us or ion_time_of_flight)-rf_epoch_us) + rf_phase_rad
  return rf_amplitude_v * (rf_cosine==1 and math.cos or math.sin)(angle)
end
local function record(kind, splat, instance)
  assert(active[ion_number], 'callback has no source row')
  if not out then return end
  -- In Initialize the integration clock is still zero, even for nonzero TOB.
  local clock = kind == 'birth' and ion_time_of_birth or ion_time_of_flight
  out:write(string.format('%s,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%d,%d,%.17g\n',
      kind,ion_number,clock-ion_time_of_birth,ion_px_mm,ion_py_mm,ion_pz_mm,
      ion_vx_mm,ion_vy_mm,ion_vz_mm,instance,splat,rf_voltage(clock)))
end
function segment.load()
  sim_trajectory_quality = trajectory_quality
  sim_trajectory_image_control = 1  -- View on, Retain off in the workbench itself.
  sim_repulsion = 'none'
  sim_grouped = 0
  sim_relativity = 0
end
local gradient
function segment.initialize_run()
  assert(sim_trajectory_quality == trajectory_quality and sim_trajectory_image_control == 1
    and sim_repulsion == 'none' and sim_grouped == 0 and sim_relativity == 0,
    'workbench trajectory settings differ from the requested flight')
  sim_segment_global = 1
  active, stopped, last_splat, last_instance = {}, {}, {}, {}
  -- A reopened workbench may fly interactively without overwriting published evidence.
  local done = io.open(here..'fly_completed','rb')
  if cfg.regional then
    local regions = dofile(here..'regions.lua')
  -- region settings
    gradient = dofile(here..'regional.lua')(regions, not done and here)
  end
  if done then done:close(); out, terminal = nil, nil; return end
  local opened = assert(io.open(cfg.started, 'wb'))
  assert(opened:write('started\n')); assert(opened:close())
  print('MSDESIGN_FLY_STARTED')
  io.stdout:flush()
  local samples = assert(io.open(cfg.probe_csv,'w'))
  samples:write('x_mm,y_mm,z_mm,potential_v,ex_v_mm,ey_v_mm,ez_v_mm\n')
  for _, point in ipairs(cfg.probes) do
    local instance = simion.wb.instances[assert(point[4])]
    local v,ex,ey,ez
    if gradient then
      v,ex,ey,ez = gradient(instance,point[1],point[2],point[3],true)
    else
      local pa,scale = instance.pa,instance.scale
      local x,y,z = instance:wb_to_pa_coords(point[1],point[2],point[3])
      assert(pa:inside_vc(x,y,z), 'requested field point outside PA')
      v = pa:potential_vc(x,y,z)
      ex,ey,ez = pa:field_vc(x,y,z)
      ex,ey,ez = ex/(pa.dx_mm*scale),ey/(pa.dy_mm*scale),ez/(pa.dz_mm*scale)
    end
    samples:write(string.format('%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n',
      point[1],point[2],point[3],v,ex,ey,ez))
  end
  assert(samples:close())
  local p = simion.wb.instances[1].pa
  local b = simion.wb.bounds
  terminal, separator = assert(io.open(here..'terminal.json','w')), ''
  terminal:write(string.format('{"workbench_mm":[[%.17g,%.17g,%.17g],[%.17g,%.17g,%.17g]],',
    b.xl,b.yl,b.zl,b.xr,b.yr,b.zr))
  terminal:write(string.format('"shape":[%d,%d,%d],"pitch_mm":[%.17g,%.17g,%.17g],',
    p.nx,p.ny,p.nz,p.dx_mm,p.dy_mm,p.dz_mm))
  terminal:write(string.format('"mirror":[%s,%s,%s],"ends":[',
    tostring(p.mirror_x),tostring(p.mirror_y),tostring(p.mirror_z)))
  out = assert(io.open(cfg.raw_csv,'w'))
  out:write('kind,ion,tof_us,x_mm,y_mm,z_mm,vx_mm_us,vy_mm_us,vz_mm_us,instance,splat,rf_voltage_v\n')
end
function segment.initialize()
  assert(not active[ion_number], 'duplicate source row in a Fly')
  active[ion_number] = true
  record('birth', 0, ion_instance)
end
function segment.tstep_adjust()
  local remaining = duration_us - (ion_time_of_flight-ion_time_of_birth)
  if stopped[ion_number] then
    ion_time_step = math.min(ion_time_step, max_step_us)
  elseif remaining > 0 then ion_time_step = math.min(ion_time_step, max_step_us, remaining) end
end
if cfg.regional then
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
function segment.other_actions()
  -- Terminate can roll back the current step. Let the cutoff step be accepted
  -- before stopping. The guard step is outside the observation window.
  if stopped[ion_number] then
    ion_splat = 1
    return
  end
  local splat, instance = ion_splat, ion_instance
  last_splat[ion_number], last_instance[ion_number] = splat, instance
  record('step', splat, instance)
  if ion_splat == 0 and ion_time_of_flight-ion_time_of_birth >= duration_us*(1-1e-12) then
    stopped[ion_number] = true
  end
end
function segment.terminate()
  local splat = last_splat[ion_number] or 0
  local instance = last_instance[ion_number] or ion_instance
  record(stopped[ion_number] and 'duration' or 'terminal', splat, instance)
  local ok, code = pcall(function() return ion_splat end)
  active[ion_number] = false
  if not terminal then return end
  terminal:write(string.format('%s[%d,%.17g,%d,%s,%.17g,%.17g,%.17g]', separator,ion_number,
    ion_time_of_flight-ion_time_of_birth,ion_instance,ok and tonumber(code) and tostring(code) or 'null',
    ion_time_of_birth,ion_mass,ion_charge))
  separator = ','
end
function segment.terminate_run()
  if not terminal then return end
  assert(out:close())
  assert(terminal:write(']}'))
  assert(terminal:close())
  local finished = assert(io.open(cfg.finished, 'wb'))
  assert(finished:write('completed\n')); assert(finished:close())
  print('MSDESIGN_FLY_COMPLETED')
end


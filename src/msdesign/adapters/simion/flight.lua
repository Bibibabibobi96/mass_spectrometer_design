-- SIMION 2020 workbench callbacks. All native wire data uses mm and us.
simion.workbench_program()
-- settings
local here = assert(debug.getinfo(1,'S').source:sub(2):match('^(.*[/\\])'))
local cfg = dofile(here..'config.lua')
local out, terminal, separator, stopped, active, last_splat, last_instance
local drive_file, drive_edges, reset_edges, previous
local function index_at(x,t)
  if #x == 0 or t < x[1] then return 0 end
  local a,b = 1,#x+1
  while b-a > 1 do
    local mid = math.floor((a+b)/2)
    if x[mid] <= t then a = mid else b = mid end
  end
  return a
end
local function sample_table(x,y,linear)
  return function(t)
    local i = index_at(x,t)
    if i == 0 then return y[1] end
    if i == #x then return y[#y] end
    local j = (i-1)%(#y-1)+1
    if not linear then return y[j] end
    local u = (t-x[i])/(x[i+1]-x[i])
    return (1-u)*y[j]+u*y[j+1]
  end
end
local function drive_row(kind,...)
  if not drive_file or ion_instance ~= 1 then return end
  drive_file:write(string.format('["%s",%d,%.17g',kind,ion_number,ion_time_of_flight))
  for i=1,select('#',...) do drive_file:write(string.format(',%.17g',select(i,...))) end
  drive_file:write(']\n')
end
-- voltage program
local function rf_voltage(time_us)
  if not cfg.rf then return 0 end
  local angle = 2*math.pi*_rf_frequency_hz*1e-6*((time_us or ion_time_of_flight)-_rf_epoch_us) + _rf_phase_rad
  return _rf_amplitude_v * (_rf_cosine==1 and math.cos or math.sin)(angle)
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
local hs1, checked
if cfg.hs1 then
  hs1 = simion.import(here..'collision_hs1.lua')
  hs1.incident = function() record('incident', 0, ion_instance) end
end
function segment.load()
  -- View 8.2 can display rounded millimetres and commit them on focus loss.
  if cfg.bounds then
    local b = simion.wb.bounds
    print('Loaded bounds (mm)')
    for _,axis in ipairs({'x','y','z'}) do
      print(string.format('%s %.17g to %.17g', axis:upper(), b[axis..'l'], b[axis..'r']))
    end
  end
  -- Inside View, 8.2 can deny even reads of the Particles controls. Allow inspection
  -- only for completed workbenches. Every Fly still checks the effective settings.
  local readable, err = pcall(function() return sim_trajectory_quality end)
  if not readable then
    local done = assert(io.open(here..'fly_completed','rb'), err)
    done:close()
    local warning = 'Particles settings unavailable in View. Open the IOB in a new SIMION process.'
    print(warning)
    simion.status(warning)
    return
  end
  sim_trajectory_quality = _trajectory_quality
  sim_trajectory_image_control = 1
  sim_repulsion = 'none'
  sim_grouped = 0
  sim_relativity = 0
end
local gradient, steps
function segment.initialize_run()
  assert(sim_trajectory_quality == _trajectory_quality and sim_trajectory_image_control == 1
    and sim_repulsion == 'none' and sim_grouped == 0 and sim_relativity == 0,
    'Particles controls differ: open a new SIMION process and check T.Qual, View and Retain')
  assert(not checked, 'HS1 requires a fresh Fly process for initialization')
  sim_segment_global = 1
  active, stopped, last_splat, last_instance = {}, {}, {}, {}
  previous, steps = {}, {}
  for key, value in pairs(cfg.bounds or {}) do
    assert(math.abs(simion.wb.bounds[key]-value) <= 1e-9,
           'Workbench bound changed: '..key..'. Reopen without editing Bounds. Check Log for loaded mm.')
  end
  if reset_edges then
    drive_edges = reset_edges()
    for i=2,#drive_edges do
      assert(drive_edges[i-1] < drive_edges[i], 'drive edges must remain ordered')
    end
  end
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
  if cfg.drive_record then drive_file = assert(io.open(here..'drive.jsonl','wb')) end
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
  assert(ion_number >= 1 and ion_number <= cfg.particle_count, 'unexpected native particle')
  assert(ion_cwf == 1, 'independent particles require unit CWF')
  assert(not active[ion_number], 'duplicate source row in a Fly')
  active[ion_number] = true
  previous[ion_number] = ion_time_of_birth
  record('birth', 0, ion_instance)
  if hs1 then
    hs1.segment.initialize()
    if not checked then
      local actual = hs1.bound()
      for k, expected in pairs(cfg.hs1) do
        assert(expected == actual[k], 'HS1 adjustable differs: '..k)
        print(string.format('MSDESIGN_HS1 %s %.17g', k, actual[k]))
      end
      checked = actual
    end
  end
end
function segment.tstep_adjust()
  if not (ion_time_step > 0) then ion_time_step = _max_step_us end
  if hs1 then hs1.segment.tstep_adjust() end
  if drive_edges then
    -- RK stages can evaluate either side of a jump, including an isolated final sample.
    local t = ion_time_of_flight
    local i = index_at(drive_edges,t)
    local guard = math.max(_max_step_us*1e-4,math.abs(t)*1e-15)
    if drive_edges[i] == t then ion_time_step = math.min(ion_time_step,guard) end
    local edge = drive_edges[i+1]
    if edge then
      local dt = edge-t
      ion_time_step = math.min(ion_time_step, dt > 2*guard and dt-guard or dt)
    end
  end
  local remaining = (ion_time_of_birth + _duration_us) - ion_time_of_flight
  if stopped[ion_number] then
    ion_time_step = math.min(ion_time_step, _max_step_us)
  elseif remaining > 0 then ion_time_step = math.min(ion_time_step, _max_step_us, remaining) end
end
if cfg.regional then
  function segment.efield_adjust()
    if ion_instance == 0 then return end
    ion_dvoltsx_gu,ion_dvoltsy_gu,ion_dvoltsz_gu =
      gradient(assert(simion.wb.instances[ion_instance]),ion_px_mm,ion_py_mm,ion_pz_mm)
  end
elseif cfg.drive_record then
  function segment.efield_adjust()
    if ion_instance ~= 1 then return end
    local instance = simion.wb.instances[1]
    local pa,scale = instance.pa,instance.scale
    drive_row("e",ion_px_mm,ion_py_mm,ion_pz_mm,ion_volts,
      -ion_dvoltsx_gu/(pa.dx_mm*scale),-ion_dvoltsy_gu/(pa.dy_mm*scale),-ion_dvoltsz_gu/(pa.dz_mm*scale))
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
  if _max_steps_per_particle then
    steps[ion_number] = (steps[ion_number] or 0)+1
    assert(steps[ion_number] <= _max_steps_per_particle, 'Exceeded step budget for ion '..ion_number)
  end
  if drive_edges then
    local start = previous[ion_number]
    local edge = drive_edges[index_at(drive_edges,start)+1]
    local eps = math.max(math.abs(start),_duration_us)*1e-15
    assert(ion_time_of_flight <= start + _max_step_us + eps and
           (not edge or ion_time_of_flight <= edge + eps),
           'SIMION skipped a drive step or edge; check stationary release')
    previous[ion_number] = ion_time_of_flight
  end
  local splat, instance = ion_splat, ion_instance
  last_splat[ion_number], last_instance[ion_number] = splat, instance
  if hs1 and splat == 0 then hs1.segment.other_actions() end
  record('step', splat, instance)
  if ion_splat == 0 and ion_time_of_flight >= ion_time_of_birth+_duration_us then
    stopped[ion_number] = true
  end
end
function segment.terminate()
  local splat = last_splat[ion_number] or 0
  local instance = last_instance[ion_number] or ion_instance
  record(stopped[ion_number] and 'duration' or 'terminal', splat, instance)
  local ok, code = pcall(function() return ion_splat end)
  active[ion_number] = false
  if hs1 then hs1.segment.terminate() end
  if not terminal then return end
  terminal:write(string.format('%s[%d,%.17g,%d,%s,%.17g,%.17g,%.17g]', separator,ion_number,
    ion_time_of_flight-ion_time_of_birth,ion_instance,ok and tonumber(code) and tostring(code) or 'null',
    ion_time_of_birth,ion_mass,ion_charge))
  separator = ','
end
function segment.terminate_run()
  if not terminal then return end
  if drive_file then assert(drive_file:close()); drive_file=nil end
  assert(out:close())
  assert(terminal:write(']'))
  if hs1 then
    local items = {}
    for k,v in pairs(assert(checked)) do
      items[#items+1] = string.format('"%s":%.17g',k,v)
    end
    assert(terminal:write(',"hs1":{'..table.concat(items,',')..'}'))
  end
  assert(terminal:write('}'))
  assert(terminal:close())
  local finished = assert(io.open(cfg.finished, 'wb'))
  assert(finished:write('completed\n')); assert(finished:close())
  print('MSDESIGN_FLY_COMPLETED')
end


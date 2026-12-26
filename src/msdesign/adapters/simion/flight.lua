-- SIMION 2020 workbench callbacks. All native wire data uses mm and us.
simion.workbench_program()
-- settings
local here = assert(debug.getinfo(1,'S').source:sub(2):match('^(.*[/\\])'))
local cfg = dofile(here..'config.lua')
local function selected(boxes)
  for i,b in ipairs(boxes) do
    if ion_px_mm>=b[1] and ion_px_mm<=b[4] and ion_py_mm>=b[2] and ion_py_mm<=b[5]
       and ion_pz_mm>=b[3] and ion_pz_mm<=b[6] then return i end
  end
  return 0
end
local fields = cfg.windows and #cfg.windows or 1
if cfg.windows or cfg.collision then
  simion.early_access(8.2)
  function segment.instance_adjust()
    local i = selected(cfg.collision or cfg.windows)
    if cfg.collision and i>0 then i=i+_collision_pa_first-1 end
    if ion_instance~=i then ion_instance=0 end
  end
end
local out, terminal, separator, stopped, active, last_splat, last_instance
local drive_file, drive_edges, reset_edges, previous
-- voltage helpers
local function drive_row(kind,...)
  if not drive_file or ion_instance == 0 then return end
  drive_file:write(string.format('["%s",%d,%.17g',kind,ion_number,ion_time_of_flight))
  for i=1,select('#',...) do drive_file:write(string.format(',%.17g',select(i,...))) end
  drive_file:write(']\n')
end
-- voltage program
local tail = {}
local function emit(row)
  if row and not row.written then
    out:write(string.format('["%s",%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%d,%d]\n', unpack(row)))
    row.written = true
  end
end
local function record(kind, splat, instance, vx, vy, vz)
  assert(active[ion_number], 'callback has no source row')
  if not out then return end
  -- In Initialize the integration clock is still zero, even for nonzero TOB.
  local clock = kind == 'birth' and ion_time_of_birth or ion_time_of_flight
  local row={kind,ion_number,clock-ion_time_of_birth,ion_px_mm,ion_py_mm,ion_pz_mm,
      vx or ion_vx_mm,vy or ion_vy_mm,vz or ion_vz_mm,instance,splat}
  local keep=cfg.keep
  if not keep or keep.slots[ion_number] then emit(row); return end
  row.clock=clock
  -- Keep neighbouring native states only. Direction, aperture, crossing time and counts are offline.
  local last=tail[ion_number]
  if kind=='birth' then emit(row); tail[ion_number]={row}; return end
  local prev=last[1]
  if kind~='step' then
    emit(last[2]); emit(prev); emit(row); tail[ion_number]=nil
    return
  end
  local needed=prev[10]~=instance or instance==0 or splat~=0 or prev[3]>=row[3]
  for _,plane in ipairs(keep.planes) do
    local k,x=plane[1]+3,plane[2]
    local err=32*2^-52*(math.abs(x)+math.abs(prev[k])+math.abs(row[k]))
    if math.min(prev[k],row[k])<=x+err and math.max(prev[k],row[k])>=x-err then needed=true end
  end
  for _,w in ipairs(keep.windows) do
    if prev.clock<=w[2] and clock>=w[1] then needed=true end
  end
  if drive_edges then
    for _,t in ipairs(drive_edges) do
      if prev.clock<=t and t<=clock then needed=true end
    end
  end
  if needed then emit(prev); emit(row) end
  last[2],last[1]=prev,row
end
local hs1, checked
if cfg.hs1 then
  hs1 = simion.import(here..'collision_hs1.lua')
  hs1.incident = function(...) record('incident', 0, ion_instance, ...) end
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
local gradient, steps, through, band, stalled
function segment.initialize_run()
  assert(sim_trajectory_quality == _trajectory_quality and sim_trajectory_image_control == 1
    and sim_repulsion == 'none' and sim_grouped == 0 and sim_relativity == 0,
    'Particles controls differ: open a new SIMION process and check T.Qual, View and Retain')
  assert(not checked, 'HS1 requires a fresh Fly process for initialization')
  sim_segment_global = 1
  active, stopped, last_splat, last_instance = {}, {}, {}, {}
  previous, steps, stalled = {}, {}, {}
  if cfg.contact_us then assert(_ballistic_stop==1,'ballistic stop changed') end
  for i,d in ipairs(cfg.domains) do
    if d.through_mm then
      local p = simion.wb.instances[i].pa
      if _interface_step_us then
        assert(0<_interface_step_us and _interface_step_us<=_max_step_us, 'invalid interface step')
        through, band = {}, 2*p.dz_mm*d.scale
        for _,z in pairs(d.through_mm) do through[#through+1]=d.origin[3]+d.scale*z end
      end
      for id,z in pairs(d.through_mm) do
        local k = math.floor(z/p.dz_mm+0.5)
        for x=0,p.nx-1 do for y=0,p.ny-1 do
          local edge = x==0 or x==p.nx-1 or y==0 or y==p.ny-1
          assert(p:electrode(x,y,k)==edge and math.abs(p:potential(x,y,k)-d.voltages[id])<1e-7,
                 'loaded interface does not match the transparent reference')
        end end
      end
    end
    if d.references then
      local p = simion.wb.instances[i].pa
      d.readback = {}
      for k,q in ipairs(d.references) do
        assert(p:electrode(unpack(q)), 'missing voltage reference node')
        d.readback[k] = p:potential(unpack(q))
        if cfg.contact_us then assert(d.readback[k]==0,'ballistic stop requires zero voltage') end
      end
    end
  end
  if cfg.windows or cfg.collision then
    assert(#simion.wb.instances==#cfg.domains,'PA slot count changed')
    if cfg.collision then assert(_collision_pa_first==fields+1,'collision role changed') end
    for i,d in ipairs(cfg.domains) do
      local inst=simion.wb.instances[i]
      local p=inst.pa
      if d.occupancy then assert(not p.refinable, 'collision array must not be refined') end
      assert(inst.scale==d.scale and inst.az==0 and inst.el==0 and inst.rt==0
        and inst.ox==0 and inst.oy==0 and inst.oz==0
        and p.nx==d.shape[1] and p.ny==d.shape[2] and p.nz==d.shape[3]
        and p.dx_mm==d.pitch[1] and p.dy_mm==d.pitch[2] and p.dz_mm==d.pitch[3],
        'loaded PA grid differs in slot '..i)
      for j,x in ipairs({inst.x,inst.y,inst.z}) do
        assert(math.abs(x-d.origin[j])<=1e-9,'loaded PA origin differs in slot '..i)
      end
    end
  end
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
    local regions, paths = dofile(here..'regions.lua')
    for _,r in ipairs(regions) do
      for _,key in ipairs({'path','boundary'}) do
        if r[key] then r[key] = paths and assert(paths[r[key]]) or here..r[key] end
      end
    end
  -- region settings
    gradient = dofile(here..'regional.lua')(regions, not done and here)
  end
  if done then done:close(); out, terminal = nil, nil; return end
  local opened = assert(io.open(here..'fly_started', 'wb'))
  assert(opened:write('started\n')); assert(opened:close())
  print('MSDESIGN_FLY_STARTED')
  io.stdout:flush()
  if cfg.drive_record then drive_file = assert(io.open(here..'drive.jsonl','wb')) end
  local samples = assert(io.open(here..'field_samples.json','w'))
  samples:write('{"xyz_m_V_Exyz_V_m":[')
  for i, point in ipairs(cfg.probes) do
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
    samples:write(string.format('%s[%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g]',
      i==1 and '' or ',',point[1]*.001,point[2]*.001,point[3]*.001,v,ex*1000,ey*1000,ez*1000))
  end
  assert(samples:write(']}'))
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
  out = assert(io.open(here..'trajectory.jsonl','w'))
  out:write('["kind","ion","tof_us","x_mm","y_mm","z_mm","vx_mm_us","vy_mm_us","vz_mm_us","instance","splat"]\n')
end
function segment.initialize()
  assert(ion_number >= 1 and ion_number <= cfg.particle_count, 'unexpected native particle')
  assert(ion_cwf == 1, 'independent particles require unit CWF')
  assert(not active[ion_number], 'duplicate source row in a Fly')
  active[ion_number] = true
  previous[ion_number] = ion_time_of_birth
  if cfg.contact_us then
    local row = cfg.rays[ion_number]
    for k,value in ipairs({ion_time_of_birth,ion_px_mm,ion_py_mm,ion_pz_mm,ion_vx_mm,ion_vy_mm,ion_vz_mm}) do
      assert(math.abs(row[k]-value)<=2e-12*math.max(1,math.abs(value)), 'ballistic source changed')
    end
  end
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
local function deadline(contact)
  if cfg.common_stop then return _experiment_stop_us end
  return ion_time_of_birth + (contact or _duration_us)
end
function segment.tstep_adjust()
  if not (ion_time_step > 0) then ion_time_step = _max_step_us end
  if hs1 then hs1.segment.tstep_adjust() end
  if through then
    -- Resolve the transition on both sides. Include the approach from the current step.
    local reach = band+math.abs(ion_vz_mm)*math.min(ion_time_step,_max_step_us)
    for _,z in ipairs(through) do
      if math.abs(ion_pz_mm-z)<=reach then
        ion_time_step=math.min(ion_time_step,_interface_step_us)
        break
      end
    end
  end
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
  local contact = cfg.contact_us and cfg.contact_us[ion_number]
  local remaining = deadline(contact) - ion_time_of_flight
  if stopped[ion_number] then
    ion_time_step = math.min(ion_time_step, _max_step_us)
  elseif remaining > 0 then ion_time_step = math.min(ion_time_step, _max_step_us, remaining) end
end
local function check_ballistic(ex,ey,ez)
  -- Bound the drift from the sampled acceleration acting for the entire flight.
  local dv=math.sqrt(ex*ex+ey*ey+ez*ez)*1e3*cfg.qm*_duration_us*1e-6
  assert(dv<=1e-10 and dv*_duration_us*5e-7<=1e-14,'ballistic field changes the ray')
end
if cfg.collision then
  function segment.efield_adjust()
    if ion_instance==0 then return end
    assert(ion_instance>fields and ion_instance==fields+selected(cfg.collision),'wrong collision slot')
    local i = cfg.windows and selected(cfg.windows) or 1
    local src=assert(simion.wb.instances[i], 'missing physical field slot')
    local x,y,z=ion_px_mm,ion_py_mm,ion_pz_mm
    local u,v,w=src:wb_to_pa_coords(x,y,z)
    local field=src.pa
    assert(field:inside_vc(u,v,w), 'collision outside physical field')
    local volts=contact_voltages and contact_voltages() or {}
    local ex,ey,ez=field:field_vc(u,v,w,volts)
    ex,ey,ez=ex/field.dx_mm,ey/field.dy_mm,ez/field.dz_mm
    if cfg.contact_us then check_ballistic(ex,ey,ez) end
    local pa=simion.wb.instances[ion_instance].pa
    ion_dvoltsx_gu,ion_dvoltsy_gu,ion_dvoltsz_gu=-ex*pa.dx_mm,-ey*pa.dy_mm,-ez*pa.dz_mm
    if drive_file then
      local values={}
      for k,bias in ipairs(cfg.domains[i].readback) do values[k]=volts[k] or bias end
      drive_row('v',unpack(values))
      drive_row('e',x,y,z,field:potential_vc(u,v,w,volts),ex,ey,ez,i)
    end
  end
elseif cfg.contact_us then
  function segment.efield_adjust()
    local p=simion.wb.instances[ion_instance].pa
    check_ballistic(ion_dvoltsx_gu/p.dx_mm,ion_dvoltsy_gu/p.dy_mm,ion_dvoltsz_gu/p.dz_mm)
  end
elseif cfg.regional then
  function segment.efield_adjust()
    if ion_instance == 0 then return end
    ion_dvoltsx_gu,ion_dvoltsy_gu,ion_dvoltsz_gu =
      gradient(assert(simion.wb.instances[ion_instance]),ion_px_mm,ion_py_mm,ion_pz_mm)
  end
elseif cfg.drive_record then
  function segment.efield_adjust()
    if ion_instance == 0 then return end
    local instance = simion.wb.instances[ion_instance]
    local pa,scale = instance.pa,instance.scale
    drive_row("e",ion_px_mm,ion_py_mm,ion_pz_mm,ion_volts,
      -ion_dvoltsx_gu/(pa.dx_mm*scale),-ion_dvoltsy_gu/(pa.dy_mm*scale),-ion_dvoltsz_gu/(pa.dz_mm*scale),ion_instance)
  end
end
-- A global segment supplies B throughout the workbench, independently of the electric PA.
if cfg.uniform_b then
  function segment.mfield_adjust()
    ion_bfieldx_gu, ion_bfieldy_gu, ion_bfieldz_gu = 1e4*_bx_T, 1e4*_by_T, 1e4*_bz_T
  end
elseif cfg.bmap then
  local m = cfg.bmap
  local function cell(a,x)
    local lo,hi = 1,#a
    assert(x >= a[lo] and x <= a[hi], 'outside magnetic map')
    while hi-lo > 1 do
      local mid = math.floor((lo+hi)/2)
      if a[mid] <= x then lo=mid else hi=mid end
    end
    return lo,(x-a[lo])/(a[hi]-a[lo])
  end
  local function weight(u,i) return i==0 and 1-u or u end
  function segment.mfield_adjust()
    local o,r = m.origin_m,m.rotation
    local x,y,z = ion_px_mm*.001-o[1], ion_py_mm*.001-o[2], ion_pz_mm*.001-o[3]
    local function axis(i)
      return cell(m.axes_m[i],r[1][i]*x+r[2][i]*y+r[3][i]*z)
    end
    local a,u = axis(1)
    local b,v = axis(2)
    local c,w = axis(3)
    local bx,by,bz = 0,0,0
    for i=0,1 do for j=0,1 do for k=0,1 do
      local h = weight(u,i)*weight(v,j)*weight(w,k)
      local t = m.local_t[a+i][b+j][c+k]
      bx,by,bz = bx+h*t[1],by+h*t[2],bz+h*t[3]
    end end end
    local function gauss(row) return 1e4*(row[1]*bx+row[2]*by+row[3]*bz) end
    ion_bfieldx_gu,ion_bfieldy_gu,ion_bfieldz_gu = gauss(r[1]),gauss(r[2]),gauss(r[3])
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
  local start = previous[ion_number]
  local contact = cfg.contact_us and cfg.contact_us[ion_number]
  local elapsed = ion_time_of_flight-ion_time_of_birth
  local stuck = ion_time_of_flight == start and ion_splat == 0
  -- The native wall can round the last step back onto the same clock tick.
  -- Accept a controlled stop only within the independently checked ray endpoint.
  local clock_error = 32*2^-52*math.abs(ion_time_of_flight)
  local at_contact = contact and math.abs(elapsed-contact)<=math.min(clock_error,2e-12*contact)
  assert(not (stuck and stalled[ion_number]), 'SIMION clock stalled before stop')
  stalled[ion_number] = stuck
  previous[ion_number] = ion_time_of_flight
  if drive_edges then
    local edge = drive_edges[index_at(drive_edges,start)+1]
    local eps = math.max(math.abs(start),cfg.common_stop and math.abs(_experiment_stop_us) or _duration_us)*1e-15
    assert(ion_time_of_flight <= start + _max_step_us + eps and
           (not edge or ion_time_of_flight <= edge + eps),
           'SIMION skipped a drive step or edge; check stationary release')
  end
  local splat, instance = ion_splat, ion_instance
  last_splat[ion_number], last_instance[ion_number] = splat, instance
  if hs1 and splat == 0 then hs1.segment.other_actions() end
  record('step', splat, instance)
  if ion_splat == 0 and (at_contact or ion_time_of_flight >= deadline(contact)) then
    stopped[ion_number] = contact and 'controlled' or 'duration'
  end
end
function segment.terminate()
  local splat = last_splat[ion_number] or 0
  local instance = last_instance[ion_number] or ion_instance
  record(stopped[ion_number] or 'terminal', splat, instance)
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
  local finished = assert(io.open(here..'fly_completed', 'wb'))
  assert(finished:write('completed\n')); assert(finished:close())
  print('MSDESIGN_FLY_COMPLETED')
end


-- Bind the run-local workbench and invoke exactly one Fly.
local cfg = dofile(assert(arg[1]))
local here = assert(arg[1]:match('^(.*[/\\])'))
local seed = assert(arg[2])
local shared = arg[3] and dofile(arg[3])
local function bytes(path)
  local f = assert(io.open(path, 'rb'))
  local data = assert(f:read('*a'))
  assert(f:close())
  return data
end
local function write(path, data)
  local f = assert(io.open(path, 'wb'))
  assert(f:write(data))
  assert(f:close())
end

-- A stalled loader can leave buffered output empty. These stages do not count as a Fly.
local function mark(message)
  print(message)
  io.stdout:flush()
end
simion.pas:close()
if cfg.windows or cfg.collision then
  for i=1,#cfg.domains do
    local blank = assert(simion.pas:open())
    blank:size(3,3,3)
    blank.symmetry='3dplanar'
    blank:save(here..string.format('iob_seed_placeholder_%02d.pa0',i))
    blank:close()
  end
end
mark('MSDESIGN_LOADING_SEED')
simion.command(string.format('%q', seed))
local wb = assert(simion.wb)
if #wb.instances ~= #cfg.domains then
  mark('MSDESIGN_SEED_REJECTED')
  error(string.format('Workbench has %d slots, require %d PA domains', #wb.instances, #cfg.domains))
end
local function clear_interfaces(p,domain,volts)
  for id,z in pairs(domain.through_mm) do
    local k = math.floor(z/p.dz_mm+0.5)
    assert(k>0 and k<p.nz-1 and math.abs(k*p.dz_mm-z)<1e-9, 'misaligned interface')
    for i=0,p.nx-1 do for j=0,p.ny-1 do
      local v = p:potential(i,j,k)
      assert(p:electrode(i,j,k) and (not volts or math.abs(v-volts[id])<1e-7),
             'missing internal electrode or incorrect potential')
      -- Fast Adjust needs its reference electrode on the plane boundary when PA0 reopens.
      if i>0 and i<p.nx-1 and j>0 and j<p.ny-1 then
        p:electrode(i,j,k,false)
        assert(not p:electrode(i,j,k) and p:potential(i,j,k)==v, 'response node changed')
      end
    end end
  end
end
for slot, domain in ipairs(cfg.domains) do
  local common = shared and shared[domain.pa]
  domain.pa = common or here..domain.pa
  local instance = wb.instances[slot]
  if cfg.windows or cfg.collision then
    assert(instance.pa.nx==3 and instance.pa.ny==3 and instance.pa.nz==3,'nonlocal PA in seed')
  end
  mark('MSDESIGN_LOADING_PA '..slot)
  instance.pa:load(domain.pa)
  -- Reassigning even the same path dirties the array. wb:save then rewrites PA0 and PA-SURF.
  assert(instance.pa.path == domain.pa and instance.pa.saved, 'unexpected array binding')
  if common then
    mark('MSDESIGN_SHARED_PA '..domain.pa)
  elseif domain.occupancy then
    -- Keep electrode labels in the original only. No label voltage in the workbench.
    local p=instance.pa
    assert(not p.refinable and not domain.voltages, 'collision array must be non-refinable')
    for x,y,z in p:points() do
      if p:electrode(x,y,z) then p:point(x,y,z,0,true) end
    end
  elseif domain.voltages then
    local p = instance.pa
    p:fast_adjust(domain.voltages)
    if domain.physical then
      for id,ref in pairs(domain.references) do
        local v=p:potential(unpack(ref))
        print('MSDESIGN_GROUP_V',id,v)
        assert(math.abs(v-domain.physical[id])<1e-7,'PA+ physical voltage mismatch')
      end
    end
    for id,ref in pairs(domain.terminals or {}) do
      local v=p:potential(unpack(ref))
      assert(math.abs(v-domain.voltages[id])<1e-7,'graded terminal changed on reopen')
      print('MSDESIGN_TERMINAL_V',id,v)
    end
    if domain.through_mm then
      clear_interfaces(p,domain,domain.voltages)
      -- Fast Adjust reads the electrode bit from PA0 when decoding ALL response arrays.
      for n=1,#domain.voltages do
        local path=domain.pa:gsub('0$',tostring(n))
        local response=assert(simion.pas:open(path))
        clear_interfaces(response,domain)
        response:save(path)
        response:close()
      end
    end
  end
  if cfg.regional then instance.pa.refinable = false end
  if not common and (domain.voltages or domain.occupancy) then
    instance.pa:save(domain.pa)
  end
  instance:_debug_update_size()
  instance.ox, instance.oy, instance.oz = 0,0,0
  instance.az, instance.el, instance.rt, instance.scale = 0,0,0,domain.scale
  instance.x, instance.y, instance.z = unpack(domain.origin)
  local p = instance.pa
  if domain.mirror_x then
    assert(p.mirror_x and not p.mirror_y and not p.mirror_z, 'PA reflection differs')
  end
  local pitch = {p.dx_mm,p.dy_mm,p.dz_mm}
  for axis = 1,3 do
    local basis = {0,0,0}
    basis[axis] = 1
    local actual = {instance:pa_to_wb_coords(unpack(basis))}
    for i = 1,3 do
      local expected = domain.origin[i] + (i == axis and pitch[axis]*domain.scale or 0)
      assert(math.abs(actual[i]-expected) < 1e-8, 'workbench PA pose mismatch')
    end
  end
  mark('MSDESIGN_WORKBENCH_DOMAIN '..slot..' '..domain.pa)
end
if cfg.bounds then
  local b = wb.bounds
  for _, axis in ipairs({'x','y','z'}) do
    local lo, hi = axis..'l', axis..'r'
    -- Expand before moving an interval beyond the seed's original bounds.
    if cfg.bounds[hi] > b[hi] then b[hi] = cfg.bounds[hi] end
    b[lo] = cfg.bounds[lo]
    b[hi] = cfg.bounds[hi]
  end
end
local program, particles = bytes(here..'run.lua'), bytes(here..'run.fly2')
wb:load_particles(here..'run.fly2')
for i,d in ipairs(cfg.domains) do
  assert(wb.instances[i].pa.saved, 'unsaved PA before workbench save')
end
wb:save(here..'run.iob')
write(here..'run.lua', program)
write(here..'run.fly2', particles)
mark('MSDESIGN_FLY_REQUESTED')
simion.command(string.format('fly %q', here..'run.iob'))
assert(bytes(here..'fly_completed') == 'completed\n', 'missing native completion callback')
print('MSDESIGN_COMMAND_COMPLETED')



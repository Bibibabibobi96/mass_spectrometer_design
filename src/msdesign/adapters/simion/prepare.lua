-- Convert numbered GEM electrodes into a solved ordinary PA.
local cfg = dofile(assert(arg[1]))
local t0 = os.clock()
simion.pas:close()
simion.command(string.format('gem2pa %q %q', cfg.gem, cfg.raw))
local pa = assert(simion.pas:open(cfg.raw))
local function has_surface(file)
  local stream = io.open(file:gsub('%.pa#?$', '.pa-surf'), 'rb')
  if stream then stream:close() end
  return stream ~= nil
end
local companion = has_surface(cfg.raw)
local seen = {}
for x,y,z in pa:points() do
  local index, metal = pa:point(x,y,z)
  if metal then
    local voltage = assert(cfg.voltages[index], 'unmapped GEM electrode: '..index)
    seen[index] = true
    pa:point(x,y,z,voltage,true)
  end
end
for index in pairs(cfg.voltages) do
  assert(seen[index], 'GEM electrode had no grid nodes: '..index)
end
pa:save(cfg.out)
pa:close()
assert(not companion or has_surface(cfg.out), "lost fractional surface before refine")
pa = assert(simion.pas:open(cfg.out))
pa.refined = false
pa.refinable = true
print('MSDESIGN_REFINE_STARTED '..cfg.out)
io.stdout:flush()
local t1 = os.clock()
pa:refine{convergence=cfg.convergence,resume=false}
pa:save(cfg.out)
pa:close()
assert(not companion or has_surface(cfg.out), "lost fractional surface after refine")
print(string.format('MSDESIGN_FIELD_COMPLETED prepare_cpu_s=%.9g refine_cpu_s=%.9g', t1-t0, os.clock()-t1))


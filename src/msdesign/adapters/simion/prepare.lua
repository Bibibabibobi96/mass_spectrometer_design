-- Build a native fast-adjust family once. Keep the numbered PA# as the contact map.
local cfg = dofile(assert(arg[1]))
simion.pas:close()
simion.command(string.format('gem2pa %q %q', cfg.gem, cfg.raw))
local function has_surface(file)
  local stream = io.open(file:gsub('%.pa[#0]$', '.pa-surf'), 'rb')
  if stream then stream:close() end
  return stream ~= nil
end
local fractional = has_surface(cfg.raw)
local pa = assert(simion.pas:open(cfg.raw))
print('MSDESIGN_REFINE_STARTED '..cfg.raw)
io.stdout:flush()
pa:refine{convergence=cfg.convergence,resume=false}
pa:close()
pa = assert(simion.pas:open(cfg.out))
local count = 0
for _,id in ipairs(pa.electrode_numbers) do
  assert(cfg.voltages[id], 'unmapped PA electrode')
  count = count+1
end
assert(count == #cfg.voltages, 'one or more electrode groups disappeared')
pa:fast_adjust(cfg.voltages)
pa:save(cfg.out)
pa:close()
assert(not fractional or has_surface(cfg.out), 'lost fractional surface during refine')
print('MSDESIGN_FIELD_COMPLETED')


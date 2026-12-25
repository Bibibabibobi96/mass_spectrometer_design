-- Adjust only the in-memory instance for a requested probe. No save or Fly.
local cfg = dofile(assert(arg[1]))
local pa = assert(simion.pas:open(cfg.file))
if cfg.voltages then pa:fast_adjust(cfg.voltages) end
local out = assert(io.open('field_samples.json', 'wb'))
out:write('{"xyz_m_V_Exyz_V_m":[')
local dx,dy,dz = pa.dx_mm/1000,pa.dy_mm/1000,pa.dz_mm/1000
for i,p in ipairs(cfg.points) do
  local x,y,z = p[1]/dx,p[2]/dy,p[3]/dz
  assert(pa:inside_vc(x,y,z), 'point outside PA')
  local a,b,c = pa:field_vc(x,y,z)
  out:write(string.format('%s[%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g]',
    i==1 and '' or ',',p[1],p[2],p[3],pa:potential_vc(x,y,z),a/dx,b/dy,c/dz))
end
assert(out:write(']}'))
assert(out:close())
pa:close()
print('MSDESIGN_SAMPLE_COMPLETE')

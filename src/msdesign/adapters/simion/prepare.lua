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
if cfg.parent then
  local function faces(p, visit)
    local n={p.nx,p.ny,p.nz}
    for k=1,3 do
      local a,b=k%3+1,(k+1)%3+1
      local q={}
      for _,side in ipairs({0,n[k]-1}) do
        q[k]=side
        for i=0,n[a]-1 do
          q[a]=i
          for j=0,n[b]-1 do
            q[b]=j
            visit(q[1],q[2],q[3])
          end
        end
      end
    end
  end
  -- Generate initial response files. Refine them after transferring all six faces.
  pa:refine{convergence=1e6,resume=false}
  pa:close()
  -- Transfer like-for-like native response voltages, never an assumed one-volt basis.
  local offset=cfg.parent.offset_mm
  local mask=assert(simion.pas:open(cfg.raw))
  for i=1,#cfg.voltages do
    local path=cfg.out:gsub('0$',tostring(i))
    local fine=assert(simion.pas:open(path))
    local coarse=assert(simion.pas:open((cfg.parent.path:gsub('0$',tostring(i)))))
    fine.refinable=true
    fine.refined=false
    faces(fine,function(x,y,z)
      if mask:electrode(x,y,z) then return end
      local u=(offset[1]+x*fine.dx_mm)/coarse.dx_mm
      local v=(offset[2]+y*fine.dy_mm)/coarse.dy_mm
      local w=(offset[3]+z*fine.dz_mm)/coarse.dz_mm
      assert(coarse:inside_vc(u,v,w),'outside parent solution')
      fine:point(x,y,z,coarse:potential_vc(u,v,w),true)
    end)
    coarse:close()
    fine:refine{convergence=cfg.convergence,resume=false}
    faces(fine,function(x,y,z)
      if not mask:electrode(x,y,z) then fine:electrode(x,y,z,false) end
    end)
    fine:save(path)
    fine:close()
    print('MSDESIGN_PARENT_RESPONSE '..i)
  end
  mask:close()
else
  pa:refine{convergence=cfg.convergence,resume=false}
  pa:close()
end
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


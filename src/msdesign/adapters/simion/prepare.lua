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
if cfg.profiles then
  -- PA# remains an ownership mask. Weight the two native responses on one continuous body.
  pa:refine{convergence=cfg.convergence,resume=false}
  pa:close()
  pa=assert(simion.pas:open(cfg.raw))
  for _,p in ipairs(cfg.profiles) do
    local a,b,step,base,curve,lo,hi=unpack(p)
    for _,id in ipairs({a,b}) do
      local path=cfg.out:gsub("0$",tostring(id))
      local part=assert(simion.pas:open(path))
      part.refinable=true
      part.refined=false
      local function visit(set)
        local scale
        for x=lo[1],hi[1] do for y=lo[2],hi[2] do for z=lo[3],hi[3] do
          local tag=pa:potential(x,y,z)
          if pa:electrode(x,y,z) and (tag==a or tag==b) then
            local t=math.min(1,math.max(0,base+x*step[1]+y*step[2]+z*step[3]))
            if not set and tag==id then scale=part:potential(x,y,z) end
            if set then
              local k=2
              while curve[k][1]<t do k=k+1 end
              local l,r=curve[k-1],curve[k]
              local fraction=l[2]+(r[2]-l[2])*(t-l[1])/(r[1]-l[1])
              part:point(x,y,z,set*(id==a and (1-fraction) or fraction),true)
            end
          end
        end end end
        return scale
      end
      local scale=visit()
      assert(scale and scale>0,'absent graded response')
      visit(scale)
      part:refine{convergence=cfg.convergence,resume=false}
      part:save(path)
      part:close()
      print('MSDESIGN_GRADED_RESPONSE',id,scale)
    end
  end
  pa:close()
elseif cfg.parent then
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
    -- potential_vc is a field query, not an interpolant through stored nodal values.
    local function cell(p,n)
      local r=math.floor(p+0.5)
      if math.abs(p-r)<=32*2^-52*n then p=r end
      assert(0<=p and p<=n-1,'outside parent solution')
      local a=math.floor(p)
      return a,math.ceil(p),p-a
    end
    local function inherited(x,y,z)
      local a,b,u=cell((offset[1]+x*fine.dx_mm)/coarse.dx_mm,coarse.nx)
      local c,d,v=cell((offset[2]+y*fine.dy_mm)/coarse.dy_mm,coarse.ny)
      local e,f,w=cell((offset[3]+z*fine.dz_mm)/coarse.dz_mm,coarse.nz)
      local value=0
      for i=a,b do for j=c,d do for k=e,f do
        value=value+coarse:potential(i,j,k)*(i==a and 1-u or u)
                    *(j==c and 1-v or v)*(k==e and 1-w or w)
      end end end
      return value
    end
    faces(fine,function(x,y,z)
      if not mask:electrode(x,y,z) then fine:point(x,y,z,inherited(x,y,z),true) end
    end)
    fine:refine{convergence=cfg.convergence,resume=false}
    local error_v=0
    faces(fine,function(x,y,z)
      if mask:electrode(x,y,z) then return end
      fine:electrode(x,y,z,false)
      error_v=math.max(error_v,math.abs(fine:potential(x,y,z)-inherited(x,y,z)))
    end)
    print('MSDESIGN_TRANSFER_CHECK',i,error_v)
    assert(error_v<=cfg.parent.roundoff_v,'parent boundary changed during Refine')
    coarse:close()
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


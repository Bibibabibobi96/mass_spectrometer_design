-- Local scalar arrays are independent of the collision workbench.
simion.early_access(8.2)
local function open_region(r, output)
  local p = assert(simion.pas:open(r.path))
  assert(p.nx==r.size[1] and p.ny==r.size[2] and p.nz==r.size[3])
  assert(p.dx_mm==r.pitch[1] and p.dy_mm==r.pitch[2] and p.dz_mm==r.pitch[3])
  if r.volts then
    p:fast_adjust(r.volts)
    -- PA0 stores response electrodes on outer faces. Restore physical masks.
    local b = assert(simion.pas:open(r.boundary))
    assert(b.nx==p.nx and b.ny==p.ny and b.nz==p.nz)
    for axis=1,3 do
      local u,v=axis%3+1,(axis+1)%3+1
      local q={}
      for _,k in ipairs({0,r.size[axis]-1}) do
        q[axis]=k
        for i=0,r.size[u]-1 do
          q[u]=i
          for j=0,r.size[v]-1 do
            q[v]=j
            local x,y,z=q[1],q[2],q[3]
            local flag=b:electrode(x,y,z)
            if p:electrode(x,y,z)~=flag then p:electrode(x,y,z,flag) end
          end
        end
      end
    end
    b:close()
    if output then p:save(output) end
  end
  r.pa=p
  print('MSDESIGN_LOADED '..r.path)
end

return function(regions, directory)
  return function(inst,px,py,pz,probe)
    local s=inst.scale
    local x,y,z=px/s,py/s,pz/s
    for i,r in ipairs(regions) do
      local box=r.box
      if not box or (math.abs(x)<=box[1] and y>=box[2] and y<=box[3] and z>=box[4] and z<=box[5]) then
        if not r.pa then open_region(r,directory and directory..'region'..i..'.pa0') end
        local h,o=r.pitch,r.origin
        local a,b,c=(x-o[1])/h[1],(y-o[2])/h[2],(z-o[3])/h[3]
        assert(r.pa:inside_vc(a,b,c),'outside regional PA')
        local ex,ey,ez=r.pa:field_vc(a,b,c)
        if probe then
          return r.pa:potential_vc(a,b,c),ex/(s*h[1]),ey/(s*h[2]),ez/(s*h[3])
        end
        -- 1/s in E cancels s in world grid spacing. Axes are aligned.
        return -ex*inst.pa.dx_mm/h[1],-ey*inst.pa.dy_mm/h[2],-ez*inst.pa.dz_mm/h[3]
      end
    end
    error('no active region')
  end
end

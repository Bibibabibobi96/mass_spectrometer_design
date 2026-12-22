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

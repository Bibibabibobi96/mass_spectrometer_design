"""独立求解正镜转折区拉普拉斯方程，逐 ID 比较对应的原生过面。"""
import numpy as np
from scipy.fft import dstn, idstn
from msdesign.adapters.simion.regional import potential_block
from msdesign.store import read_observations
from msdesign.components.orthogonal_accelerator import focus_distance_m


def oa_reference(base):
    """独立 OA 算例减去工作台偏移，再按装配姿态核对入口和出生时钟。"""
    import json
    import pyarrow.parquet as pq
    from msdesign.geometry.placement import Placement
    with (base/"run-0855/oa_focus.json").open() as stream:
        oa = json.load(stream)
    pose = oa["oa_pose"]
    placement = Placement(pose["rotation"],np.asarray(pose["translation_mm"])*.001)
    births = pq.read_table(base/"0189/initial_states.parquet").to_pylist()
    original = {p["particle_id"]:p for p in pq.read_table(base/"0870/initial_states.parquet").to_pylist()}
    exits = {p["particle_id"]:p for p in pq.read_table(base/"0189/events.parquet").to_pylist()
             if p["surface_id"]=="oa_focus_exit"}
    assert set(exits)==set(original)=={p["particle_id"] for p in births}
    z,t,v = [],[],[]
    for row in births:
        pid = row["particle_id"]
        event = exits[pid]
        start = original[pid]
        assert row["time_s"]==start["time_s"] and row["weight"]==start["weight"]
        np.testing.assert_allclose(placement.velocity(row["velocity_m_s"]),start["velocity_m_s"],atol=1e-10,rtol=0)
        if pid==oa["reference_particle_id"]:
            displacement = np.subtract(event["position_m"],row["position_m"])
            measured = start["position_m"]+placement.velocity(displacement)
            expected = oa["reference_state"]
            np.testing.assert_allclose(measured,np.array(expected["position_mm"])*.001,atol=1e-12,rtol=0)
            np.testing.assert_allclose(placement.velocity(event["velocity_m_s"]),expected["velocity_m_s"],atol=1e-8,rtol=0)
        z.append(row["position_m"][2])
        t.append(event["time_s"]-row["time_s"])
        v.append(-event["velocity_m_s"][2])
    return dict(tof_s=t,linear_focus_m=focus_distance_m(z,t,v))


def local_fields(base, scale):
    # 正镜窗 (0,0,280) mm 周围边长 12 mm 的真空立方体。外表面电势来自原始 PA。
    block, pitch = potential_block(base/"0876/1.pa",(364,292,0),12)
    result = []
    for stride in (4,2,1):
        h = pitch*stride*scale
        phi = block[::stride,::stride,::stride].copy()
        n = len(phi)-2
        # 六面 Dirichlet 条件进入右端，内部未知量从零重建。
        rhs = np.zeros((n,n,n))
        for axis in range(3):
            b = np.moveaxis(rhs,axis,0)
            face = np.moveaxis(phi,axis,0)
            b[0] += face[0,1:-1,1:-1]/h**2
            b[-1] += face[-1,1:-1,1:-1]/h**2
        lam = 4*np.sin(np.pi*np.arange(1,n+1)/(2*(n+1)))**2/h**2
        eig = lam[:,None,None]+lam[None,:,None]+lam[None,None,:]
        potential = idstn(dstn(rhs,type=1,norm="ortho")/eig,type=1,norm="ortho")
        mid = n//2
        ez = (potential[mid-1,mid,mid]-potential[mid+1,mid,mid])/(2*h)
        result.append(dict(pitch_m=h,ez_v_m=float(ez),center_v=float(potential[mid,mid,mid]),
                           max_difference_v=float(np.max(abs(potential-phi[1:-1,1:-1,1:-1])))))
    return result


def compare(original, compact, *, scale=.6):
    a,x = read_observations(original)
    b,y = read_observations(compact)
    for attr in ("particle_id","weight","velocity_m_s","time_s"):
        np.testing.assert_array_equal(getattr(a,attr),getattr(b,attr))
    assert a.species==b.species and x.complete and y.complete
    np.testing.assert_allclose(a.position_m*scale,b.position_m,rtol=0,atol=1e-15)
    assert x.terminal_reason==y.terminal_reason
    def order(obs):
        keys = [(obs.planes[j].instance,obs.planes[j].name,pid,d,k)
                for j,pid,d,k in zip(obs.plane_index,obs.particle_id,obs.direction,obs.crossing,strict=True)]
        indices = np.lexsort((obs.time_s,obs.particle_id))
        return indices,[keys[i] for i in indices]
    i,first = order(x)
    j,second = order(y)
    if first!=second or not first:
        raise ValueError("对应事件次序不同或无数据")
    ratios = y.tof_s(b)[j]/x.tof_s(a)[i]
    return dict(events=len(first),max_ratio_error=float(np.max(abs(ratios-scale))),
                max_position_error_m=float(np.max(abs(y.position_m[j]/scale-x.position_m[i]))),
                max_velocity_error_m_s=float(np.max(abs(y.velocity_m_s[j]-x.velocity_m_s[i]))))

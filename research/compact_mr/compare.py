"""独立求解正镜转折区拉普拉斯方程，逐 ID 比较对应的原生过面。"""
from dataclasses import replace

import numpy as np
from scipy.fft import dstn, idstn
from msdesign.adapters.simion.regional import potential_block
from msdesign.store import read_observations
from msdesign.particles import ids
from msdesign.components.multi_reflection_tof.geometry import scale_points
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
    def by_id(records):
        keys = ids(row["particle_id"] for row in records)
        if len(np.unique(keys)) != len(keys):
            raise ValueError("历史 OA 对照要求每个 ID 恰有一行")
        return dict(zip(keys, records, strict=True))

    original = by_id(pq.read_table(base/"0870/initial_states.parquet").to_pylist())
    exits = by_id([p for p in pq.read_table(base/"0189/events.parquet").to_pylist()
                   if p["surface_id"]=="oa_focus_exit"])
    if not exits.keys() == original.keys() == by_id(births).keys():
        raise ValueError("历史 OA 对照缺少出生或出口记录")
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


def _observation_scope(obs, scale):
    """将观测定义放到同一尺寸下，面表顺序不参与对应。"""
    obs.require_recorded_window()
    planes = tuple(replace(
        p, z_m=p.z_m * scale, center_m=tuple(v * scale for v in p.center_m),
        radius_m=None if p.radius_m is None else p.radius_m * scale,
        half_widths_m=None if p.half_widths_m is None else tuple(v * scale for v in p.half_widths_m),
    ) for p in obs.planes)
    selected = None if obs.selected_plane is None else planes[obs.selected_plane]
    return frozenset(planes), frozenset(obs.directions), selected, obs.selected_direction, obs.selected_crossing


def compare(original, compact, *, scale=.6):
    a,x = read_observations(original)
    b,y = read_observations(compact)
    rows = a.rows_for(b.particle_id, coverage="complete")
    if (a.cohort != b.cohort or a.species != b.species
            or tuple(x.terminal_reason[i] for i in rows) != y.terminal_reason):
        raise ValueError("母群、物种或逐粒子终止原因不符")
    np.testing.assert_allclose(scale_points(a.position_m[rows], factor=scale), b.position_m, rtol=0, atol=1e-15)
    if _observation_scope(x, scale) != _observation_scope(y, 1.):
        raise ValueError("缩尺观测面、孔径或事件选择范围不符")
    for attr in ("weight","velocity_m_s","time_s"):
        np.testing.assert_array_equal(getattr(a,attr)[rows],getattr(b,attr))
    def order(obs):
        keys = [(obs.planes[j].instance,obs.planes[j].name,pid,d,k)
                for j,pid,d,k in zip(obs.plane_index,obs.particle_id,obs.direction,obs.crossing,strict=True)]
        indices = np.lexsort((obs.time_s,obs.particle_id))
        return indices,[keys[i] for i in indices]
    i,first = order(x)
    j,second = order(y)
    if first!=second or not first:
        raise ValueError("对应事件次序不同或无数据")
    ratios = y.tof_s()[j]/x.tof_s()[i]
    return dict(events=len(first),max_ratio_error=float(np.max(abs(ratios-scale))),
                max_position_error_m=float(np.max(abs(y.position_m[j]/scale-x.position_m[i]))),
                max_velocity_error_m_s=float(np.max(abs(y.velocity_m_s[j]-x.velocity_m_s[i]))))


def seam_errors(base, flight, scale):
    """0876 场在三粒子实飞穿缝处的邻区差。限定 x=0，y 线性内插，Ez 中心差分。"""
    import pyarrow.csv as csv
    from .run import GRID

    table = csv.read_csv(flight/"trajectory.csv")
    ids = table["ion"].to_numpy()
    xyz = np.stack([table[name].to_numpy() for name in ("x_mm", "y_mm", "z_mm")], axis=1)/scale
    assert set(ids)=={1,2,3} and np.max(abs(xyz[:,0])) < 1e-10
    for i, z in enumerate((131.5,72,-72,-131.5), 1):
        crossings = []
        for pid in (1,2,3):
            y, zz = xyz[ids==pid,1:].T
            k = np.flatnonzero((zz[:-1]>z)!=(zz[1:]>z))
            crossings.extend(y[k]+(z-zz[k])*(y[k+1]-y[k])/(zz[k+1]-zz[k]))
        loc = np.asarray(crossings)
        pairs = []
        for j in (i,i+1):
            origin, h, size, box = GRID[j]
            assert np.all((loc>=box[1]) & (loc<=box[2]))
            pa = np.memmap(base/"0876"/f"{j}.pa",mode="r",dtype="<f8",offset=56,shape=size[::-1])
            iz = round((z-origin[2])/h[2])
            v = (loc-origin[1])/h[1]
            lo = v.astype(int)
            r = v-lo
            a = np.array([pa[m,lo,0]*(1-r)+pa[m,lo+1,0]*r for m in (iz-1,iz,iz+1)])
            assert np.max(abs(a))<1e5
            pairs.append([a[1],(a[0]-a[2])*500/h[2]/scale])
        dv, de = np.abs(np.subtract(*pairs)).max(axis=1)
        yield dict(z_mm=z*scale, crossings=len(loc), delta_v=float(dv), delta_ez_v_m=float(de))

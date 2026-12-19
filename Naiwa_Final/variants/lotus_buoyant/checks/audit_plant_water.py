"""Measure the recorded in-tank water/plant momentum exchange and rooted-leaf displacement."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parents[1]

def summarize(water,leaf):
    exchange=water/'plant_exchange.npz'
    with np.load(exchange) as f:
        t=f['time'];hit=f['hits'];J=f['body_impulse'];liquid=f['fluid_impulse']
        per_node=f['sum_nodal_impulse_magnitudes']
    with np.load(leaf) as f:
        v=f['leaf_vertices' if 'leaf_vertices' in f else 'vertices'].astype(float)
        clock=f['time']
    norm=np.linalg.norm
    motion=norm(v-v[0],axis=2)
    active=np.flatnonzero(hit.any(1));res=norm(J.sum(axis=1)+liquid,axis=1)
    report=dict(states=len(clock),fluid_steps=len(t),leaf_vertices=v.shape[1],rate_hz=round(1/np.median(np.diff(t))),
                first_contact_s=float(t[active[0]]) if len(active) else None,
                last_contact_s=float(t[active[-1]]) if len(active) else None,
                contacts_marker_steps_blade_stem=hit.sum(0).tolist(),
                peak_single_step_body_impulse_Ns=norm(J,axis=2).max(0).tolist(),
                sum_node_impulse_magnitudes_Ns=per_node.sum(0).tolist(),
                max_step_momentum_imbalance_Ns=float(res.max()),total_signed_momentum_imbalance_Ns=(J.sum(axis=1)+liquid).sum(0).tolist(),
                peak_leaf_motion_from_first_frame_m=float(motion.max()),peak_leaf_motion_time_s=float(clock[int(np.unravel_index(motion.argmax(),motion.shape)[0])]),
                leaf_sha256=hashlib.sha256(leaf.read_bytes()).hexdigest(),exchange_sha256=hashlib.sha256(exchange.read_bytes()).hexdigest(),
                method='A swept sphere representing each FLIP marker tests both sides of moving triangles and the tapered petiole each liquid substep. FLIP velocity changes give the fluid momentum; the opposite normal impulse is distributed by triangle barycentrics or stem segment shape functions.')
    deposit=water/'plant_exterior_deposits.json'
    if deposit.is_file():report['exterior']=json.loads(deposit.read_text())
    if res.max()>1e-4:raise ValueError('The nodal and fluid impulses do not balance')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--water',type=Path,default=HERE/'cache/entry_water')
    p.add_argument('--leaf',type=Path,default=HERE/'cache/entry_water/lotus.npz')
    p.add_argument('--out',type=Path,default=HERE/'results/entry_plant_water.json');a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.water,a.leaf),indent=2),encoding='utf8')

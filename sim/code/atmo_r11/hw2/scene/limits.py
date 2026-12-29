"""Frozen reference: propulsion disabled, no policy, no time-varying commands."""
import json,sys
from pathlib import Path
from .bench import Sim,freeze
from hashlib import sha256

ends=dict(road=10,single=6.25,double=8.25,roll=8,ramp=10,hill=10,ditch=9.2,mixed=9.69,stairs_low=6,stairs_20=6,stairs_40=6,stairs=6,rocks=5.43,brush_visual=3.33,brush_soft=3.33,brush_rigid=3.33)
for scene in sys.argv[1:] or ends:
    p=Path(scene);p.mkdir()
    s=Sim(seed=0,scene=scene,params={'props_off':True})
    try:
        o=s.reset();freeze(s,p)
        action=dict(vx=.8,vz=0,yaw_rate=0,roll=0,pitch=0,height=0,flight=0)
        torque=speed=peak_y=0.;positive=air=zero=contact=0
        with (p/'steps.jsonl').open('x') as out:
            for k in range(1001):
                t=s.truth();assert t['native_step']==k*24 and max(t['thrust_N'])==0 and t['power']['flight']['Wh']==0
                q=[abs(t['actuator_force'][i]) for i in (2,6,10,14)]
                speed=max(speed,*map(abs,t['wheel']));torque=max(torque,*q);peak_y=max(peak_y,abs(t['pos'][1]))
                positive+=int(max(q)>1e-6);zero+=int(max(q)==0);air+=int(t['airborne']);contact+=int(any('terrain_' in g for pair in t['pairs'] for g in pair))
                print(json.dumps(dict(truth=t,obs=o,preceding_action=action if k else None),allow_nan=False),file=out)
                if k==1000 or t['collision']: break
                o=s.step(action)
        row=dict(scene=scene,t=t['t'],x=t['progress_m'],peak_abs_y=peak_y,peak_Nm=torque,peak_rad_s=speed,nonzero_samples=positive,allzero_samples=zero,air_samples=air,terrain_contact_samples=contact,ground_Wh=t['power']['ground']['Wh'],collision_step=t['collision_step'],grounded=t['grounded'],finish_x=ends[scene]+.75,screen=bool(t['progress_m']>ends[scene]+.75 and peak_y<1.2 and not t['collision'] and t['grounded']),sha256=sha256((p/'steps.jsonl').read_bytes()).hexdigest())
        print(json.dumps(row),flush=True)
    finally:s.close()

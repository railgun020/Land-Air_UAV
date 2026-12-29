"""Scripted inner-loop test, never an autonomous policy. Read-only video branch."""
import sys, os, json, traceback
from pathlib import Path
from hashlib import sha256
import numpy as np
from atmo_r11.scene.dev import png, DIGEST
from atmo_r11.scene.fields import FIELDS,WALLS
from atmo_r11.hw2.physics import Sim




def freeze(sim, folder):
    import mujoco as mj
    import atmo_r11.hw2.physics as physics
    import zipfile
    root=Path(__file__).resolve().parents[3]
    source=Path(physics.__file__).resolve()
    if source.parent != root/'atmo_r11/hw2/physics':
        raise RuntimeError('unexpected physics source')
    original=root/'deliverables/r9/props/1215_R9_1170-3.zip'
    if sha256(original.read_bytes()).hexdigest()!=DIGEST:
        raise RuntimeError('unexpected model')
    with zipfile.ZipFile(original) as pack:
        base_hash=sha256(pack.read('model.xml')).hexdigest()
    if sim.truth()['config_sha256'] != sha256(Path('snapshot.json').read_bytes()).hexdigest():
        raise ValueError('HW2 mismatch')
    if sha256(source.read_bytes()).hexdigest()!='be761deb096face11b3d4366837c7fe16b130086ed41f38d8c0b3bb1ec1552af': raise RuntimeError('plant changed')
    m=sim.model
    raw=bytearray(mj.mj_sizeModel(m))
    mj.mj_saveModel(m,None,np.frombuffer(raw,dtype=np.uint8))
    meta=dict(entry=Sim.__module__,source=str(source),physics_sha256=sha256(source.read_bytes()).hexdigest(),
              original_sha256=DIGEST,original_xml_sha256=base_hash,compiled_mjb_sha256=sha256(raw).hexdigest(),
              version=mj.__version__,mass_kg=float(m.body_mass.sum()),ctrlrange=m.actuator_ctrlrange.tolist(),
              camera=m.cam_pos.tolist(),fovy=m.cam_fovy.tolist(),params=sim.truth()['params'],weights=None)
    (folder/'source.json').write_text(json.dumps(meta,indent=2,default=str))


def digest(data):
    h = sha256()
    for a in (data.qpos,data.qvel,data.ctrl,data.qacc_warmstart,data.xfrc_applied):
        h.update(a.tobytes())
    return (data.time,h.hexdigest())


def pair(s, folder, frame, t):
    before = digest(s.data)
    row = dict(frame=frame,t=t['t'],native=t['native_step'],sim_time=before[0],state=before[1])
    for camera in ('onboard','external'):
        exposure = s.rgb(camera)
        if before != digest(s.data):
            raise RuntimeError('state changed during paired capture')
        row[camera] = png(folder/camera/f'{frame:05d}.png',exposure)
    return row


def run(scene,mode,frames=False):
    base = Path(scene+'_'+mode)
    base.mkdir()
    s = Sim(scene=scene,params={'props_off':mode=='wheel'},seed=0)
    log = (base/'steps.jsonl').open('x')
    index = (base/'frames.jsonl').open('x')
    try:
        o = s.reset()
        freeze(s,base)
        if frames:
            for camera in ('onboard','external'):
                (base/camera).mkdir()
        a = None
        land=False
        stats = dict(scene=scene,seed=0,mode=mode,input_sha256=DIGEST,backend=os.environ.get('MUJOCO_GL'),
                     autonomous=False,cwd=str(Path.cwd()),args=sys.argv,frames=0,peak_z=0.,max_abs_y=0.,
                     peak_thrust=0.,descending=0,airborne=0,first_air=None,recontact=None,nonwheel=False,
                     forward_landing_m=None,terrain_contact=False,collision=False,passed=False)
        for k in range(726):
            t = s.truth()
            assert t['native_step']==24*k and abs(t['t']-.02*k)<1e-7
            pos=t['pos']
            stats.update(t=t['t'],x=t['progress_m'],max_abs_y=max(stats['max_abs_y'],abs(pos[1])),
                         peak_z=max(stats['peak_z'],pos[2]),peak_thrust=max(stats['peak_thrust'],max(t['thrust_N'])),
                         collision=t['collision'],passed=t['passed'],grounded=t['grounded'],
                         nonwheel=stats['nonwheel'] or t['nonwheel'],
                         terrain_contact=stats['terrain_contact'] or any('terrain_' in g for p in t['pairs'] for g in p))
            if t['airborne']:
                stats['airborne']+=1
                if stats['first_air'] is None:
                    stats['first_air']=(t['t'],pos[0])
                if t['vel'][2]<-.1 and t['vel'][0]>.2 and k>500:
                    stats['descending']+=1
            if k>500 and stats['first_air'] and t['grounded']:
                if stats['recontact'] is None:
                    stats['recontact']=(t['t'],pos[0])
                stats['forward_landing_m']=pos[0]-stats['recontact'][1]
            print(json.dumps(dict(obs=o,preceding_action=a,truth=t),allow_nan=False,default=lambda x:x.tolist()),file=log)
            if frames and k%5==0:
                print(json.dumps(pair(s,base,k//5,t)),file=index,flush=True)
                stats['frames']+=1
            if k==725 or t['collision']:
                break
            if k>=500 and any(o['contact']):
                land=True
            high=100<=k<500
            a=dict(vx=.8,vz=0 if k<500 else -.24,yaw_rate=0,roll=0,pitch=0,height=1.15 if high else 0,flight=int(k>=100 and not land))
            o=s.step(a)
        stats['stop']='collision' if t['collision'] else '14.5s_window'
        print(json.dumps(stats),flush=True)
        (base/'summary.json').write_text(json.dumps(stats,indent=2))
    except Exception:
        (base/'failed.txt').write_text(traceback.format_exc())
        raise
    finally:
        s.close()
        log.close()
        index.close()

if __name__=='__main__':
    if sys.argv[1]=='wheel':
        run('road','wheel')
        run('single','wheel')
    elif sys.argv[1]=='fields':
        for scene in ('road','single','double',*[k for k in FIELDS if k not in WALLS]):
            run(scene,'wheel')
    else:
        run(sys.argv[1],'test','video' in sys.argv)

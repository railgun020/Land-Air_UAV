"""Time-sequenced action bench, never a policy."""
import json,sys
from pathlib import Path
from hashlib import sha256
from atmo_r11.hw2.physics import Sim,FIELDS,DIGEST,STATIONS,ROOT

def bench(tag,scene='bare',params=None,seed=0):
    out=Path(tag);out.mkdir()
    source=Path(__file__).with_name('__init__.py')
    out.joinpath('plant.txt').write_bytes(source.read_bytes())
    s=Sim(seed,scene,params); o=s.reset(); m=s.model
    meta=dict(run_id=tag,scenario=scene,seed=seed,params=s.params,cwd=str(Path.cwd()),argv=sys.argv,input_sha256=DIGEST,
              source_sha256=sha256(source.read_bytes()).hexdigest(),gravity=m.opt.gravity.tolist(),mass=m.body_mass.sum(),
              ctrl_range=m.actuator_ctrlrange.tolist(),force_range=m.actuator_forcerange.tolist(),
              init=s.truth(),stations=STATIONS,axes=s.data.xmat[s.props,2::3].tolist(),positions=s.data.xpos[s.props].tolist())
    out.joinpath('info.json').write_text(json.dumps(meta,indent=2))
    land=False; started=False
    with out.joinpath('steps.jsonl').open('x') as f:
        for i in range(725):
            high=100<=i<500
            if i>=500 and any(o['contact']): land=True
            a=dict(zip(FIELDS,[.8,0 if high or i<500 else -.24,0,0,0,1.15 if high else 0,int(i>=100 and not land)]))
            o=s.step(a);t=s.truth();print(json.dumps(dict(obs=o,action=a,truth=t)),file=f)
            if i%20==19 or 100<=i<160 and i%5==4:
                print(' '.join('%.3f'%q for q in [t['t'],*t['pos'],*t['vel'],*t['rpy'],t['tilt'][0],*t['thrust_N']]),t['collision'],t['grounded'])
        out.joinpath('end.json').write_text(json.dumps(dict(reason='bench_end',state=t)))
    s.close()

if __name__=='__main__': bench(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'bare',json.loads(sys.argv[3]) if len(sys.argv)>3 else {})

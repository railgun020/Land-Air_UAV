import json,sys
from pathlib import Path
from hashlib import sha256
import numpy as np
from .record import Sim, freeze, digest, pair


def verify(folder):
    p=Path(folder)
    for stream in ('road_wheel','single_wheel','single_test'):
        path=p/stream
        if not path.exists(): continue
        summary=json.loads((path/'summary.json').read_text())
        steps=list(map(json.loads,(path/'steps.jsonl').read_text().splitlines()))
        frames=list(map(json.loads,(path/'frames.jsonl').read_text().splitlines()))
        assert len(steps)==round(summary['t']*50)+1
        if stream=='single_test':
            assert len(frames)==(len(steps)-1)//5+1
        for n,row in enumerate(frames):
            assert n==row['frame'] and n*120==row['native']==steps[5*n]['truth']['native_step'] and abs(row['t']-n/10)<1e-8
            for cam in ('onboard','external'):
                assert sha256((path/cam/f'{n:05d}.png').read_bytes()).hexdigest()==row[cam]
        t=[k['truth'] for k in steps]
        print(stream,len(steps),len(frames),'pairs','max_wheel_rad_s',np.abs([x['wheel'] for x in t]).max(),'max_rpm',np.abs([x['rpm'] for x in t]).max(),'last_x',t[-1]['progress_m'],'collision_step',t[-1].get('collision_step'))
        print('keys',tuple(t[0]))
        print('energy', {k:v for k,v in t[-1].items() if any(i in k.lower() for i in ('hw2','power','soc','energy','flight','battery','ground','pack','bus','electric'))})
        if stream=='single_test':
            print('crossing',[(s['t'],s['pos']) for s in t if abs(s['pos'][0]-6)<.03]);print('first passed',next((s['t'] for s in t if s['passed']),None))

if __name__=='__main__':
    for a in sys.argv[1:]: verify('../'+a)

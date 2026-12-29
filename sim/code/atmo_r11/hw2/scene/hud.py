"""Build per-frame FFmpeg strip from measured HW2 pack ledger, outside sensor pixels."""
from pathlib import Path
import json,sys,math
from hashlib import sha256
p=Path(sys.argv[1])
steps=list(map(json.loads,(p/'steps.jsonl').read_text().splitlines()))
index=list(map(json.loads,(p/'frames.jsonl').read_text().splitlines()))
labels=["[0:v][1:v]hstack,pad=640:308:0:24:color=0x152134", "drawtext=fontcolor=white:fontsize=14:x=8:y=4:text='ONBOARD                                        EXTERNAL'", "drawtext=fontcolor=white:fontsize=14:x=8:y=266:text='HW2   |   X3520 880KV   |   4S + 4S   |   1170-3   |   MuJoCo   |   NOT autonomous'"]
assert len(index)==(len(steps)-1)//5+1
with open('power.csv','x') as out:
    print('frame,t,native,flight_Wh,ground_Wh',file=out)
    for n,row in enumerate(index):
        t=steps[n*5]['truth']
        assert t['native_step']==n*120==row['native'] and abs(row['t']-n/10)<1e-8
        for cam in ('onboard','external'):
            assert sha256((p/cam/f'{n:05d}.png').read_bytes()).hexdigest()==row[cam]
        flight,ground=t['power']['flight']['Wh'],t['power']['ground']['Wh']
        assert all(math.isfinite(v) and v>=0 for v in (flight,ground))
        print(n,t['t'],t['native_step'],flight,ground,file=out,sep=',')
        text=f"t = {n*.1:.1f} s     |     Flight {flight:.5f} Wh     |     Ground {ground:.5f} Wh     |     frame {n}"
        labels.append(f"drawtext=fontcolor=0x92ECF5:fontsize=14:x=8:y=286:text='{text}':enable='eq(n,{n})'")
Path('hud.txt').write_text(','.join(labels))

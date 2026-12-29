from pathlib import Path
import json,hashlib
root=Path('/home/zy/data/zy-data/学校/课设/deliverables/r11/hw2/scene')
for scene,branch in [('stairs_40','lim01'),('roll','lim03'),('hill','lim03'),('reed_center','center02')]:
    tested='center03' if scene=='reed_center' else 'field03'
    rows=[]
    for arm,dirname in [('wheel',branch),('vision',tested)]:
        directory=root/dirname
        result=next(r for r in map(json.loads,(directory/'results.txt').read_text().splitlines()) if r.get('case',r)['scene']==scene)
        trace=directory/result.get('trace',scene+'/steps.jsonl'); seq=[json.loads(l) for l in trace.read_bytes().splitlines()]
        steps=[r.get('truth_after',r.get('truth')) for r in seq if r.get('truth_after',r.get('truth'))['t']>0]
        assert len(steps)==1000 and all(t['native_step']==24*(i+1) for i,t in enumerate(steps))
        first=steps[0];params=first['params'];assert params['props_off']==(arm=='wheel')
        sig={k:v for k,v in params.items() if k!='props_off'}
        if arm=='wheel':old=(sig,first['xml_sha256'],first['config_sha256'])
        else:assert old==(sig,first['xml_sha256'],first['config_sha256'])
        touched=[t for t in steps if any('terrain_' in x for p in t['pairs'] for x in p)]
        rows.append(dict(scene=scene,arm=arm,source=str(trace),sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),xml=old[1],config=old[2],progress_m=steps[-1]['progress_m'],contacts=len(touched),first=touched[0]['t'] if touched else None,collision=steps[-1]['collision_step'],peak_bend_rad=max(abs(a) for t in steps for a in t.get('reed_rad',[0])),final_bend=steps[-1].get('reed_rad'),score=result.get('reason',result.get('screen'))))
        print(scene,arm,rows[-1]['progress_m'],len(touched),rows[-1]['first'],rows[-1]['collision'],rows[-1]['peak_bend_rad'])
    Path(scene+'.json').write_text(json.dumps(rows,indent=2))

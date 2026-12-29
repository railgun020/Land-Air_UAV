from pathlib import Path
import json,hashlib,subprocess
root=Path('/home/zy/data/zy-data/学校/课设/deliverables/r11/hw2/scene')
def get(f):return json.loads(f.read_bytes())
def sha(data):return hashlib.sha256(data).hexdigest()
def load(folder,scene):
    for x in (root/folder/'results.txt').read_text().splitlines():
        r=json.loads(x)
        if r['case']['scene']==scene:
            path=root/folder/r['trace'];return r,path,[json.loads(v) for v in path.read_bytes().splitlines()]
for scene in ['mapzen','undulate','reed']:
    allfiles=[]; rows=[];stats=[]
    for arm,folder in [('wheel','field02' if scene=='reed' else 'field04'),('vision','field03')]:
        row,path,data=load(folder,scene); assert row['case']['seed']==0 and len(data)==1000
        model=get(path.with_name(path.stem+'-model.json'));assert row['arm']==arm
        if arm=='wheel':first=model
        else:assert first['xml_sha256']==model['xml_sha256'] and first['arrays_sha256']==model['arrays_sha256']
        t=[v['truth_after'] for v in data]; bend=max(abs(a) for v in t for a in v.get('reed_rad',[0]))
        contacts=sum(any('terrain_' in b for a,b in v['pairs']) for v in t)
        print(scene,arm,round(row['progress_m'],3),row['reason'],contacts,bend,flush=True)
        stats.append(dict(scene=scene,arm=arm,sha=sha(path.read_bytes()),xml=model['xml_sha256'],contacts=contacts,bend=bend,progress=row['progress_m'],reason=row['reason']))
        for camera,tag in [('ext','external'),('rgb','rgb')]:
            allfiles.extend(['-threads','1','-framerate','5','-pattern_type','glob','-i',str(path.with_name(path.stem+'-?????-'+camera+'.ppm'))])
            for i in range(0,1000,10):
                frame=path.with_name(path.stem+f'-{i:05d}-{camera}.ppm');raw=frame.read_bytes()[-230400:];assert sha(raw)==data[i][tag] and abs(data[i]['obs']['t']-i*.02)<1.e-7 and data[i]['capture_step']==24*i
                rows.append(dict(frame=i//10,t=i*.02,k=i,arm=arm,view=camera,source=str(frame),pixel_hash=sha(raw)))
    Path(scene+'.json').write_text(json.dumps(stats,indent=2));Path(scene+'-frames.jsonl').write_text(''.join(json.dumps(r)+chr(10) for r in rows))
    cn={'mapzen':'公开地形剖面   Mapzen / USGS 3DEP','reed':'被动三节铰接植被','undulate':'起伏坡'}[scene]
    font='fontfile=/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc:fontcolor=white:fontsize=20:x=12:'
    graph='[0:v][1:v]hstack[top];[2:v][3:v]hstack[bot];[top][bot]vstack,scale=960:720,pad=960:850:0:70:color=0x172236'
    for y,msg in [(5,cn+'     /    前后两组同域独立试验，非通过证明'),(38,'上排  禁桨轮驱     下排  单目策略                     左  机外跟踪      右  机载单目'),(805,'20 秒原速   /   5 Hz       禁桨 %.2f m      单目 %.2f m      原判 %s'%(stats[0]['progress'],stats[1]['progress'],stats[1]['reason']))]:graph+=',drawtext='+font+f"y={y}:text='{msg}'"
    subprocess.run(['ffmpeg','-nostdin','-n','-v','error','-filter_complex_threads','1',*allfiles,'-filter_complex',graph,'-threads','1','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',scene+'.mp4'],check=True)
    result=subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries','stream=codec_name,width,height,nb_read_frames,avg_frame_rate,duration','-of','json',scene+'.mp4']);assert json.loads(result)['streams'][0]['nb_read_frames']=='100'; Path(scene+'-probe.json').write_bytes(result)

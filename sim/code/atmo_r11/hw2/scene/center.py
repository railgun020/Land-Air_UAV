"""Single-process extension of frozen HW2 for the independent terrain comparison."""
import sys,json,math
from pathlib import Path
from hashlib import sha256
from xml.etree.ElementTree import SubElement as E
from atmo_r11.hw2 import scene as sc,physics as ph
from atmo_r11.hw2.run.follow_loop import episode,save,digest
from atmo_r11.scene.fields import PROFILES
from atmo_r11.hw2.rl.follow_actor import Policy
from atmo_r11.vlm import Planner
import mujoco as mj
import numpy as np
from PIL import Image

D=ph.ROOT/'deliverables/r11/hw2'; tile=D/'scene/terrain_data/us.png';weights=D/'rl/followDev/policy.json'
assert digest(tile)=='eb3797073bc8138b8703c6ecf2a8d3f7dff5c7f7d391d9b09ff13077c041cc9e'
assert digest(ph.__file__)=='be761deb096face11b3d4366837c7fe16b130086ed41f38d8c0b3bb1ec1552af'
assert ph.CONFIG_SHA=='e5213b57af53d8ff954bd97c4c6d0ff7f026f6e843517c5b3c31e74f5327b2bb'
# Static fixture tables validated by local build123d. Nominal SI dimensions.
PROFILES['undulate']=[(2.5119145,-.0392877,.5035871,-.1194289),(3.4970013,.005045,.5002249,.029991),(4.5119145,.0507123,.5035871,-.1194289),(5.4980004,.10002,.5001,.0199973),(6.510934,.1455996,.5030159,-.1095595),(7.4880855,.1407123,.5035871,.1194289),(8.4920255,.0403185,.5015974,.07983),(9.4900496,-.0495037,.5024938,.0996687)]
im=Image.open(tile); heights=[round(r*256+g+b/256-32768,2) for r,g,b in (im.getpixel((x,170)) for x in range(100,201,10))]
assert heights==[6.33,9.42,17.32,26.44,21.28,19.26,14.29,8.04,6.53,7.2,8.51]
PROFILES['mapzen']=[(2.5030885,-.0845023,.5002386,-.0308902),(3.5078755,-.0292894,.5015578,-.0788363),(4.5090823,.0559133,.5020751,-.0909484),(5.4948469,.0754329,.5006652,.0515543),(6.4979804,.0394204,.500102,.0201973),(7.4950361,.0045733,.5006171,.0496591),(8.4937622,-.0514553,.5009756,.0624188),(9.4984902,-.0904386,.500057,.0150989),(10.5007,-.0944976,.5000122,-.0069999),(11.5012799,-.0845918,.500041,-.0127993),(12.4978205,-.0890762,.5001188,.0217965)]
# Check map samples against surface endpoints, rather than substituting another profile.
for z,(x,zc,half,a) in zip(heights,PROFILES['mapzen']):
    assert abs(zc+half*math.sin(a)+.1*math.cos(a)-(z-heights[0])*.01)<.00031
from atmo_r11.scene import fields
import atmo_r11.scene as road
road.FIELDS=(*road.FIELDS,'mapzen','undulate')
oldconfigure=sc.configure

def environment(root):
    if root is not None:
        body=root.find('worldbody')
        for i in range(3):
            body=E(body,'body',name=f'reed{i}',pos='.85 0 .01' if i==0 else '0 0 .2')
            E(body,'inertial',mass='.012',diaginertia='.000041 .000041 .000003',pos='0 0 .1')
            E(body,'joint',name=f'bend{i}',type='hinge',axis='0 1 0',limited='true',range='-1.4 1.4',stiffness='.21',damping='.014')
            E(body,'geom',name=f'terrain_reed{i}',pos='0 0 .1',type='cylinder',size='.021 .1',contype='1',conaffinity='2',rgba='.18 .54 .17 1')


# Keep the original validation of the complete robot. Append the three passive
# environment coordinates only after loading a separate verified base model.
oldplant=ph.plant

def plant(seed,scene,p):
    if scene!='reed_center':return oldplant(seed,scene,p)
    from zipfile import ZipFile
    import xml.etree.ElementTree as ET
    saved=[]
    def capture(root,name,seed,p):
        res=oldconfigure(root,name,seed,p);saved.append(root);return res
    sc.configure=capture
    try: control,_=oldplant(seed,'road',p)
    finally:sc.configure=oldconfigure
    root=saved[0]
    dummy=ET.Element('mujoco');wb=E(dummy,'worldbody')
    # Preserve the full original XML and append only the independent hinge chain.
    environment(root)
    text=ET.tostring(root,encoding='unicode');Path('reed.xml').write_text(text)
    with ZipFile(ph.SOURCE) as z: assets={e.get('file'):z.read(e.get('file')) for e in root.findall('asset/mesh')}
    m=mj.MjModel.from_xml_string(text,assets)
    assert m.nq==30 and m.nv==29 and m.nu==16
    for k in ('body_mass','body_inertia','body_ipos','jnt_range','actuator_ctrlrange','actuator_forcerange'):
        ref=getattr(control,k);assert np.allclose(getattr(m,k)[:len(ref)],ref)
    return m,sha256(text.encode()).hexdigest()

class TerrainSim(ph.Sim):
    def reset(self):
        if self.scene=='reed_center':
            for i,name in enumerate(self.labels):
                if name.startswith('terrain_reed'):self.robot[i]=False
        return super().reset()
    def truth(self):
        t=super().truth()
        if self.scene=='reed_center':
            t['reed_rad']=t['qpos'][27:];t['total_kg']=t['mass_kg'];t['mass_kg']=float(self.model.body_mass[:-3].sum())
        return t

ph.plant=plant;ph.Sim=TerrainSim
mode=sys.argv[1];active=mode=='vision';assert mode in ('wheel','vision')
save('manifest.json',dict(mode=mode,physics=digest(ph.__file__),code=digest(__file__),weights=digest(weights),tile=digest(tile),profile=heights,config=ph.CONFIG_SHA))
plan=Planner() if active else None
try:
    for name in sys.argv[2:]:
        result=episode(dict(seed=0,scene=name,params={} if active else {'props_off':True}),mode,Policy(str(weights)) if active else None,1000,plan,True)
        print(json.dumps(result),flush=True)
finally:
    if plan:plan.close()

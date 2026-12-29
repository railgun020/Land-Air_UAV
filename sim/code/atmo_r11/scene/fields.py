"""Static build123d-backed fixtures. SI: (centre x, centre z, half-length, Ry)."""
from xml.etree.ElementTree import SubElement

WALLS = {
 'wall90': [(4.05,3.,3.,-1.570796327)],
 'wall135': [(1.914034995,2.156675683,3.,-2.356194490)],
 'wall135_wave': [(3.151471863,.919238816,1.25,-2.35619449),
  (2.065134226,1.962646362,.251793566,-2.475623416),
  (1.720005675,2.307774913,.251793566,-2.236765564),
  (1.408878691,2.703754710,.251793566,-2.236765564),
  (1.046900461,3.065732940,.251793566,-2.475623416),
  (.650920664,3.376859924,.251793566,-2.475623416),
  (.305792112,3.721988475,.251793566,-2.236765564),
  (-.030508653,4.101219331,.25,-2.356194490)]}
PROFILES = {
 'roll': [(2.5119145,-.0392877,.5035871,-.1194289),(3.4880855,-.0392877,.5035871,.1194289),
 (4.5138648,-.0290342,.5048762,-.1390959),(5.4861352,-.0290342,.5048762,.1390959),
 (6.5079745,-.0596815,.5015974,-.07983),(7.4920255,-.0596815,.5015974,.07983)],
 'ramp': [(3.5242536,.2779857,1.5461646,-.2449787),(6.,.65,1.,0.),(8.4757464,.2779857,1.5461646,.2449787)],
 'hill': [(3.533035,.4306142,1.5892215,-.3366748),(5.485166,.8761064,.5055937,.1488899),
 (6.5196116,.9019419,.509902,-.1973956),(8.4655745,.4561124,1.5976545,.3514448)],
 'ditch': [(3.0196116,.1019419,1.0198039,-.1973956),(4.5,.3,.5,0.),(6.7,.3,.5,0.),(8.1803884,.1019419,1.0198039,.1973956)]}
RISE={'stairs':.08,'stairs_low':.01,'stairs_20':.02,'stairs_40':.04}
FIELDS = (*WALLS,*PROFILES,*RISE,'mixed','rocks','brush_visual','brush_soft','brush_rigid')


def attach(world,scene):
    def add(name,pos,size,kind='box',angle=0,color='.49 .42 .30 1'):
        visual = scene == 'brush_visual'
        soft = scene == 'brush_soft'
        SubElement(world,'geom',name=name,type=kind,pos=pos,size=size,euler=f'0 {angle} 0',rgba=color,
                   contype='0' if visual else '1',conaffinity='0' if visual else '2',
                   friction='1 .005 .0001',solref='.12 1' if soft else '.008 1',
                   solimp='.08 .25 .15' if soft else '.9 .95 .001',priority='1' if soft else '0')
    for i,(x,z,length,angle) in enumerate(WALLS.get(scene,())):
        add(f'wall_{i}',f'{x} 0 {z}',f'{length} 3 .05',angle=angle,color='.51 .61 .69 1')
    for i,(x,z,length,angle) in enumerate(PROFILES.get('roll' if scene=='mixed' else scene,())):
        add(f'terrain_{i}',f'{x} 0 {z}',f'{length} 2 .1',angle=angle)
    if scene=='mixed':
        add('terrain_6','8.75 0 0','.12','sphere')
        add('terrain_7','9.5 .28 0','.19','sphere')
    if scene in RISE:
        half=RISE[scene]/2
        for i,n in enumerate([1,2,3,4,4,3,2,1]):
            add(f'terrain_{i}',f'{2.25+i*.5} 0 {n*half}',f'.25 2 {n*half}')
    elif scene=='rocks':
        for i,(x,y,r) in enumerate([(2,.29,.12),(2.7,-.26,.19),(3.4,.12,.23),(4,.45,.19),(4.6,-.30,.12),(5.2,0,.23)]):
            add(f'terrain_{i}',f'{x} {y} 0',str(r),'sphere',color='.49 .45 .42 1')
    elif scene.startswith('brush_'):
        for i,y in enumerate((-.6,0,.6)):
            add(f'terrain_{i}_stem',f'3 {y} .25','.035 .25','cylinder',color='.31 .19 .12 1')
            add(f'terrain_{i}_leaf',f'3 {y} .50','.33','sphere',color='.14 .44 .21 1')

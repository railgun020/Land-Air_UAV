"""R11 free-base MuJoCo plant. No mission, scene interpretation or policy in this layer."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
from collections import deque
from copy import deepcopy
from math import atan2, hypot, cos, sin, pi
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
import json

ROOT = Path(__file__).resolve().parents[3]
SNAP=ROOT/'deliverables/r11/hw2/physics/HW2.json'
HW=json.loads(SNAP.read_bytes())
CONFIG_SHA=sha256(SNAP.read_bytes()).hexdigest()
SOURCE = ROOT/'deliverables/r9/props/1215_R9_1170-3.zip'
DIGEST = 'bfaa24bc56ca75897585894bbce0ac5cf8f72619150823f7f4adcb0209ee8537'
STATIONS = ('14','136','245','354')  # FL FR RR RL (MJCF +X forward +Y left)
SIDE = np.array([1.,-1.,-1.,1.])
SPIN = np.array([1.,-1.,1.,-1.])
DEPLOY = -SIDE*pi/2
FIELDS = ('vx','vz','yaw_rate','roll','pitch','height','flight')
LO = np.array([-3,-2,-1,-.35,-.35,0,0])
HI = np.array([3,2,1,.35,.35,5,1])
DEFAULTS=dict(mass_scale=1.,inertia_scale=1.,thrust_scale=1.,friction_scale=1.,
              delay_s=0.,fault_at_s=None,fault_rotor=0,fault_efficiency=1.,
              wheels_off=False,props_off=False,profile=HW['id'],camera_fovy=65.,battery_allowance=1.,**HW['variables'])
KT=30/(pi*HW['motor']['KV']); RM=HW['motor']['R_ohm']
KF=HW['H']['N_per_rad_s_sq']; KQ=HW['H']['reaction_m']
GEAR=208/24
FRONT=np.array([1.,1.,-1.,-1.])


def reweight(xml,name,points):
    # Signed point-mass deltas relative to the embedded allowance; inertia about updated centre.
    node=xml.find(f".//body[@name='{name}']/inertial")
    m=float(node.get('mass')); c=np.array(list(map(float,node.get('pos').split())))
    a,b,e,xy,xz,yz=map(float,node.get('fullinertia').split())
    I=np.array([[a,xy,xz],[xy,b,yz],[xz,yz,e]])
    def shift(v): return (v@v)*np.eye(3)-v[:,None]*v[None,:]
    I+=m*shift(c); mc=m*c
    for dm,pos in points:
        pos=np.array(pos,dtype=float)
        if pos.shape!=(3,) or not np.isfinite(pos).all(): raise ValueError('mass position')
        I+=dm*shift(pos); mc+=dm*pos; m+=dm
    c=mc/m; I-=m*shift(c)
    node.attrib.update(mass=str(m),pos=' '.join(map(str,c)),fullinertia=' '.join(map(str,[I[0,0],I[1,1],I[2,2],I[0,1],I[0,2],I[1,2]])))


def plant(seed,scene,p):
    if sha256(SOURCE.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError('wrong archive digest')
    with ZipFile(SOURCE) as z:
        xml = ET.fromstring(z.read('model.xml'))
        assets = {g.get('file'):z.read(g.get('file')) for g in xml.findall('asset/mesh')}
    for g in xml.findall('worldbody/body//geom'):
        if g.get('type')=='mesh' and not g.get('name','').startswith('wheel_'):
            g.attrib.update(contype='2',conaffinity='1')
    if p['profile']==HW['id']:
        frac=p['battery_allowance']
        if not 0<=frac<=1: raise ValueError('battery_allowance')
        reweight(xml,'base',[(-.60*frac,[.04,0,-.01]),(-.20*frac,[-.09,0,-.01]),(.75,p['flight_pos_m']),
                             (p['ground_mass_kg'],p['ground_pos_m']),(p['payload_kg'],[0.,0.,.04])])
        for s in STATIONS:
            at=xml.find(f".//body[@name='prop_{s}']").get('pos')
            reweight(xml,'swing_'+s,[(.200-.180,list(map(float,at.split())))])
        for ac in xml.find('actuator'):
            kind=ac.get('name').split('_')[0]
            if kind=='prop': ac.attrib.update(kv='.009',ctrlrange='-1600 1600',forcerange='-.868 .868')
            if kind=='tilt': ac.attrib.update(kp='180',kv='7.5',forcerange='-6 6')
            if kind=='swing': ac.attrib.update(kp='65',kv='4',forcerange='-1.56 1.56')
            if kind=='wheel': ac.attrib.update(ctrlrange='-6.042 6.042',forcerange='-.278 .278')
    else: raise ValueError('unsupported HW2 profile')
    if scene!='bare':
        from atmo_r11.hw2 import scene as scenery
        assets.update(scenery.configure(xml,scene,seed,p))
    text=ET.tostring(xml,encoding='unicode')
    model = mj.MjModel.from_xml_string(text,assets)
    assert model.nu==16 and model.nq==27 and abs(model.opt.timestep*24-.02)<1.e-10
    assert abs(model.body_mass.sum()-(6.7308-.8*frac+p['ground_mass_kg']+p['payload_kg']))<1e-6
    model.body_mass[:] *= p.get('mass_scale',1.)
    model.body_inertia[:] *= p.get('inertia_scale',1.)
    model.geom_friction[:,0] *= p.get('friction_scale',1.)
    mj.mj_setConst(model,mj.MjData(model))
    return model,sha256(text.encode()).hexdigest()


class Sim:
    def __init__(self,seed=0,scene='road',params=None):
        self.seed,self.scene,self.params = seed,scene,{**DEFAULTS,**(params or {})}
        p=self.params
        if p.keys()-DEFAULTS.keys(): raise ValueError(f'unknown params: {p.keys()-DEFAULTS.keys()}')
        if not all(isinstance(p[k],bool) for k in ('wheels_off','props_off')): raise ValueError('ablation flag')
        for key in ['mass_scale','inertia_scale','thrust_scale','friction_scale']:
            if not (0<p[key]<np.inf): raise ValueError(key)
        if not (0<=p['delay_s']<=1 and 0<=p['fault_efficiency']<=1): raise ValueError('delay/efficiency')
        if p['fault_at_s'] is not None and not 0<=p['fault_at_s']<np.inf: raise ValueError('fault_at_s')
        if not isinstance(p['fault_rotor'],int) or p['fault_rotor'] not in range(4): raise ValueError('fault_rotor')
        self.delay=round(p['delay_s']*1200)
        for bus in ('flight','ground'):
            if not 0<=p[bus+'_soc']<=1 or not .0001<=p[bus+'_r_ohm']<=.2: raise ValueError(bus)
        if not .05<=p['ground_mass_kg']<=2 or not 0<=p['payload_kg']<=3: raise ValueError('mass')
        self.model,self.xml_sha256=plant(seed,scene,self.params); m=self.model
        self.data=mj.MjData(m)
        self.base=m.body('base').id
        self.wheels={m.geom('wheel_geom_'+s).id:i for i,s in enumerate(STATIONS)}
        self.props=np.array([m.body('prop_'+s).id for s in STATIONS])
        self.labels=[m.geom(i).name for i in range(m.ngeom)]
        self.robot=m.geom_bodyid!=0
        self.obs_start=min((float(m.geom_pos[i,0]-m.geom_size[i,0]) for i,name in enumerate(self.labels)
                           if name.startswith('obstacle_')),default=None)
        self.obs_end=max((float(m.geom_pos[i,0]+m.geom_size[i,0]) for i,name in enumerate(self.labels)
                          if name.startswith('obstacle_')),default=None)
        if p['wheels_off']:
            m.actuator_gainprm[2::4]=0.; m.actuator_biasprm[2::4]=0.
        ids=np.array([[m.joint(name+'_'+s).id for s in STATIONS] for name in ('tilt','swing','wheel','prop')])
        self.q=m.jnt_qposadr[ids]; self.v=m.jnt_dofadr[ids]
        self.reset()

    def reset(self):
        self.rng=np.random.default_rng(self.seed)
        self.power={name:dict(soc=self.params[name+'_soc'],V=12.8+4*self.params[name+'_soc'],A=0.,W=0.,Wh=0.,Ah=0.,peak_A=0.) for name in ('flight','ground')}
        self.esc_A=np.zeros(4); self.motor_A=np.zeros(4); self.peak_motor_A=0.; self.peak_esc_A=np.zeros(4)
        self.torque_rng=np.random.default_rng(self.seed+101)
        d,m=self.data,self.model
        mj.mj_resetData(m,d)
        d.qpos[self.q[0]]=DEPLOY
        d.ctrl[::4]=DEPLOY
        for _ in range(600):
            self._limits(); mj.mj_step(m,d); self._ledger()
        mj.mj_forward(m,d)
        self.z0=float(d.qpos[2]); self.i=0
        self.x0=float(d.qpos[0]); self.passed=False; self.collision=False
        self.events=dict(collision_step=None,passed_step=None,collision_pair=None)
        self.window=dict(first_step=None,last_step=None,max_abs_y=0.,min_z=None,
                         air_only=True,inside_lane=True,tail_x=None,valid=False)
        self.fail=dict(fault_injected=False,fault_first_t=None,fault_before_N=None,
                       fault_after_N=None,fault_rotor=None)
        self.pending=deque([np.zeros(7)]*self.delay)
        self.load=np.zeros(4); self.steps=0
        self.tilt_ref=pi/2; self.zint=0.; self.yawref=None; self.cross=0.; self.force=np.zeros(4)
        self.cmd=np.zeros(4); self.residual=np.zeros(4)
        self.pairs=set(); self.touch=np.zeros(4,bool)
        self._contacts()
        self._sense()
        self.prev_rpm=np.array(self.obs['rpm'])
        return deepcopy(self.obs)

    def _contacts(self):
        d=self.data
        self.load.fill(0.)
        for j,(a,b) in enumerate(d.contact.geom):
            if not self.robot[a]: a,b=b,a
            pair=(self.labels[a],self.labels[b]); self.pairs.add(pair)
            if a in self.wheels:
                self.touch[self.wheels[a]]=True
                f=np.empty(6); mj.mj_contactForce(self.model,d,j,f)
                self.load[self.wheels[a]]+=f[0]
            if not self.collision and (a not in self.wheels or pair[1].startswith('obstacle_')):
                self.collision=True; self.events.update(collision_step=self.steps,collision_pair=pair)

    def _sense(self):
        d=self.data
        R=d.xmat[self.base].reshape(3,3)
        yaw=atan2(R[1,0],R[0,0]); pitch=atan2(-R[2,0],hypot(R[0,0],R[1,0]))
        roll=atan2(R[2,1],R[2,2]); x,y,z=d.qvel[:3]
        # Synthetic heading-frame odometry, IMU, relative altimeter and encoders.
        self.raw=dict(t=self.i*.02,vel=[cos(yaw)*x+sin(yaw)*y,cos(yaw)*y-sin(yaw)*x,z],
                      gyro=d.qvel[3:6].tolist(),rpy=[roll,pitch,yaw],height=float(d.qpos[2]-self.z0),
                      wheel=d.qvel[self.v[2]].tolist(),rpm=(d.qvel[self.v[3]]*(30/pi)).tolist(),
                      tilt=d.qpos[self.q[0]].tolist(),contact=self.touch.tolist(),fault=self.residual.tolist())
        self.obs=self.raw.copy()
        for key,std in dict(vel=.008,gyro=.001,rpy=.0006,wheel=.01,rpm=2.,tilt=.0005).items():
            self.obs[key]=(self.rng.normal(self.raw[key],std)).tolist()
        self.obs['height']=float(self.rng.normal(self.raw['height'],.002))

    def _crossing(self):
        # Scoring only. Use the conservative MuJoCo bounding spheres of all robot geoms.
        d=self.data; w=self.window
        xyz=d.geom_xpos[self.robot]; bound=self.model.geom_rbound[self.robot]
        if max(xyz[:,0]+bound)<self.obs_start: return
        tail=float(min(xyz[:,0]-bound))
        if w['first_step'] is None: w['first_step']=self.steps
        w['last_step']=self.steps; w['tail_x']=tail
        w['air_only'] &= not d.ncon
        w['max_abs_y']=max(w['max_abs_y'],abs(float(d.qpos[1])))
        w['inside_lane'] &= w['max_abs_y']<=1.2
        z=float(d.qpos[2]); w['min_z']=z if w['min_z'] is None else min(z,w['min_z'])
        if tail>self.obs_end and w['air_only'] and w['inside_lane'] and not self.collision and w['min_z']>.65:
            self.passed=w['valid']=True; self.events['passed_step']=self.steps

    def _control(self,u,dt):
        vx,vz,yaw,roll,pitch,height,flight=u
        d=self.data; s=self.obs
        d.ctrl[2::4]=np.clip((SIDE*vx-yaw*.18)/.159,-6.042,6.042)
        x,y,z=s['vel']; h=s['height']; r,p,_=s['rpy']; wx,wy,wz=s['gyro']
        deploy=flight<.5 or (height<=.05 and vz<=0 and h<.32)
        self.tilt_ref=np.clip(self.tilt_ref+(1.85 if deploy else -1.75)*dt,0.,pi/2)
        d.ctrl[::4]=-SIDE*self.tilt_ref
        angle=float(np.mean(np.abs(s['tilt'])))
        if flight<.5 or self.params['props_off'] or (deploy and angle>1.23):
            self.zint=0.; self.yawref=None; self.cross=0.; self.cmd.fill(0.); d.ctrl[3::4]=0.; return
        vref=np.clip(1.65*(height-h)+vz,-1.,1.6)
        if deploy: vref=-.37
        err=vref-z
        if angle<.4: self.zint=np.clip(self.zint+err*dt,-1.,1.)
        az=9.81+np.clip(4.*err+2.*self.zint,-5.,6.)
        thrust=6.2808*az/(4*max(.58,cos(angle)*cos(r)*cos(p)))
        if not deploy and angle>1.15: thrust*=max(.38,(1.54-angle)/.39)
        if deploy: thrust=min(thrust,28.)
        if self.yawref is None: self.yawref=s['rpy'][2]
        self.yawref+=yaw*dt
        yaw_err=self.yawref-s['rpy'][2]
        drift=cos(yaw_err)*y-sin(yaw_err)*x
        self.cross=np.clip(self.cross+drift*dt,-.8,.8)
        rref=np.clip(roll+.21*drift+.12*self.cross,-.32,.32); pref=np.clip(pitch+.19*(vx-x),-.32,.32)
        if angle>.45: rref*=.15; pref*=.15
        mx=35*(rref-r)-6.*wx; my=65*(pref-p)-11.*wy
        mzlim=.55 if angle<.17 else 5.
        mz=np.clip(3.*(yaw-wz)+6*atan2(sin(yaw_err),cos(yaw_err)),-mzlim,mzlim)
        gain=max(.3,cos(angle))
        # Roll and pitch allocation; at large tilt the lateral jet reverses the yaw moment.
        yaw_arm=.32*sin(angle)-KQ*cos(angle)
        yaw_mix=mz/(4*yaw_arm) if abs(yaw_arm)>.012 else 0.
        delta=SIDE*mx/(4*.30*gain)-FRONT*my/(4*.325*gain)+SPIN*yaw_mix
        self.cmd=np.clip(thrust+np.clip(delta,-8,8),0.,KT*80/KQ)
        omega=np.sqrt(self.cmd/KF)
        wlim=self.model.actuator_ctrlrange[3,1]
        d.ctrl[3::4]=SPIN*np.minimum(wlim,omega+self.cmd*KQ/.009)

    def _limits(self):
        d,m=self.data,self.model
        f,g=self.power['flight'],self.power['ground']
        vel=d.qvel[self.v]
        # One-way commutation, dissipative deceleration, no battery regeneration.
        emf=KT*abs(vel[3])
        self.idle_A=np.minimum(2.,np.maximum(0.,vel[3]*SPIN/460.))
        if f['soc']<=0 or self.params['props_off']:
            self.idle_A.fill(0.); cap=np.zeros(4)
        else:
            # Same-step high voltage branch. Limit motor currents before MuJoCo
            # integrates; motor current includes a speed dependent no-load loss.
            ocv=12.8+4*f['soc']; R=self.params['flight_r_ohm']
            request=np.clip((d.ctrl[3::4]-vel[3])*SPIN*.009/KT+self.idle_A,self.idle_A,80.)
            hi=ocv; lo=ocv*.5
            for _ in range(14):
                v=(hi+lo)*.5
                I=np.minimum(request,np.maximum(self.idle_A,(.965*v-emf)/RM))
                P=float(((emf+RM*I)*I).sum())/.965
                if P*R>v*(ocv-v): hi=v
                else: lo=v
            if lo==ocv*.5: raise FloatingPointError('flight bus collapse')
            cap=KT*np.maximum(0.,np.minimum(request,(.965*lo-emf)/RM)-self.idle_A)
        w=abs(vel[2])*GEAR; V=min(7.4,.94*g['V']) if g['soc']>0 else 0.
        wheel=np.minimum(.0392*V/7.4,.147*np.maximum(0.,V/7.4-w/52.36))*GEAR*.82
        v12=min(12.,.94*g['V'])/12 if g['soc']>0 else 0.
        t=np.minimum(6.*v12,9.0*np.maximum(0.,v12-abs(vel[0])/6.))
        s=np.minimum(1.569*v12,4.903*np.maximum(0.,v12-abs(vel[1])/7.874))
        limits=m.actuator_forcerange.reshape(4,4,2)
        limits[:,0,1]=t; limits[:,1,1]=s; limits[:,2,1]=wheel; limits[:,3,1]=cap
        limits[:,:,0]=-limits[:,:,1]
        # local positive motor torque only, sign depends on installation
        limits[::2,3,0]=0.; limits[1::2,3,1]=0.
        self.drive_vel=vel

    def _ledger(self):
        tau=self.data.actuator_force.reshape(4,4).T
        self.motor_A=abs(tau[3])/KT+self.idle_A
        self.peak_motor_A=max(self.peak_motor_A,float(max(self.motor_A)))
        p=(KT*abs(self.drive_vel[3])*self.motor_A+RM*self.motor_A**2)/.965
        # 12 V joint rails, 7.4 V wheel rail and 5W hotel load on ground pack.
        a=abs(tau[:3]); mech=np.maximum(0.,tau[:3]*self.drive_vel[:3])
        ground=5.+float(mech.sum()/.70+2.*a[0].sum()+3.*a[1].sum()+4.*a[2].sum())/.9
        for name,P,Ah in [('flight',float(p.sum()),10.),('ground',ground,4.)]:
            bus=self.power[name]; ocv=12.8+4*bus['soc']; R=self.params[name+'_r_ohm']
            # High-voltage branch of P=(Voc-I*R)*I, with brownout flagged at collapse.
            disc=ocv**2-4*R*P
            if disc<0: raise FloatingPointError(name+' bus collapse')
            V=(ocv+disc**.5)/2; A=P/V if bus['soc']>0 else 0.
            if name=='flight':
                self.esc_A=p/V
                self.peak_esc_A=np.maximum(self.peak_esc_A,self.esc_A)
                if max(self.esc_A)>80.000001: raise FloatingPointError('ESC input overcurrent')
            dq=A/4320000
            bus.update(V=V,A=A,W=V*A,soc=max(0.,bus['soc']-dq/Ah),Ah=bus['Ah']+dq,
                       Wh=bus['Wh']+V*dq,peak_A=max(bus['peak_A'],A))

    def _aero(self):
        d=self.data; cfg=self.params
        w=d.qvel[self.v[3]]*SPIN
        f=KF*w*w*cfg['thrust_scale']
        f[w<1.]=0.
        if cfg['props_off']: f.fill(0.)
        if cfg['fault_at_s'] is not None and self.steps/1200>=cfg['fault_at_s']:
            j=cfg['fault_rotor']; before=float(f[j]); f[j]*=cfg['fault_efficiency']
            if f[j]<before and not self.fail['fault_injected']:
                self.fail.update(fault_injected=True,fault_first_t=self.steps/1200,
                                 fault_before_N=before,fault_after_N=float(f[j]),fault_rotor=j)
        self.force=f
        axis=d.xmat[self.props,2::3]
        d.xfrc_applied[self.props,:3]=axis*f[:,None]
        d.xfrc_applied[self.props,3:]=axis*(-SPIN*KQ*f)[:,None]

    def step(self,action):
        a=np.array([action[k] for k in FIELDS],dtype=float)
        if a.shape!=(7,) or not np.isfinite(a).all(): raise ValueError('invalid action')
        a=np.clip(a,LO,HI)
        m,d=self.model,self.data
        self.touch[:]=False; self.pairs.clear()
        torque=np.zeros(4)
        for k in range(24):
            self.pending.append(a); u=self.pending.popleft()
            if k==0 or k==self.delay%24:
                self._control(u,((self.delay%24 or 24) if k==0 else 24-k)/1200)
            self._aero()
            self._limits()
            mj.mj_step(m,d)
            self._ledger()
            torque+=d.actuator_force[3::4]
            self.steps+=1
            if d.ncon: self._contacts()
            else: self.load.fill(0.)
            if self.obs_end is not None and not self.passed and d.qpos[0]>self.obs_start-1.5:
                self._crossing()
        mj.mj_forward(m,d)
        self.i+=1
        if d.warning.number.any() or not np.isfinite(d.qpos).all(): raise FloatingPointError('unstable plant')
        self._sense()
        rpm=np.array(self.obs['rpm']); accel=(rpm-self.prev_rpm)*(pi/30/.02)
        expected=KF*((rpm+self.prev_rpm)*(pi/60))**2*KQ
        # Simulated ESC torque estimate (20ms mean ±0.004 N m) and noisy tachometer difference.
        load=(self.torque_rng.normal(torque/24,.004)-.0001310358*accel)*SPIN
        self.residual=.85*self.residual+.15*np.where(expected>.05,np.clip(1-load/np.maximum(.05,expected),0,1),0.)
        self.prev_rpm=rpm
        self.obs['fault']=self.raw['fault']=self.residual.tolist()
        return deepcopy(self.obs)

    def truth(self):
        d=self.data
        return dict(**deepcopy(self.raw),**self.fail,**self.events,params=self.params.copy(),
                    xml_sha256=self.xml_sha256,config_sha256=CONFIG_SHA,mass_kg=float(self.model.body_mass.sum()),
                    power=deepcopy(self.power),esc_A=self.esc_A.tolist(),motor_A=self.motor_A.tolist(),peak_motor_A=self.peak_motor_A,
                    peak_esc_A=self.peak_esc_A.tolist(),
                    joint_rate=d.qvel[self.v].tolist(),torque_range=self.model.actuator_forcerange.tolist(),
                    progress_m=float(d.qpos[0]-self.x0),passed=self.passed,collision=self.collision,
                    airborne=not self.pairs,grounded=bool(np.any(self.load>.1)),load_N=self.load.tolist(),
                    native_step=self.steps,delay_steps=self.delay,swing=d.qpos[self.q[1]].tolist(),
                    actual_delay_s=self.delay/1200,crossing=self.window.copy(),
                    thrust_N=self.force.tolist(),target_N=self.cmd.tolist(),
                    prop_wrench=d.xfrc_applied[self.props].tolist(),
                    pos=d.qpos[:3].tolist(),ctrl=d.ctrl.tolist(),qpos=d.qpos.tolist(),
                    qvel=d.qvel.tolist(),actuator_force=d.actuator_force.tolist(),pairs=sorted(self.pairs),
                    nonwheel=any(not g.startswith('wheel_geom_') for g,_ in self.pairs))

    def rgb(self,camera='onboard'):
        from atmo_r11.hw2 import scene
        return scene.rgb(self.model,self.data,camera=camera)

    def close(self):
        if self.scene!='bare':
            from atmo_r11.hw2 import scene
            scene.close(self.model)

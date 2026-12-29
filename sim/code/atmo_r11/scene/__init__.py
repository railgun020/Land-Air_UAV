"""R11 MuJoCo scene and one-way sensor boundary. XML coordinates: +X forward."""
from xml.etree.ElementTree import SubElement
import math
from .fields import FIELDS, attach
import numpy as np
import mujoco as mj

ROADS = {'road': (), 'single': (6.,), 'double': (6.,8.)}
CAMERAS = ('onboard','external')
_renderers = {}


def configure(root, scene='road', seed=0, params=None):
    """Augment the verified in-memory MJCF, without touching vehicle dynamics."""
    if scene not in ROADS and scene not in FIELDS:
        raise ValueError(f'unsupported scene {scene!r}')
    world = root.find('worldbody')
    base = world.find("body[@name='base']")
    ground = world.find("geom[@name='floor']")
    assets = root.find('asset')
    if base is None or ground is None or assets is None or root.find('.//camera') is not None:
        raise ValueError('missing R9 nodes or duplicate camera')
    if root.find('visual') is not None:
        raise ValueError('unexpected existing visual configuration')
    fovy = float((params or {}).get('camera_fovy', 65.))
    if not 30 <= fovy <= 110:
        raise ValueError('camera_fovy outside [30,110] deg')
    visual = SubElement(root, 'visual')
    SubElement(visual,'global',offwidth='320',offheight='240')
    SubElement(visual,'quality',offsamples='2',shadowsize='1024')
    SubElement(visual,'map',znear='.0002',zfar='10')
    SubElement(visual,'headlight',ambient='.46 .46 .46',diffuse='.38 .38 .38',specular='.05 .05 .05')
    SubElement(assets,'texture',type='skybox',builtin='gradient',rgb1='.28 .51 .73',rgb2='.81 .88 .94',width='128',height='768')
    SubElement(world,'light',pos='0 0 10',dir='.25 .3 -1',directional='true',castshadow='false',diffuse='.42 .42 .39')
    SubElement(base,'camera',name='onboard',mode='fixed',pos='.18 0 .12',xyaxes='0 -1 0 .207912 0 .978148',fovy=str(fovy))
    SubElement(base,'camera',name='external',mode='track',pos='-1.8 -1.9 .85',xyaxes='.725953 -.687745 0 .212435 .224237 .951099',fovy='47')
    # Static paint and obstacle dimensions from local build123d; no added vehicle shapes.
    ground.set('rgba','.29 .31 .34 1')
    for i, y in enumerate((-1.2,1.2)):
        SubElement(world,'geom',name=f'paint_edge_{i}',type='box',pos=f'30 {y} .001',size='50 .045 .001',rgba='.88 .88 .83 1',contype='0',conaffinity='0')
    for n in range(-5,31):
        SubElement(world,'geom',name=f'paint_mid_{n}',type='box',pos=f'{2*n} 0 .001',size='.4 .025 .001',rgba='.93 .72 .22 1',contype='0',conaffinity='0')
    attach(world,scene)
    for idx, x in enumerate(ROADS.get(scene,())):
        SubElement(world,'geom',name=f'obstacle_{idx}',type='box',pos=f'{x} 0 .325',size='.25 1.25 .325',rgba='.85 .30 .10 1',contype='1',conaffinity='2',friction='1 .005 .0001',solref='.008 1')
    return {}


def rgb(model, data, camera='onboard'):
    """Read an RGB exposure at current qpos. No mj_step or write to caller data."""
    if camera not in CAMERAS:
        raise ValueError(f'unknown camera {camera!r}')
    if not (math.isfinite(data.time) and np.isfinite(data.qpos).all()):
        raise ValueError('invalid state at exposure')
    key = id(model)
    if key not in _renderers:
        _renderers[key] = (mj.Renderer(model,height=240,width=320), mj.MjData(model))
    renderer, view = _renderers[key]
    view.qpos[:] = data.qpos
    view.time = data.time
    mj.mj_fwdPosition(model, view)
    renderer.update_scene(view,camera=camera)
    result = renderer.render()
    if result.dtype != np.uint8 or result.shape != (240,320,3):
        raise RuntimeError('invalid RGB frame')
    return result.copy()


def close(model):
    pair = _renderers.pop(id(model),None)
    if pair is not None:
        pair[0].close()

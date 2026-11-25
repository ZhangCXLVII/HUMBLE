"""Transplant only official Dex3 links; preserve all original body actuators."""
import copy
import xml.etree.ElementTree as ET
from humble.envs.scenes.geometry import add, fmt
from humble.envs.scenes.interaction import frame_sites


def configure_dex3(root,paths,settings):
    source=ET.parse(paths.assets/'robots/unitree_g1/dex3_1/official-g1-with-dex3.xml').getroot()
    meshdir=paths.assets/'robots/unitree_g1/dex3_1/meshes'
    asset=root.find('asset');actuator=root.find('actuator')
    for mesh in source.findall('asset/mesh'):
        if '_hand_' not in mesh.get('name',''):continue
        m=copy.deepcopy(mesh);m.set('name','dex3/'+m.get('name'));m.set('file',str(meshdir/m.get('file')));asset.append(m)
    for side in ['left','right']:
        wrist=next(b for b in root.iter('body') if b.get('name')=='robot/'+side+'_wrist_yaw_link')
        official=next(b for b in source.iter('body') if b.get('name')==side+'_wrist_yaw_link')
        # The original static hand and its mass are replaced by the official palm
        # aggregate inertia and articulated fingers. No upstream body joint changes.
        for child in list(wrist):
            if child.tag in ['inertial','site'] or child.tag=='geom' and (child.get('name','').endswith('_hand_collision') or child.get('name') in (['visual/26'] if side=='left' else ['visual/34'])):
                wrist.remove(child)
        wrist.insert(0,copy.deepcopy(official.find('inertial')))
        for g in official.findall('geom'):
            if '_hand_palm_' not in g.get('mesh',''):continue
            geom=copy.deepcopy(g);geom.set('mesh','dex3/'+g.get('mesh'));geom.set('density','0')
            visual=g.get('contype')=='0';geom.set('group','2' if visual else '3')
            geom.set('name','dex3/'+side+('/palm_visual' if visual else '/palm_collision'))
            if not visual:
                geom.set('condim','4');geom.set('friction',fmt(settings['friction']));geom.set('solref','0.012 1')
            wrist.append(geom)
        for body in official.findall('body'):
            subtree=copy.deepcopy(body)
            for element in subtree.iter():
                if 'name' in element.attrib:element.set('name','dex3/'+element.get('name'))
                if 'mesh' in element.attrib:element.set('mesh','dex3/'+element.get('mesh'))
                if element.tag=='joint':
                    element.set('armature',str(settings['joint_armature']));element.set('damping',str(settings['joint_damping']))
                    element.set('solreflimit','0.01 1');element.set('solimplimit','0.99 0.999 0.001')
                    name=element.get('name');limits=element.get('range');effort=fmt([float(x)*settings['effort_scale'] for x in element.get('actuatorfrcrange').split()])
                    add(actuator,'position',name=name,joint=name,kp=[settings['finger_kp']],kv=[settings['finger_kv']],ctrllimited='true',ctrlrange=limits,forcelimited='true',forcerange=effort)
                elif element.tag=='geom':
                    visual=element.get('contype')=='0';element.set('group','2' if visual else '3');element.set('density','0')
                    if not visual:
                        element.set('condim','4');element.set('friction',fmt(settings['friction']));element.set('solref','0.012 1')
            # Name collision geoms explicitly for per-finger contact observations.
            for link in subtree.iter('body'):
                for i,geom in enumerate(link.findall('geom')):geom.set('name',link.get('name')+('/visual' if geom.get('contype')=='0' else '/collision')+str(i))
                if link.get('name').endswith('_1_link') and ('index' in link.get('name') or 'middle' in link.get('name')):
                    add(link,'site',name=link.get('name')+'/tip',pos=[.043,0,0],size=[.004],rgba=[1,.7,.1,1],group=5)
                elif link.get('name').endswith('thumb_2_link'):
                    add(link,'site',name=link.get('name')+'/tip',pos=[0,-.043 if side=='left' else .043,0],size=[.004],rgba=[1,.7,.1,1],group=5)
            wrist.append(subtree)
        frame_sites(wrist,'robot/'+side+'_palm',settings[side+'_palm_position_wrist'],settings[side+'_palm_quaternion_wrist'],group=5,length=.05)

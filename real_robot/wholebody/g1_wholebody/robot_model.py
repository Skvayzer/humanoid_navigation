"""The robot for the viewer: one MESH_RESOURCE marker per visual mesh of the training model (robot.xml), posed by the
executor's own forward kinematics (FastKinematics.frames, the joints it reads from LowState) and the pelvis pose.

The meshes are the simplified copies the viewer serves itself (real_robot/lichtblick/make_robot_meshes.py ->
g1_meshes/<mesh>.stl at --robot-mesh-url): the robot never sends geometry, only poses (~45 markers, 10 Hz).
"""
import xml.etree.ElementTree as ET

import numpy as np

from wholebody_core import quat_matrix

from .frames import matrix_quat


def visual_meshes(xml_path):
    """[(body, mesh, T_body_geom 4x4, rgba)] of every visual mesh geom (duplicates in the file dropped)."""
    root = ET.parse(str(xml_path)).getroot()
    materials = {m.get('name'): [float(v) for v in m.get('rgba').split()] for m in root.iter('material') if m.get('rgba')}
    default_material = None
    for d in root.iter('default'):
        if d.get('class') == 'visual':
            g = d.find('geom')
            default_material = None if g is None else g.get('material')
    out, seen = [], set()
    for body in root.iter('body'):
        for g in body.findall('geom'):
            if g.get('class') != 'visual' or not g.get('mesh'):
                continue
            pos, quat = g.get('pos', '0 0 0'), g.get('quat', '1 0 0 0')
            key = (body.get('name'), g.get('mesh'), pos, quat)
            if key in seen:
                continue
            seen.add(key)
            t = np.eye(4)
            t[:3, :3] = quat_matrix(np.array(quat.split(), float)); t[:3, 3] = np.array(pos.split(), float)
            rgba = materials.get(g.get('material') or default_material, [0.7, 0.7, 0.7, 1.0])
            out.append((body.get('name'), g.get('mesh'), t, rgba))
    return out


class RobotMarkers:
    """A MarkerArray built once; update() only rewrites the poses (Foxy message fields are slow to create)."""
    SILVER, DARK = (0.80, 0.82, 0.85, 1.0), (0.25, 0.27, 0.31, 1.0)     # the model's silver / black, a little lighter

    def __init__(self, xml_path, url_base, frame, ns='g1', tint=None):
        """tint: one rgba for every mesh (the plan's ghost), else the model's silver / black."""
        from visualization_msgs.msg import Marker, MarkerArray
        self.meshes = visual_meshes(xml_path)
        self.msg = MarkerArray(); self.gone = MarkerArray()
        for k, (body, mesh, _, rgba) in enumerate(self.meshes):
            m = Marker(); m.header.frame_id = frame; m.ns = ns; m.id = k; m.type = Marker.MESH_RESOURCE
            m.mesh_resource = '%s/%s.stl' % (url_base.rstrip('/'), mesh); m.mesh_use_embedded_materials = False
            m.scale.x = m.scale.y = m.scale.z = 1.0
            m.color.r, m.color.g, m.color.b, m.color.a = tint or (self.DARK if rgba[0] < 0.5 else self.SILVER)
            self.msg.markers.append(m)
            d = Marker(); d.header.frame_id = frame; d.ns = ns; d.id = k; d.action = 2       # DELETE: hide it
            self.gone.markers.append(d)

    def update(self, bodies, pelvis_pos, pelvis_quat_wxyz, stamp):
        """bodies: FastKinematics.frames(q)[0] (pelvis frame) -> the MarkerArray in the map frame."""
        base = np.eye(4); base[:3, :3] = quat_matrix(np.asarray(pelvis_quat_wxyz, float)); base[:3, 3] = pelvis_pos
        for m, (body, _, local, _) in zip(self.msg.markers, self.meshes):
            t = base @ bodies[body] @ local
            m.header.stamp = stamp
            m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in t[:3, 3])
            o = m.pose.orientation; o.w, o.x, o.y, o.z = (float(v) for v in matrix_quat(t[:3, :3]))
        return self.msg

#!/usr/bin/env python3
"""Writes g1-layout.json: the G1 whole-body viewer's layout for Lichtblick (run.sh serves it; the app installs it on
every open, so edit it here, not in the app).

Two panels: the 3D view in the map frame (virtual obstacles with their ids, the ESDF slice that fades out in free
space, the lidar band the fields use, the robot's sites, pelvis, goal and the plan) and "G1 demo" (extensions/: modes,
goal, obstacle editor, ESDF height, planner). The 3D panel's tools: Publish pose (drag) = goal, Publish point (click)
= select / move an obstacle or set the cursor, Publish pose estimate (drag) = place an obstacle (/g1_wb/obstacle_pose).

  python3 make_layout.py        (writes g1-layout.json next to it)
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / 'g1-layout.json'
ESDF_SCRIPT = HERE.parent / 'foxglove' / 'esdf_slice.ts'
WINDOW_SCRIPT = HERE.parent / 'foxglove' / 'esdf_window.ts'   # the ESDF window's dashed border

# Palette (light and dark schemes): robot blue, plan violet (executor), goal / route green, ESDF red-orange (danger),
# lidar slate, obstacles amber / teal / slate (executor), selected obstacle + click cursor fuchsia.
THREE_D = {
    # fixed view of the gantry area from behind the start, not following the robot (following shook the view)
    'cameraState': {'perspective': True, 'distance': 7.5, 'phi': 52, 'thetaOffset': -90, 'targetOffset': [1.5, 0, 0],
                    'target': [0, 0, 0], 'targetOrientation': [0, 0, 0, 1], 'fovy': 45, 'near': 0.01, 'far': 500},
    'followMode': 'follow-none', 'followTf': 'map',
    # no backgroundColor: the 3D view follows the app's light / dark scheme
    # meshUpAxis z_up: the G1 STL meshes are ROS (z up); the default y_up turns every STL 90 deg about x
    'scene': {'enableStats': False, 'maxFps': 30, 'meshUpAxis': 'z_up',
              'transforms': {'visible': False, 'showLabel': False, 'axisScale': 0.5, 'lineWidth': 1}},
    'transforms': {},
    'publish': {'type': 'point', 'pointTopic': '/g1_wb/click_point', 'poseTopic': '/g1_wb/goal_pose',
                'poseEstimateTopic': '/g1_wb/obstacle_pose', 'poseEstimateXDeviation': 0.5, 'poseEstimateYDeviation': 0.5,
                'poseEstimateThetaDeviation': 0.26},
    'layers': {'grid': {'layerId': 'foxglove.Grid', 'visible': True, 'frameId': 'map', 'size': 12, 'divisions': 24,
                        'color': '#80808040', 'lineWidth': 1}},   # grey: visible on both schemes
    # every point cloud names its colorField: without one the app picks a field itself and switches the colour mode to a
    # colour map, whatever colorMode says (that turned the rgba ESDF slice into turbo)
    'topics': {
        '/g1_wb/virtual_scene': {'visible': True},
        '/studio_script/esdf_window': {'visible': True},
        '/studio_script/esdf_slice': {'visible': True, 'pointSize': 7, 'pointShape': 'square', 'decayTime': 0,
                                      'colorMode': 'rgba-fields', 'colorField': 'sdf', 'explicitAlpha': 1},
        '/g1_wb/obstacles_band': {'visible': True, 'pointSize': 3.5, 'pointShape': 'circle', 'decayTime': 0,
                                  'colorMode': 'flat', 'colorField': 'intensity', 'flatColor': '#475569d9'},   # slate: the world is neutral
        '/g1_wb/sites': {'visible': True, 'pointSize': 9, 'pointShape': 'circle', 'decayTime': 0, 'colorField': 'sdf',
                         'colorMode': 'gradient', 'gradient': ['#dc2626ff', '#2563ebff'], 'minValue': 0, 'maxValue': 0.3},   # near: red, clear: robot blue
        '/g1_wb/pelvis': {'visible': True, 'type': 'arrow', 'arrowScale': [0.45, 0.08, 0.08], 'color': '#1d4ed8ff'},
        '/g1_wb/goal': {'visible': True, 'type': 'arrow', 'arrowScale': [0.3, 0.12, 0.12], 'color': '#16a34aff'},
        '/g1_wb/goal_pose': {'visible': False},
        '/g1_wb/plan': {'visible': True},
        '/g1_wb/ghost': {'visible': True},          # the plan's ghost G1 (G1 demo panel: Plan ghost on/off)
        '/g1_wb/route': {'visible': True},          # the guidance field's path to the goal (eye toggle in the topic list)
        '/g1_wb/robot': {'visible': True},          # the G1 model: simplified meshes (g1_meshes/) posed by the executor
        '/g1_wb/esdf_cube': {'visible': False},
        '/g1_wb/sdf_slice': {'visible': False},
    },
    'synchronize': False, 'imageMode': {},
}

PANEL = 'g1-demo.G1 demo!panel'
LAYOUT = {
    'configById': {'3D!world': THREE_D, PANEL: {}},
    'globalVariables': {'esdf_z': 0.7},
    'userNodes': {'esdf-slice': {'name': 'esdf_slice', 'sourceCode': ESDF_SCRIPT.read_text()},
                  'esdf-window': {'name': 'esdf_window', 'sourceCode': WINDOW_SCRIPT.read_text()}},
    'playbackConfig': {'speed': 1},
    'layout': {'direction': 'row', 'splitPercentage': 70, 'first': '3D!world', 'second': PANEL},
}

if __name__ == '__main__':
    OUT.write_text(json.dumps(LAYOUT, indent=1) + '\n')
    print('wrote', OUT)

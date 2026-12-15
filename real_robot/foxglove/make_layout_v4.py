#!/usr/bin/env python3
"""wholebody_layout_v4.json from wholebody_layout_v3.2.json: the plan of plan-tracking policies (COMBO_FIX + planner v1).

Changes: the 3D panel shows /g1_wb/plan (executing plan: green pelvis path, white = its current point; grey = the other
candidates of the last replan; relayed Foxy -> Humble by marker_relay.py); the wb_status script (single source:
wb_status.ts) adds the plan record of /g1_wb/status; a fourth indicator shows the planner state (PLAN / reactive /
standby / DOWN / ERROR); the ESDF slice fades out in free space (per-point colour, esdf_slice.ts); a "Plan" tab plots the planner time and the chosen chunk's clearance.

  python3 make_layout_v4.py [SRC OUT]      (default wholebody_layout_v3.2.json -> wholebody_layout_v4.json)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC, OUT = (sys.argv[1:3] + ['wholebody_layout_v3.2.json', 'wholebody_layout_v4.json'][len(sys.argv[1:3]):])
v = json.loads((HERE / SRC).read_text())
cfg = v['configById']
three = next(k for k in cfg if k.startswith('3D!'))
cfg[three]['topics']['/g1_wb/plan'] = {'visible': True}
# ESDF slice: per-point colour + alpha from esdf_slice.ts (free space fades out, far cells not drawn)
cfg[three]['topics']['/studio_script/esdf_slice'] = {'visible': True, 'pointSize': 8, 'pointShape': 'square', 'decayTime': 0,
                                                     'colorMode': 'rgba-fields', 'explicitAlpha': 1}
for node in v['userNodes'].values():
    if node.get('name') == 'wb_status':
        node['sourceCode'] = (HERE / 'wb_status.ts').read_text()
    if node.get('name') == 'esdf_slice':
        node['sourceCode'] = (HERE / 'esdf_slice.ts').read_text()
cfg['Indicator!plan'] = {
    'path': '/studio_script/wb_status.plan', 'style': 'background', 'fallbackColor': '#555555', 'fallbackLabel': 'plan: ?',
    'rules': [
        {'operator': '=', 'rawValue': 'PLAN', 'color': '#1f9d4a', 'label': 'PLAN (planner v1)'},
        {'operator': '=', 'rawValue': 'reactive', 'color': '#c89a10', 'label': 'reactive (no plan)'},
        {'operator': '=', 'rawValue': 'standby', 'color': '#606060', 'label': 'plan: standby'},
        {'operator': '=', 'rawValue': 'planner starting', 'color': '#606060', 'label': 'planner starting'},
        {'operator': '=', 'rawValue': 'planner DOWN', 'color': '#d02020', 'label': 'PLANNER DOWN'},
        {'operator': '=', 'rawValue': 'planner ERROR', 'color': '#d02020', 'label': 'PLANNER ERROR'},
        {'operator': '=', 'rawValue': 'no planner', 'color': '#404040', 'label': 'no planner'},
    ], 'fontSize': 14}
cfg['Plot!plan'] = {
    'paths': [{'value': '/studio_script/wb_status.plan_ms', 'enabled': True, 'timestampMethod': 'receiveTime', 'label': 'planner ms'},
              {'value': '/studio_script/wb_status.plan_clear_cm', 'enabled': True, 'timestampMethod': 'receiveTime',
               'label': 'chosen chunk clearance cm'},
              {'value': '/studio_script/wb_status.plan_drops', 'enabled': True, 'timestampMethod': 'receiveTime', 'label': 'dropped plans'}],
    'minYValue': -10, 'showXAxisLabels': True, 'showYAxisLabels': True, 'showLegend': True, 'legendDisplay': 'floating',
    'showPlotValuesInLegend': True, 'isSynced': True, 'xAxisVal': 'timestamp', 'followingViewWidth': 60}
cfg['Tab!info']['tabs'].append({'title': 'Plan', 'layout': 'Plot!plan'})


def swap(node):
    """Indicator row: mode | rope | obstacles  ->  mode | rope | obstacles | plan."""
    if isinstance(node, dict):
        if node.get('second') == 'Indicator!obstacles' or node.get('first') == 'Indicator!obstacles':
            side = 'second' if node.get('second') == 'Indicator!obstacles' else 'first'
            node[side] = {'direction': 'row', 'splitPercentage': 50, 'first': 'Indicator!obstacles', 'second': 'Indicator!plan'}
            return True
        return any(swap(node[k]) for k in ('first', 'second') if k in node)
    return False


assert swap(v['layout']), 'indicator row not found'
(HERE / OUT).write_text(json.dumps(v, indent=1, ensure_ascii=False) + '\n')
print('written', OUT)

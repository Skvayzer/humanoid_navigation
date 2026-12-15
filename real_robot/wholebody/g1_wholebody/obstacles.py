"""Operator obstacles: typed items placed in the map by x, y, yaw from the viewer (the "G1 demo" panel).

An item is {id, type, x, y, yaw} (+ 'parts' for a box taken over from a scene file). Its type is a list of boxes in
the item's own frame: x across the obstacle (the way the robot walks over / under / through it), y along it. The
executor keeps the list (the single source of truth, echoed in /g1_wb/status) and turns it into a VirtualScene with
the scene's start and goal, so the fields, the planner and the markers see exactly what the panel lists.

Commands (/g1_wb/obstacles, std_msgs/String, JSON):
  {"op": "add", "type": T, "x": X, "y": Y, "yaw": YAW_RAD}      -> a new item (selected)
  {"op": "update", "id": N, "x": .., "y": .., "yaw": .., "type": ..}   any subset
  {"op": "remove", "id": N}   {"op": "clear"}   {"op": "select", "id": N | null}   (select changes no fields)
  {"op": "tool", "type": T}   the type a drag in 3D adds (no world change)
The 3D panel (executor side): a click on an obstacle selects it, on the floor moves the selected one there (or, with
nothing selected, sets the cursor); a drag adds an obstacle of the tool type at its start, facing the drag, or, when it
starts on an obstacle, turns that one to the drag (and centres it on the start).
"""
import copy
import math

# name: (label, parts); part = (dx, dy, half_x, half_y, half_z, z_centre), dims from the training scenes
TYPES = {
    'hurdle_10': ('Hurdle 10 cm (step over)', [(0, 0, .05, 1.0, .05, .05)]),
    'hurdle_20': ('Hurdle 20 cm (step over)', [(0, 0, .06, 1.0, .10, .10)]),
    'beam_116': ('Beam at 1.16 m (duck under)', [(0, 0, .08, 1.0, .22, 1.38)]),
    'beam_102': ('Beam at 1.02 m (duck under)', [(0, 0, .08, 1.0, .29, 1.31)]),
    'gate_047': ('Gate 0.47 m (side step)', [(0, -1.235, .036, 1.0, .76, .76), (0, 1.235, .036, 1.0, .76, .76)]),
    'wall_2m': ('Wall 2 m', [(0, 0, .05, 1.0, .76, .76)]),
    'wall_1m': ('Wall 1 m', [(0, 0, .05, .5, .76, .76)]),
    'column': ('Column 0.4 x 0.4 m', [(0, 0, .2, .2, .76, .76)]),
    'table': ('Table 0.8 x 0.64 m', [(0, 0, .4, .32, .02, .73)] +
              [(sx * .35, sy * .27, .025, .025, .355, .355) for sx in (-1, 1) for sy in (-1, 1)]),
}
CATEGORY = {'hurdle_10': 'hurdle', 'hurdle_20': 'hurdle', 'beam_116': 'beam', 'beam_102': 'beam', 'gate_047': 'wall_side',
            'wall_2m': 'wall', 'wall_1m': 'wall', 'column': 'wall', 'table': 'table_top'}
MAX_ITEMS = 40


def catalog():
    """[[type, label], ...] for the panel."""
    return [[k, v[0]] for k, v in TYPES.items()]


def item_parts(item):
    return item['parts'] if item.get('parts') else TYPES[item['type']][1]


def item_boxes(item):
    """Map-frame boxes (VirtualScene format) of one item."""
    c, s = math.cos(item['yaw']), math.sin(item['yaw'])
    out = []
    for k, (dx, dy, hx, hy, hz, z) in enumerate(item_parts(item)):
        out.append(dict(name='%d_%s_%d' % (item['id'], item['type'], k), category=item.get('category') or CATEGORY.get(item['type'], 'box'),
                        center=[item['x'] + c * dx - s * dy, item['y'] + s * dx + c * dy, z], half_size=[hx, hy, hz],
                        yaw=item['yaw'], item=item['id']))
    return out


def items_from_boxes(boxes, first_id=1):
    """A scene's map-frame boxes -> one 'box' item each (movable and removable like any other)."""
    items = []
    for k, b in enumerate(boxes):
        h = [float(v) for v in b['half_size']]
        items.append(dict(id=first_id + k, type='box', x=float(b['center'][0]), y=float(b['center'][1]), yaw=float(b.get('yaw', 0.)),
                          category=b.get('category', 'box'), label='%s (scene %s)' % (b.get('category', 'box'), b.get('name', '')),
                          parts=[(0., 0., h[0], h[1], h[2], float(b['center'][2]))]))
    return items


def item_at(items, x, y, margin=0.15):
    """The id of the item whose footprint (any part, + margin) holds map point (x, y), or None (the nearest centre wins)."""
    best = None
    for it in items:
        c, s = math.cos(it['yaw']), math.sin(it['yaw'])
        lx, ly = c * (x - it['x']) + s * (y - it['y']), -s * (x - it['x']) + c * (y - it['y'])
        if any(abs(lx - dx) <= hx + margin and abs(ly - dy) <= hy + margin for dx, dy, hx, hy, _, _ in item_parts(it)):
            d = math.hypot(x - it['x'], y - it['y'])
            if best is None or d < best[0]:
                best = (d, it['id'])
    return None if best is None else best[1]


class ObstacleSet:
    def __init__(self, items=()):
        self.items = [dict(i) for i in items]
        self.next_id = max([i['id'] for i in self.items], default=0) + 1
        self.selected = None
        self.tool = 'hurdle_20'                 # what a drag in 3D adds

    def reset(self, items):
        self.items = [dict(i) for i in items]
        self.next_id = max([i['id'] for i in self.items] + [self.next_id - 1]) + 1
        self.selected = None

    def boxes(self, items=None):
        return [b for i in (self.items if items is None else items) for b in item_boxes(i)]

    def edited(self, cmd):
        """The item list after `cmd` (the set itself unchanged: the executor may still refuse the new world).
        Returns (items, selected, text); raises ValueError for a bad command."""
        op = cmd.get('op')
        items = copy.deepcopy(self.items)
        find = lambda: next((i for i in items if i['id'] == int(cmd['id'])), None)
        num = lambda k, default: float(cmd[k]) if cmd.get(k) is not None else default
        if op == 'add':
            t = cmd.get('type')
            if t not in TYPES:
                raise ValueError('unknown obstacle type %r' % t)
            if len(items) >= MAX_ITEMS:
                raise ValueError('at most %d obstacles' % MAX_ITEMS)
            item = dict(id=self.next_id, type=t, x=num('x', 0.), y=num('y', 0.), yaw=num('yaw', 0.))
            items.append(item)
            return items, item['id'], 'added #%d %s at (%.2f, %.2f, %.0f deg)' % (item['id'], t, item['x'], item['y'], math.degrees(item['yaw']))
        if op == 'update':
            item = find()
            if item is None:
                raise ValueError('no obstacle #%s' % cmd.get('id'))
            if cmd.get('type') is not None and cmd['type'] != item['type']:
                if cmd['type'] not in TYPES:
                    raise ValueError('unknown obstacle type %r' % cmd['type'])
                item['type'] = cmd['type']; item.pop('parts', None); item.pop('category', None); item.pop('label', None)
            item['x'], item['y'], item['yaw'] = num('x', item['x']), num('y', item['y']), num('yaw', item['yaw'])
            return items, item['id'], 'moved #%d to (%.2f, %.2f, %.0f deg)' % (item['id'], item['x'], item['y'], math.degrees(item['yaw']))
        if op == 'remove':
            item = find()
            if item is None:
                raise ValueError('no obstacle #%s' % cmd.get('id'))
            items.remove(item)
            return items, None, 'removed #%d' % item['id']
        if op == 'clear':
            return [], None, 'all obstacles removed'
        raise ValueError('unknown op %r' % op)

    def commit(self, items, selected):
        self.items = items; self.selected = selected
        self.next_id = max([i['id'] for i in items] + [self.next_id - 1]) + 1

    def status(self):
        return [dict(id=i['id'], type=i['type'], label=i.get('label') or TYPES.get(i['type'], (i['type'],))[0],
                     x=round(i['x'], 3), y=round(i['y'], 3), yaw=round(i['yaw'], 4)) for i in self.items]


def scene_spec(boxes, start, goal, name='custom'):
    """VirtualScene spec in map coordinates (anchor (0, 0, 0), anchor_at_start=False)."""
    return dict(scene_id=name, start=[float(start[0]), float(start[1]), 0.], goal=[float(goal[0]), float(goal[1]), 0.75],
                boxes=[dict(b) for b in boxes])    # 'item' stays: the markers colour by it

"""Patch the 3D panel of the running viewer container (run.sh start): its single publish button with a hold-for-menu
(point / pose / pose estimate) becomes three buttons, one per tool, under our names:

  Place obstacle          = publish pose estimate -> /g1_wb/obstacle_pose (click the spot, then the direction)
  Select / move obstacle  = publish point         -> /g1_wb/click_point
  Set goal                = publish pose          -> /g1_wb/goal_pose

A button starts its tool (the 3D panel's own onChangePublishClickType: set the type + start); pressed again while
active it cancels. The patch is an exact replacement in one minified chunk of zurba/lichtblick:latest, done on a copy
inside the container (the image is untouched); if the chunk differs (a rebuilt image) it warns and changes nothing.

usage: python3 patch_bundle.py <container>
"""
import subprocess
import sys
import tempfile
from pathlib import Path

START = 'const Ot=e.interfaceMode==="3d"&&e.canPublish&&lt&&'
END = ',qt=D&&(0,I.jsx)(yy.A'
TOOLS = [('pose_estimate', 'Place obstacle: click the spot, then the direction'),
         ('point', 'Select / move obstacle: click it / click the floor'),
         ('pose', 'Set goal: click the spot, then the direction')]
NEW = (START + '(0,I.jsx)(I.Fragment,{children:' + repr([list(t) for t in TOOLS]).replace("'", '"') + '.map(([K,L])=>{'
       'const A=e.publishActive&&e.publishClickType===K;'
       'return(0,I.jsx)(xo.A,{placement:"left",title:A?"Cancel":L,children:(0,I.jsx)(ai.A,{className:s.iconButton,'
       'size:"small",color:A?"info":"inherit",onClick:()=>{A?e.onClickPublish():e.onChangePublishClickType(K)},'
       '"data-testid":"publish-"+K,children:Rn[K]})},K)})})')


def main(container):
    sh = lambda *a: subprocess.run(a, check=True, capture_output=True, text=True).stdout
    name = sh('docker', 'exec', container, 'sh', '-c', 'grep -l "e.canPublish&&lt&&" /src/*.js || true').strip()
    if not name or '\n' in name:
        print('warning: 3D publish buttons not patched (chunk not found: a rebuilt image?)'); return 1
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / 'chunk.js'
        sh('docker', 'cp', '%s:%s' % (container, name), str(local))
        s = local.read_text()
        i = s.find(START); j = s.find(END, i)
        if s.count(START) != 1 or j < 0:
            print('warning: 3D publish buttons not patched (code differs)'); return 1
        local.write_text(s[:i] + NEW + s[j:])
        sh('docker', 'cp', str(local), '%s:%s' % (container, name))
    print('3D panel: three tool buttons (Place obstacle / Select-move obstacle / Set goal)')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))

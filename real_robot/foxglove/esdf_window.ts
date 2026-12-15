// The ESDF window's border: a thin dashed red rectangle at the height of the "esdf_z" slider, around the area the
// policy's fields are computed in (and the esdf_slice script draws). The window is 5.12 x 5.12 m centred on the robot
// at each field solve (about once a second), so the rectangle follows the robot in steps. Only the cube's header is
// read (origin, cell size, shape: no decoding). /tf (~55 Hz) only wakes the script, so the border follows the slider.
import { Input } from "./types";
import { SceneUpdate } from "@foxglove/schemas";

export const inputs = ["/g1_wb/esdf_cube", "/tf"];
export const output = "/studio_script/esdf_window";

const DASH_M = 0.15, GAP_M = 0.1;
const COLOR = { r: 0.88, g: 0.11, b: 0.28, a: 0.9 };    // rose red: apart from the ESDF's dark reds and oranges
const THICKNESS_PX = 1.5;

let box: { x0: number; y0: number; x1: number; y1: number; z0: number; dx: number; nz: number; stamp: any } | undefined;
let shown = "";

export default function script(event: Input<"/g1_wb/esdf_cube"> | Input<"/tf">, globalVars: any): SceneUpdate | undefined {
  if (event.topic === "/g1_wb/esdf_cube") {
    const m: any = event.message;
    const f = String(m.header.frame_id).split(" ");
    if (f[0] !== "esdf") return undefined;
    const nz = Number(f[5]), nx = m.height / nz, ny = m.width, dx = Number(f[4]);
    const ox = Number(f[1]), oy = Number(f[2]);
    box = { x0: ox - dx / 2, y0: oy - dx / 2, x1: ox + (nx - 0.5) * dx, y1: oy + (ny - 0.5) * dx, z0: Number(f[3]), dx, nz,
            stamp: { sec: event.receiveTime.sec, nsec: event.receiveTime.nsec } };
  }
  if (!box) return undefined;
  const z = Number(globalVars?.esdf_z ?? 0.75);
  const k = Math.max(0, Math.min(box.nz - 1, Math.round((z - box.z0) / box.dx)));
  const zk = box.z0 + k * box.dx;
  const key = `${box.x0} ${box.y0} ${box.x1} ${box.y1} ${zk}`;
  if (key === shown) return undefined;
  shown = key;
  const points: { x: number; y: number; z: number }[] = [];
  const { x0, y0, x1, y1 } = box;
  for (const [ax, ay, bx, by] of [[x0, y0, x1, y0], [x1, y0, x1, y1], [x1, y1, x0, y1], [x0, y1, x0, y0]]) {
    const len = Math.hypot(bx! - ax!, by! - ay!);
    for (let t = 0; t < len; t += DASH_M + GAP_M) {
      const t1 = Math.min(len, t + DASH_M);
      points.push({ x: ax! + ((bx! - ax!) * t) / len, y: ay! + ((by! - ay!) * t) / len, z: zk },
                  { x: ax! + ((bx! - ax!) * t1) / len, y: ay! + ((by! - ay!) * t1) / len, z: zk });
    }
  }
  return {
    deletions: [],
    entities: [{
      timestamp: box.stamp, frame_id: "map", id: "esdf_window", lifetime: { sec: 0, nsec: 0 }, frame_locked: false,
      metadata: [], arrows: [], cubes: [], spheres: [], cylinders: [], triangles: [], texts: [], models: [],
      lines: [{
        type: 2,                                               // LINE_LIST: one dash per point pair
        pose: { position: { x: 0, y: 0, z: 0 }, orientation: { x: 0, y: 0, z: 0, w: 1 } },
        thickness: THICKNESS_PX, scale_invariant: true, points, color: COLOR, colors: [], indices: [],
      }],
    }],
  };
}

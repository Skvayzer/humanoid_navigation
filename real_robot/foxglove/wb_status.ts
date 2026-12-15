// Splits the executor's JSON status (incl. its plan record) (/g1_wb/status, 5 Hz) into fields for the Indicator and Plot panels.
import { Input } from "./types";

export const inputs = ["/g1_wb/status"];
export const output = "/studio_script/wb_status";

type Output = {
  mode: string;
  rope: string;
  obstacles: string;
  scene: string;
  goal: string;
  reason: string;
  policy_wait: string;
  step_ms: number;
  latency_ms: number;
  overruns: number;
  fields_age_s: number;
  field_solve_s: number;
  field_error: string;
  goal_dist_m: number;
  waypoint: number;
  latch: number;
  reached: boolean;
  hold: boolean;
  active_allowed: boolean;
  plan: string;          // planner state (plan-tracking policies): PLAN | reactive | standby | planner DOWN | planner ERROR | no planner
  plan_ms: number;       // planner process time of the last answer
  plan_clear_cm: number; // body-sphere clearance of the chosen chunk
  plan_count: number;
  plan_drops: number;
  plan_error: string;
};

const num = (v: unknown): number => (typeof v === "number" ? v : NaN);

function planFields(p: Record<string, unknown> | undefined) {
  if (!p) return { plan: "no planner", plan_ms: NaN, plan_clear_cm: NaN, plan_count: NaN, plan_drops: NaN, plan_error: "" };
  let state = "reactive";
  if (p.alive === false) state = "planner DOWN";
  else if (p.error) state = "planner ERROR";
  else if (p.ready === false) state = "planner starting";
  else if (!p.active) state = "standby";
  else if (p.valid) state = "PLAN";
  return {
    plan: state, plan_ms: typeof p.plan_s === "number" ? 1e3 * p.plan_s : NaN,
    plan_clear_cm: typeof p.clear_m === "number" ? 100 * p.clear_m : NaN,
    plan_count: num(p.plans), plan_drops: num(p.drops), plan_error: p.error == null ? "" : String(p.error),
  };
}

export default function script(event: Input<"/g1_wb/status">): Output | undefined {
  let s: Record<string, unknown>;
  try {
    s = JSON.parse(event.message.data);
  } catch {
    return undefined;
  }
  const mode = String(s.mode ?? "?");
  const wait = s.policy_wait == null ? "" : String(s.policy_wait);
  const xy = s.pelvis_xy as number[] | null;
  const fg = s.field_goal as number[] | null;
  const g = s.goal_xy as number[] | null;
  // the gantry procedure: slacken the rope only once the policy itself stands still (training stop latch at 0)
  let rope = "motors off";
  if (mode === "STAND_UP" || mode === "STAND") rope = "KEEP ROPE: stiff stand";
  else if (mode === "POLICY" && wait !== "") rope = "KEEP ROPE: policy waiting";
  else if (mode === "POLICY" && s.hold) rope = s.latch === 0 ? "standing: rope may slacken" : "KEEP ROPE: settling";
  else if (mode === "POLICY") rope = "walking";
  else if (mode === "DAMP") rope = "DAMP";
  return {
    mode, rope, obstacles: String(s.obstacles ?? "?"), scene: String(s.scene ?? "?"),
    goal: g ? `(${g[0].toFixed(2)}, ${g[1].toFixed(2)})` : "scene goal",
    reason: String(s.reason ?? ""), policy_wait: wait,
    step_ms: num(s.step_ms), latency_ms: num(s.latency_ms), overruns: num(s.overruns),
    fields_age_s: num(s.fields_age_s), field_solve_s: num(s.field_solve_s),
    field_error: s.field_error == null ? "" : String(s.field_error),
    goal_dist_m: xy && fg ? Math.hypot(xy[0] - fg[0], xy[1] - fg[1]) : NaN,
    waypoint: num(s.waypoint), latch: num(s.latch), reached: Boolean(s.reached), hold: Boolean(s.hold),
    active_allowed: Boolean(s.active_allowed),
    ...planFields(s.plan as Record<string, unknown> | undefined),
  };
}

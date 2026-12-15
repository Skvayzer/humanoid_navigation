"use strict";
// G1 demo: the one control panel of the G1 whole-body viewer (Lichtblick, plain JavaScript, served with the app from
// zurba-extensions/ so nobody installs anything). Everything it shows comes from the executor's /g1_wb/status (JSON,
// 5 Hz); everything it does is a message to the executor, which may refuse it (the reason is shown at the top).
//
//   robot      shadow / idle / stand / balance / go / stop / reset / DAMP (/g1_wb/operator); only what the current
//              mode accepts is enabled
//   goal       the 3D panel's "Publish pose" (drag) -> /g1_wb/goal_pose
//   obstacles  source virtual / real / both (/g1_wb/obstacle_mode); typed obstacles by x, y, yaw (/g1_wb/obstacles,
//              JSON): the 3D panel's "Publish point" (click) fills x, y; the list selects (highlighted in 3D) and
//              removes; a preset scene loads at the robot (/g1_wb/scene)
//   ESDF       the height of the 3D slice (layout variable esdf_z, read by the esdf_slice user script)

const T = { operator: "/g1_wb/operator", mode: "/g1_wb/obstacle_mode", scene: "/g1_wb/scene", speed: "/g1_wb/speed",
            edit: "/g1_wb/obstacles", status: "/g1_wb/status" };
const MODE_COLORS = { IDLE: "#5a5a66", SHADOW: "#2f6fdf", STAND_UP: "#c88a10", STAND: "#c88a10", POLICY: "#1f9d4a",
                      DAMP: "#d02020" };
// [command, label, colour, tooltip, enabled(status)]
const OPS = [
  ["shadow", "Shadow", "#2f6fdf", "IDLE -> SHADOW: the policy runs on live data, motors untouched", (s) => s.mode === "IDLE"],
  ["idle", "Idle", "#5a5a66", "SHADOW -> IDLE", (s) => s.mode === "SHADOW"],
  ["stand", "Stand", "#c88a10", "IDLE -> STAND (remote L1+A); needs an executor started with --active",
    (s) => s.mode === "IDLE" && s.active_allowed],
  ["balance", "Balance", "#1f9d4a", "STAND -> policy, goal = here (L1+X)", (s) => s.mode === "STAND"],
  ["go", "Go", "#1f9d4a", "walk to the goal (R1+A)", (s) => s.mode === "STAND" || (s.mode === "POLICY" && s.hold)],
  ["stop", "Stop", "#c88a10", "goal = here (R1+B)", (s) => (s.mode === "POLICY" && !s.hold) || s.mode === "SHADOW"],
  ["reset", "Reset", "#5a5a66", "DAMP -> IDLE (L1+Y)", (s) => s.mode === "DAMP"],
];
const SOURCES = [["virtual", "#e0701a"], ["real", "#7a7a86"], ["both", "#2f6fdf"]];

function el(tag, style, text) {
  const e = document.createElement(tag);
  if (style) Object.assign(e.style, style);
  if (text != null) e.textContent = text;
  return e;
}
const deg = (r) => (r * 180) / Math.PI;
const rad = (d) => (d * Math.PI) / 180;
const fmt = (v, n = 2) => (typeof v === "number" && isFinite(v) ? v.toFixed(n) : "–");

// the app's light / dark scheme (context.watch("colorScheme")): every colour below that is not a state colour is one of these
const THEMES = {
  dark: { bg: "#16171c", fg: "#e6e6e2", text2: "#c8c8c0", label: "#a8a8b0", muted: "#8d8d96", line: "#2c2d35", border: "#3a3b44",
          input: "#0f1014", card: "#1d1e25", btn: "#3a3b46", btnfg: "#ffffff", badge: "#3a3b44", sel: "#e879f9", selbg: "#4a1d52",
          bad: "#ff6b6b", warn: "#f0a040" },
  light: { bg: "#fafaf8", fg: "#26262a", text2: "#45454c", label: "#5c5c66", muted: "#7a7a84", line: "#e2e2e6", border: "#c9c9d0",
           input: "#ffffff", card: "#f0f0f3", btn: "#e1e2e8", btnfg: "#26262a", badge: "#8a8b94", sel: "#c026d3", selbg: "#fae8ff",
           bad: "#c62828", warn: "#b36b00" },
};

function initPanel(context) {
  const root = context.panelElement;
  let scheme = "";
  const applyTheme = (name) => {
    if (scheme === name) return;
    scheme = name;
    for (const [k, v] of Object.entries(THEMES[name === "light" ? "light" : "dark"])) root.style.setProperty("--" + k, v);
  };
  applyTheme("dark");
  Object.assign(root.style, { height: "100%", overflowY: "auto", boxSizing: "border-box", padding: "10px 12px",
    fontFamily: "system-ui, sans-serif", fontSize: "13px", lineHeight: "1.35", userSelect: "none",
    background: "var(--bg)", color: "var(--fg)" });

  // ------------------------------------------------------------------ publishing
  // Every output topic is advertised as soon as the type is known, not on the first click: the bridge's domain bridge
  // needs a moment to discover a new publisher, and a message sent right after advertising was lost.
  let stringType = "std_msgs/msg/String", advertisedAs = null;
  const OUT = [T.operator, T.mode, T.scene, T.speed, T.edit];
  const advertiseAll = (type) => {
    if (!context.advertise || advertisedAs === type) return;
    for (const t of OUT) {
      if (advertisedAs && context.unadvertise) context.unadvertise(t);
      context.advertise(t, type);
    }
    advertisedAs = type;
  };
  const send = (topic, data) => {
    if (!context.publish) return;
    advertiseAll(stringType);
    context.publish(topic, { data: String(data) });
  };
  const edit = (cmd) => send(T.edit, JSON.stringify(cmd));

  // ------------------------------------------------------------------ widgets
  const button = (label, color, tip, onClick, extra) => {
    const b = el("button", Object.assign({ font: "inherit", fontWeight: "600", padding: "6px 10px", borderRadius: "6px",
      border: "0", cursor: "pointer", color: String(color).startsWith("var(") ? "var(--btnfg)" : "#fff", background: color, minWidth: "64px" }, extra || {}), label);
    b.title = tip || "";
    b.addEventListener("click", onClick);
    return b;
  };
  const enable = (b, on) => { b.disabled = !on; b.style.opacity = on ? "1" : "0.3"; b.style.cursor = on ? "pointer" : "default"; };
  const section = (title) => {
    const box = el("div", { marginTop: "12px", paddingTop: "8px", borderTop: "1px solid var(--line)" });
    box.append(el("div", { fontSize: "11px", letterSpacing: "0.08em", textTransform: "uppercase", color: "var(--muted)",
      marginBottom: "6px" }, title));
    root.append(box);
    return box;
  };
  const row = (gap) => el("div", { display: "flex", flexWrap: "wrap", gap: gap || "6px", alignItems: "center" });
  const input = (width, step) => {
    const i = el("input", { width, font: "inherit", padding: "4px 6px", borderRadius: "5px", border: "1px solid var(--border)",
      background: "var(--input)", color: "var(--fg)", userSelect: "text" });
    i.type = "number"; i.step = step;
    return i;
  };
  const labelled = (text, w) => { const r = el("label", { display: "flex", alignItems: "center", gap: "4px", color: "var(--label)" }, text); r.append(w); return r; };

  // header: mode, plan, obstacle source, reason
  const head = row("8px");
  const modeBadge = el("div", { fontSize: "18px", fontWeight: "800", padding: "6px 14px", borderRadius: "8px",
    background: "var(--badge)", color: "#fff", letterSpacing: "0.04em" }, "NO DATA");
  const planBadge = el("div", { padding: "5px 10px", borderRadius: "6px", background: "var(--badge)", color: "#fff", fontWeight: "600" }, "plan –");
  const motors = el("div", { padding: "5px 10px", borderRadius: "6px", background: "var(--badge)", color: "#fff" }, "");
  head.append(modeBadge, planBadge, motors);
  const reason = el("div", { marginTop: "6px", minHeight: "18px", fontSize: "13px", color: "var(--text2)", wordBreak: "break-word" }, "waiting for /g1_wb/status …");
  const warning = el("div", { marginTop: "4px", color: "var(--warn)", fontSize: "12px", display: "none" });
  root.append(head, reason, warning);

  // robot
  const robot = section("Robot");
  const opRow = row();
  const opButtons = OPS.map(([cmd, label, color, tip, on]) => {
    const b = button(label, color, tip, () => send(T.operator, cmd)); opRow.append(b); return [b, on];
  });
  const damp = button("DAMP", "#d02020", "DAMP from any state (L2+B on the remote is faster)", () => send(T.operator, "damp"),
    { fontSize: "16px", padding: "8px 18px", marginLeft: "auto" });
  opRow.append(damp);
  const speedRow = row("8px");
  const speed = el("input", { flex: "1", minWidth: "120px" });
  Object.assign(speed, { type: "range", min: "0.1", max: "0.6", step: "0.05" });
  const speedText = el("div", { minWidth: "70px", fontVariantNumeric: "tabular-nums" });
  let speedSent = 0;
  speed.addEventListener("input", () => { speedSent = Date.now(); speedText.textContent = Number(speed.value).toFixed(2) + " m/s"; });
  speed.addEventListener("change", () => { speedSent = Date.now(); send(T.speed, Number(speed.value).toFixed(2)); });
  speedRow.append(el("span", { color: "var(--label)" }, "speed"), speed, speedText);
  const goalText = el("div", { marginTop: "6px", color: "var(--text2)" });
  robot.append(opRow, speedRow, goalText);

  // obstacles
  const obs = section("Obstacles");
  const srcRow = row();
  srcRow.append(el("span", { color: "var(--label)", marginRight: "2px" }, "fields from"));
  const srcButtons = SOURCES.map(([name, color]) => {
    const b = button(name, color, "obstacles of the policy's fields: " + name, () => send(T.mode, name), { minWidth: "56px" });
    srcRow.append(b); return [name, b];
  });
  const presetRow = row();
  const preset = el("select", { font: "inherit", padding: "4px", borderRadius: "5px", background: "var(--input)", color: "var(--fg)",
    border: "1px solid var(--border)", flex: "1" });
  presetRow.append(el("span", { color: "var(--label)" }, "preset"), preset,
    button("Load at robot", "var(--btn)", "replace all obstacles by this scene, laid out in front of the robot", () => {
      if (preset.value) send(T.scene, preset.value);
    }));
  presetRow.style.marginTop = "6px";

  const editor = el("div", { marginTop: "8px", padding: "8px", borderRadius: "8px", background: "var(--card)" });
  const editTitle = el("div", { fontWeight: "700", marginBottom: "6px" }, "New obstacle");
  const type = el("select", { font: "inherit", padding: "4px", borderRadius: "5px", background: "var(--input)", color: "var(--fg)",
    border: "1px solid var(--border)", width: "100%" });
  const x = input("64px", "0.05"), y = input("64px", "0.05"), yaw = input("56px", "15");
  const poseRow = row();
  poseRow.style.marginTop = "6px";
  const rot = (d) => button((d > 0 ? "+" : "−") + Math.abs(d) + "°", "var(--btn)", "rotate", () => {
    yaw.value = String(((Number(yaw.value) || 0) + d + 540) % 360 - 180); changed();
  }, { minWidth: "40px", padding: "4px 7px" });
  poseRow.append(labelled("x", x), labelled("y", y), labelled("yaw°", yaw), rot(-15), rot(15), rot(90));
  const hint = el("div", { marginTop: "5px", fontSize: "12px", color: "var(--muted)" },
    "3D panel → Publish point → click the floor: fills x, y");
  const actRow = row();
  actRow.style.marginTop = "6px";
  const add = button("Add", "#1f9d4a", "add this obstacle", () => {
    edit({ op: "add", type: type.value, x: Number(x.value), y: Number(y.value), yaw: rad(Number(yaw.value) || 0) });
  });
  const apply = button("Apply", "#2f6fdf", "move the selected obstacle here", () => {
    if (selected != null) edit({ op: "update", id: selected, type: type.value, x: Number(x.value), y: Number(y.value), yaw: rad(Number(yaw.value) || 0) });
  });
  const del = button("Delete", "#b03030", "remove the selected obstacle", () => { if (selected != null) edit({ op: "remove", id: selected }); });
  const deselect = button("New", "var(--btn)", "deselect: the editor adds a new obstacle", () => edit({ op: "select", id: null }));
  actRow.append(add, apply, del, deselect);
  editor.append(editTitle, type, poseRow, hint, actRow);

  const listHead = row();
  listHead.style.marginTop = "8px";
  const count = el("span", { color: "var(--label)" }, "");
  listHead.append(count, button("Clear all", "var(--btn)", "remove every obstacle", () => edit({ op: "clear" }),
    { marginLeft: "auto", padding: "3px 8px", minWidth: "0" }));
  const list = el("div", { marginTop: "4px", display: "flex", flexDirection: "column", gap: "3px" });
  obs.append(srcRow, presetRow, editor, listHead, list);

  // ESDF slice + numbers
  const esdf = section("ESDF slice · planner");
  const zRow = row("8px");
  const z = el("input", { flex: "1", minWidth: "120px" });
  Object.assign(z, { type: "range", min: "0.02", max: "1.5", step: "0.04", value: "0.70" });
  const zText = el("div", { minWidth: "60px", fontVariantNumeric: "tabular-nums" }, "z 0.70 m");
  const setZ = () => { zText.textContent = "z " + Number(z.value).toFixed(2) + " m"; context.setVariable && context.setVariable("esdf_z", Number(z.value)); };
  z.addEventListener("input", setZ);
  zRow.append(el("span", { color: "var(--label)" }, "height"), z, zText);
  const legend = el("div", { height: "10px", borderRadius: "4px", marginTop: "6px",
    background: "linear-gradient(90deg, #991b1b 0%, #dc2626 14%, #f97316 43%, rgba(251,146,60,0.3) 71%, rgba(253,186,116,0) 100%)" });
  const legendText = row();
  legendText.style.justifyContent = "space-between"; legendText.style.fontSize = "11px"; legendText.style.color = "var(--muted)";
  legendText.append(el("span", null, "inside"), el("span", null, "0.15 m"), el("span", null, "0.25 m"), el("span", null, "≥ 0.35 m: not drawn"));
  const numbers = el("div", { marginTop: "8px", fontSize: "12px", color: "var(--label)", fontVariantNumeric: "tabular-nums", whiteSpace: "pre-wrap" });
  esdf.append(zRow, legend, legendText, numbers);

  // ------------------------------------------------------------------ editor state
  let selected = null, items = [], lastCursor = "", lastSelected = undefined, typesShown = "", scenesShown = "";
  const fill = (it) => { type.value = it.type; x.value = it.x.toFixed(2); y.value = it.y.toFixed(2); yaw.value = deg(it.yaw).toFixed(0); };
  function changed() { /* the inputs are applied by Add / Apply only */ }

  const showList = () => {
    list.replaceChildren();
    count.textContent = items.length ? items.length + " obstacle" + (items.length > 1 ? "s" : "") : "no obstacles";
    for (const it of items) {
      const on = it.id === selected;
      const r = el("div", { display: "flex", alignItems: "center", gap: "8px", padding: "4px 6px", borderRadius: "5px",
        cursor: "pointer", background: on ? "var(--selbg)" : "var(--card)", border: on ? "1px solid var(--sel)" : "1px solid transparent" });
      r.append(el("span", { fontWeight: "700", color: on ? "var(--sel)" : "var(--fg)", minWidth: "28px" }, "#" + it.id),
        el("span", { flex: "1", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }, it.label),
        el("span", { color: "var(--label)", fontVariantNumeric: "tabular-nums", fontSize: "12px" },
          fmt(it.x) + ", " + fmt(it.y) + " · " + deg(it.yaw).toFixed(0) + "°"));
      const x_ = button("✕", "var(--btn)", "remove #" + it.id, (e) => { e.stopPropagation(); edit({ op: "remove", id: it.id }); },
        { minWidth: "0", padding: "1px 7px" });
      r.append(x_);
      r.addEventListener("click", () => edit({ op: "select", id: on ? null : it.id }));
      list.append(r);
    }
  };

  const show = (s) => {
    // header
    modeBadge.textContent = s.mode || "?";
    modeBadge.style.background = MODE_COLORS[s.mode] || "var(--badge)";
    const p = s.plan;
    let planState = "no planner", planColor = "var(--badge)";
    if (p) {
      if (p.alive === false) { planState = "planner DOWN"; planColor = "#d02020"; }
      else if (p.error) { planState = "planner ERROR"; planColor = "#d02020"; }
      else if (p.ready === false) { planState = "planner starting"; planColor = "#5a5a66"; }
      else if (!p.active) { planState = "plan standby"; planColor = "#5a5a66"; }
      else if (p.valid) { planState = "PLAN"; planColor = "#1f9d4a"; }
      else { planState = "reactive"; planColor = "#c89a10"; }
    }
    planBadge.textContent = planState; planBadge.style.background = planColor;
    motors.textContent = s.active_allowed ? "motors allowed" : "motors off";
    motors.style.background = s.active_allowed ? "#8a2b2b" : "var(--badge)";
    const r = String(s.reason || "");
    reason.textContent = r;
    reason.style.color = r.startsWith("refused") ? "var(--bad)" : "var(--text2)";
    warning.style.display = s.head_warning ? "" : "none";
    warning.textContent = s.head_warning || "";

    // robot
    for (const [b, on] of opButtons) enable(b, !!on(s));
    enable(damp, s.mode !== "DAMP");
    const range = s.speed_range;
    speedRow.style.display = range ? "flex" : "none";
    if (range) {
      speed.min = String(range[0]); speed.max = String(range[1]);
      if (Date.now() - speedSent > 1500 && typeof s.speed === "number") { speed.value = String(s.speed); }
      speedText.textContent = Number(speed.value).toFixed(2) + " m/s";
    }
    const g = s.goal_xy || s.route_goal;
    goalText.textContent = "goal " + (g ? "(" + fmt(g[0]) + ", " + fmt(g[1]) + ")" : "–") + (s.goal_xy ? " · set in 3D" : " · scene") +
      "   ·   3D panel → Publish pose (drag) sets the goal";

    // obstacles
    for (const [name, b] of srcButtons) {
      const on = s.obstacles === name;
      b.style.outline = on ? "2px solid #fff" : "none"; b.style.opacity = on ? "1" : "0.55";
    }
    const types = JSON.stringify(s.obstacle_types || []);
    if (types !== typesShown) {
      typesShown = types; const keep = type.value; type.replaceChildren();
      for (const [k, label] of s.obstacle_types || []) { const o = el("option", null, label); o.value = k; type.append(o); }
      if (keep) type.value = keep;
    }
    const scenes = JSON.stringify(s.scenes || []);
    if (scenes !== scenesShown) {
      scenesShown = scenes; preset.replaceChildren();
      for (const n of s.scenes || []) { const o = el("option", null, n); o.value = n; preset.append(o); }
      if (s.scene) preset.value = s.scene;
    }
    items = s.obstacle_items || [];
    selected = s.selected == null ? null : s.selected;
    const sel = items.find((i) => i.id === selected);
    if (selected !== lastSelected) {             // a new selection fills the editor (a click in 3D or the list)
      lastSelected = selected;
      if (sel) fill(sel);
    }
    // nothing clicked yet: 1.5 m ahead of the robot on the way to the goal, across the path
    if (x.value === "" && s.pelvis_xy && isFinite(s.pelvis_xy[0])) {
      const gg = s.goal_xy || s.route_goal || [s.pelvis_xy[0] + 1, s.pelvis_xy[1]];
      const h = Math.atan2(gg[1] - s.pelvis_xy[1], gg[0] - s.pelvis_xy[0]);
      x.value = (s.pelvis_xy[0] + 1.5 * Math.cos(h)).toFixed(2); y.value = (s.pelvis_xy[1] + 1.5 * Math.sin(h)).toFixed(2);
      yaw.value = deg(h).toFixed(0);
    }
    const cur = s.cursor ? s.cursor.join(",") : "";
    if (cur && cur !== lastCursor) { lastCursor = cur; x.value = s.cursor[0].toFixed(2); y.value = s.cursor[1].toFixed(2); }
    editTitle.textContent = sel ? "Selected #" + sel.id + " · " + sel.label : "New obstacle";
    editTitle.style.color = sel ? "var(--sel)" : "var(--fg)";
    editor.style.border = sel ? "1px solid var(--sel)" : "1px solid transparent";
    add.style.display = sel ? "none" : ""; apply.style.display = del.style.display = deselect.style.display = sel ? "" : "none";
    if (sel && sel.type === "box") type.disabled = true; else type.disabled = false;
    showList();

    // numbers
    numbers.textContent =
      "step " + fmt(s.step_ms, 1) + " ms · overruns " + (s.overruns ?? "–") + " · fields age " + fmt(s.fields_age_s, 1) + " s (solve " + fmt(s.field_solve_s) + " s)" +
      (p ? "\nplanner " + (p.plan_s != null ? (1e3 * p.plan_s).toFixed(0) : "–") + " ms · clearance " + (p.clear_m != null ? (100 * p.clear_m).toFixed(0) : "–") +
        " cm · plans " + (p.plans ?? "–") + " · dropped " + (p.drops ?? "–") + (p.sideways ? " · sideways" : "") : "") +
      (s.field_error ? "\nfield error: " + s.field_error : "");
  };

  // ------------------------------------------------------------------ data
  let lastRaw;
  context.subscribe([{ topic: T.status }]);
  context.watch("currentFrame");
  context.watch("topics");
  context.watch("colorScheme");
  setZ();
  context.onRender = (renderState, done) => {
    if (renderState.colorScheme) applyTheme(renderState.colorScheme);
    const t = (renderState.topics || []).find((x_) => x_.name === T.status);
    if (t && t.schemaName) { stringType = t.schemaName.includes("/msg/") ? "std_msgs/msg/String" : "std_msgs/String"; advertiseAll(stringType); }
    const frame = renderState.currentFrame || [];
    for (let i = frame.length - 1; i >= 0; i--) {
      if (frame[i].topic === T.status) {
        const raw = frame[i].message.data;
        if (raw !== lastRaw) {   // a DOM change lays out the page: only when the status changed
          lastRaw = raw;
          try { show(JSON.parse(raw)); } catch (e) { reason.textContent = "bad status: " + e; }
        }
        break;
      }
    }
    done();
  };
  return () => { root.replaceChildren(); };
}

module.exports.activate = function activate(extensionContext) {
  extensionContext.registerPanel({ name: "G1 demo", initPanel });
};

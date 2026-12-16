"use strict";
// G1 demo: the one control panel of the G1 whole-body viewer (Lichtblick, plain JavaScript, served with the app from
// zurba-extensions/ so nobody installs anything). Everything it shows comes from the executor's /g1_wb/status (JSON,
// 5 Hz); everything it does is a message to the executor, which may refuse it (the reason is shown at the top).
//
//   robot      shadow / idle / stand / balance / go / stop / reset / DAMP (/g1_wb/operator); only what the current
//              mode accepts is enabled
//   goal       the 3D panel's "Publish pose" (drag) -> /g1_wb/goal_pose
//   obstacles  source virtual / real / both (/g1_wb/obstacle_mode); typed obstacles by x, y, yaw (/g1_wb/obstacles,
//              JSON), every change applied at once: the 3D panel's "Select / move obstacle" (= publish point, one
//              click, /g1_wb/click_point) selects an obstacle, moves the selected one, or sets the cursor; "Place
//              obstacle" (= publish pose estimate, click + click for the direction, /g1_wb/obstacle_pose) places one of
//              the chosen type (on an obstacle: turns it); the tool buttons are patched in by run.sh (patch_bundle.py);
//              the list selects (highlighted in 3D) and removes; a preset scene loads at the robot (/g1_wb/scene)
//   ESDF       the height of the 3D slice (layout variable esdf_z, read by the esdf_slice user script)

const T = { operator: "/g1_wb/operator", mode: "/g1_wb/obstacle_mode", scene: "/g1_wb/scene", speed: "/g1_wb/speed",
            edit: "/g1_wb/obstacles", status: "/g1_wb/status" };
// The 3D panel's publish tools: advertised here too (same topic, same schema name as the 3D panel uses), because the
// 3D panel withdraws its own advertisement when it re-renders (Lichtblick: unadvertise in an effect cleanup) and its
// clicks were then dropped. Our advertisement keeps each topic open for as long as this panel lives.
const TOOLS = [["/g1_wb/click_point", "geometry_msgs/PointStamped"], ["/g1_wb/goal_pose", "geometry_msgs/PoseStamped"],
               ["/g1_wb/obstacle_pose", "geometry_msgs/PoseWithCovarianceStamped"]];
const f64 = (name) => ({ name, type: "float64", isArray: false, isComplex: false });
const sub = (name, type) => ({ name, type, isArray: false, isComplex: true });
const HEADER = [{ name: "stamp", type: "time", isArray: false, isComplex: false }, { name: "frame_id", type: "string", isArray: false, isComplex: false }];
const TOOL_TYPES = new Map(Object.entries({
  "std_msgs/Header": HEADER,
  "geometry_msgs/Point": [f64("x"), f64("y"), f64("z")],
  "geometry_msgs/Quaternion": [f64("x"), f64("y"), f64("z"), f64("w")],
  "geometry_msgs/Pose": [sub("position", "geometry_msgs/Point"), sub("orientation", "geometry_msgs/Quaternion")],
  "geometry_msgs/PointStamped": [sub("header", "std_msgs/Header"), sub("point", "geometry_msgs/Point")],
  "geometry_msgs/PoseStamped": [sub("header", "std_msgs/Header"), sub("pose", "geometry_msgs/Pose")],
  "geometry_msgs/PoseWithCovariance": [sub("pose", "geometry_msgs/Pose"),
    { name: "covariance", type: "float64", isArray: true, arrayLength: 36, isComplex: false }],
  "geometry_msgs/PoseWithCovarianceStamped": [sub("header", "std_msgs/Header"), sub("pose", "geometry_msgs/PoseWithCovariance")],
}).map(([k, definitions]) => [k, { name: k, definitions }]));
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

// small type icons (24x24 strokes) in the colours of the 3D boxes: hurdle amber, beam teal, wall slate, table brown
const AMBER = "#f59e0b", TEAL = "#0891b2", SLATE = "#64748b", BROWN = "#92400e";
const ICONS = {
  hurdle_10: [AMBER, ["M3 15h18v3H3z", "M6 18v3", "M18 18v3"]],
  hurdle_20: [AMBER, ["M3 11h18v3H3z", "M6 14v7", "M18 14v7"]],
  beam_116: [TEAL, ["M4 21V4", "M20 21V4", "M3 4h18v3H3z"]],
  beam_102: [TEAL, ["M4 21V7", "M20 21V7", "M3 7h18v3H3z"]],
  gate_047: [SLATE, ["M2 4h6v17H2z", "M16 4h6v17h-6z", "M10 12.5h4", "M10 12.5l1.5-1.5", "M14 12.5l-1.5 1.5"]],
  wall_2m: [SLATE, ["M2 6h20v14H2z", "M2 13h20", "M8 6v7", "M15 13v7"]],
  wall_1m: [SLATE, ["M7 6h10v14H7z", "M7 13h10", "M12 6v7"]],
  column: [SLATE, ["M8 3h8v18H8z"]],
  table: [BROWN, ["M2 8h20", "M2 8v2h20V8", "M5 10v10", "M19 10v10"]],
  box: [SLATE, ["M4 8l8-4 8 4v9l-8 4-8-4z", "M4 8l8 4 8-4", "M12 12v9"]],
};
const BOX_COLORS = { hurdle: AMBER, beam: TEAL, table_top: BROWN };
// an <svg> icon for an obstacle type (a scene box: coloured by the category its label starts with)
function typeIcon(type, label, size) {
  const [color0, paths] = ICONS[type] || ICONS.box;
  const color = type === "box" ? BOX_COLORS[String(label || "").split(" ")[0]] || SLATE : color0;
  const ns = "http://www.w3.org/2000/svg", svg = document.createElementNS(ns, "svg");
  for (const [k, v] of Object.entries({ viewBox: "0 0 24 24", width: size || 18, height: size || 18, fill: "none", stroke: color,
    "stroke-width": "2", "stroke-linecap": "round", "stroke-linejoin": "round" })) svg.setAttribute(k, String(v));
  svg.style.flex = "none";
  for (const d of paths) { const p = document.createElementNS(ns, "path"); p.setAttribute("d", d); svg.append(p); }
  return svg;
}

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
    if (!advertisedAs) for (const [t, schema] of TOOLS) context.advertise(t, schema, { datatypes: TOOL_TYPES });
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
  // status readouts, not buttons: caption + coloured dot + value, no fill, no rounded box
  const readout = (caption, big) => {
    const box = el("div", { display: "flex", flexDirection: "column", gap: "1px", paddingRight: "14px", marginRight: "6px",
      borderRight: "1px solid var(--line)", cursor: "default" });
    box.append(el("div", { fontSize: "10px", letterSpacing: "0.08em", textTransform: "uppercase", color: "var(--muted)" }, caption));
    const line = el("div", { display: "flex", alignItems: "center", gap: "6px" });
    const dot = el("span", { width: big ? "11px" : "9px", height: big ? "11px" : "9px", borderRadius: "50%", background: "var(--muted)",
      flex: "none" });
    const text = el("span", { fontSize: big ? "20px" : "14px", fontWeight: big ? "800" : "600", letterSpacing: big ? "0.03em" : "0" }, "–");
    line.append(dot, text); box.append(line);
    return { box, set: (value, color) => { text.textContent = value; text.style.color = color; dot.style.background = color; } };
  };
  const modeOut = readout("mode", true), planOut = readout("planner"), motorOut = readout("motors");
  motorOut.box.style.borderRight = "0";
  head.style.alignItems = "flex-end";
  head.append(modeOut.box, planOut.box, motorOut.box);
  const reason = el("div", { marginTop: "6px", minHeight: "18px", fontSize: "13px", color: "var(--text2)", wordBreak: "break-word" }, "waiting for /g1_wb/status …");
  const warning = el("div", { marginTop: "4px", color: "var(--warn)", fontSize: "12px", display: "none" });
  root.append(head, reason, warning);

  // robot
  const robot = section("Robot");
  const opRow = row();
  const opButtons = OPS.map(([cmd, label, color, tip, on]) => {
    const b = button(label, color, tip, () => send(T.operator, cmd)); opRow.append(b); return [b, on];
  });
  const damp = button("DAMP", "#d02020", "DAMP from any state (L2+B on the remote is faster)", () => send(T.operator, "damp:viewer DAMP button"),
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
  // restart: a new executor process, same arguments, the scene keeps its anchor (executor 'restart' op -> exit 75 -> the
  // container's entrypoint runs it again); only in IDLE / DAMP / SHADOW, and a second click within 3 s confirms
  const RESTART_LABEL = "Restart executor";
  let restartArm = 0, restartTimer = null;
  const restartBtn = button(RESTART_LABEL, "var(--btn)", "new executor process with the same arguments (IDLE / DAMP / SHADOW only); "
    + "the scene keeps its anchor; the status pauses for ~15 s", () => {
    clearTimeout(restartTimer);
    if (Date.now() - restartArm < 3000) {
      restartArm = 0; restartBtn.textContent = "Restarting …"; edit({ op: "restart" });
      restartTimer = setTimeout(() => { restartBtn.textContent = RESTART_LABEL; }, 20000);
      return;
    }
    restartArm = Date.now(); restartBtn.textContent = "Click again to restart";
    restartTimer = setTimeout(() => { restartArm = 0; restartBtn.textContent = RESTART_LABEL; }, 3000);
  });
  const sysRow = row(); sysRow.append(restartBtn);
  robot.append(opRow, speedRow, sysRow);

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
  const hint = el("div", { marginTop: "5px", fontSize: "12px", color: "var(--muted)", lineHeight: "1.45" });
  hint.textContent = "or in 3D: place · select / move (tools top right)";
  const actRow = row();
  actRow.style.marginTop = "6px";
  const add = button("Add", "#1f9d4a", "add this obstacle", () => {
    edit({ op: "add", type: type.value, x: Number(x.value), y: Number(y.value), yaw: rad(Number(yaw.value) || 0) });
  });
  const del = button("Delete", "#b03030", "remove the selected obstacle", () => { if (selected != null) edit({ op: "remove", id: selected }); });
  const deselect = button("New", "var(--btn)", "deselect: the editor adds a new obstacle", () => edit({ op: "select", id: null }));
  actRow.append(add, del, deselect);
  const typeRow = el("div", { display: "flex", alignItems: "center", gap: "8px" });
  const typeIconBox = el("div", { width: "22px", height: "22px", display: "flex", alignItems: "center", justifyContent: "center" });
  const showTypeIcon = (t, label) => typeIconBox.replaceChildren(typeIcon(t, label, 22));
  type.style.flex = "1"; type.style.width = "auto";
  typeRow.append(typeIconBox, type);
  type.addEventListener("change", () => showTypeIcon(type.value));
  editor.append(editTitle, typeRow, poseRow, hint, actRow);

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
  const ghostRow = row("8px");
  ghostRow.style.marginTop = "8px";
  let ghostOn = true, ghostSent = 0;
  const ghost = button("Plan ghost: on", "var(--btn)", "a see-through G1 playing the planner's 2 s plan (viewer only)", () => {
    ghostOn = !ghostOn; ghostSent = Date.now(); edit({ op: "ghost", on: ghostOn }); showGhost();
  });
  const showGhost = () => { ghost.textContent = "Plan ghost: " + (ghostOn ? "on" : "off"); ghost.style.opacity = ghostOn ? "1" : "0.55"; };
  ghostRow.append(ghost);
  esdf.append(zRow, legend, legendText, ghostRow, numbers);

  // ------------------------------------------------------------------ editor state
  let selected = null, items = [], lastCursor = "", lastSelected = undefined, lastSelText = "", typesShown = "", scenesShown = "";
  const fill = (it) => { type.value = it.type; x.value = it.x.toFixed(2); y.value = it.y.toFixed(2); yaw.value = deg(it.yaw).toFixed(0); };
  // every change of the selected obstacle is sent at once; with nothing selected the fields are the next Add, and the
  // type is also what a drag in 3D adds (the executor keeps it: status.obstacle_tool)
  // sent at once: the executor draws the obstacle there at once and coalesces what comes faster than its field solves
  function changed() {
    if (selected == null) return;
    const xv = Number(x.value), yv = Number(y.value);
    if (x.value === "" || y.value === "" || !isFinite(xv) || !isFinite(yv)) return;
    edit({ op: "update", id: selected, x: xv, y: yv, yaw: rad(Number(yaw.value) || 0) });
  }
  for (const i of [x, y, yaw]) i.addEventListener("change", changed);
  type.addEventListener("change", () => {
    if (selected != null) edit({ op: "update", id: selected, type: type.value });
    else edit({ op: "tool", type: type.value });
  });

  const showList = () => {
    list.replaceChildren();
    count.textContent = items.length ? items.length + " obstacle" + (items.length > 1 ? "s" : "") : "no obstacles";
    for (const it of items) {
      const on = it.id === selected;
      const r = el("div", { display: "flex", alignItems: "center", gap: "8px", padding: "4px 6px", borderRadius: "5px",
        cursor: "pointer", background: on ? "var(--selbg)" : "var(--card)", border: on ? "1px solid var(--sel)" : "1px solid transparent" });
      r.append(el("span", { fontWeight: "700", color: on ? "var(--sel)" : "var(--fg)", minWidth: "28px" }, "#" + it.id),
        typeIcon(it.type, it.label, 18),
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
    modeOut.set(s.mode || "?", MODE_COLORS[s.mode] || "var(--muted)");
    const p = s.plan;
    let planState = "no planner", planColor = "var(--muted)";
    if (p) {
      if (p.alive === false) { planState = "planner DOWN"; planColor = "#d02020"; }
      else if (p.error) { planState = "planner ERROR"; planColor = "#d02020"; }
      else if (p.ready === false) { planState = "planner starting"; planColor = "#5a5a66"; }
      else if (!p.active) { planState = "plan standby"; planColor = "#5a5a66"; }
      else if (p.valid) { planState = "PLAN"; planColor = "#1f9d4a"; }
      else { planState = "reactive"; planColor = "#c89a10"; }
    }
    planOut.set(planState, planColor);
    motorOut.set(s.active_allowed ? "allowed" : "off", s.active_allowed ? "#d02020" : "var(--muted)");
    const r = String(s.reason || "");
    reason.textContent = r;
    reason.style.color = r.startsWith("refused") ? "var(--bad)" : "var(--text2)";
    warning.style.display = s.head_warning ? "" : "none";
    warning.textContent = s.head_warning || "";

    // robot
    for (const [b, on] of opButtons) enable(b, !!on(s));
    enable(damp, s.mode !== "DAMP");
    enable(restartBtn, ["IDLE", "DAMP", "SHADOW"].includes(s.mode));
    const range = s.speed_range;
    speedRow.style.display = range ? "flex" : "none";
    if (range) {
      speed.min = String(range[0]); speed.max = String(range[1]);
      if (Date.now() - speedSent > 1500 && typeof s.speed === "number") { speed.value = String(s.speed); }
      speedText.textContent = Number(speed.value).toFixed(2) + " m/s";
    }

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
    const editing = [x, y, yaw, type].includes(document.activeElement);
    const selNow = sel ? JSON.stringify(sel) : "";
    if (selected !== lastSelected || (sel && selNow !== lastSelText && !editing)) {   // a new selection / a moved one fills the editor
      lastSelected = selected; lastSelText = selNow;
      if (sel) fill(sel);
    }
    if (!sel && s.obstacle_tool && !editing && type.value !== s.obstacle_tool) type.value = s.obstacle_tool;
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
    showTypeIcon(sel ? sel.type : type.value, sel ? sel.label : "");
    editTitle.style.color = sel ? "var(--sel)" : "var(--fg)";
    editor.style.border = sel ? "1px solid var(--sel)" : "1px solid transparent";
    add.style.display = sel ? "none" : ""; del.style.display = deselect.style.display = sel ? "" : "none";
    if (sel && sel.type === "box") type.disabled = true; else type.disabled = false;
    showList();

    // numbers
    if (typeof s.ghost === "boolean" && Date.now() - ghostSent > 1500 && s.ghost !== ghostOn) { ghostOn = s.ghost; showGhost(); }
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

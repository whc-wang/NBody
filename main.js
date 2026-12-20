'use strict';

// 顶层错误只在界面显示通用提示, 详细信息仅写入控制台, 不把内部路径/堆栈写入 DOM
window.addEventListener('error', e => {
  console.error('script error:', e.message, e.filename, e.lineno);
  const el = document.getElementById('nogl');
  if (el) {
    el.textContent = '脚本运行错误，请打开浏览器控制台查看详情。';
    el.style.display = 'flex';
  }
});

const MAX_BODIES = 8192;   // 与 wasm 侧 CAP 一致

/* ================= 基础 ================= */
const canvas = document.getElementById('c');
const gl = canvas.getContext('webgl2', { antialias: false, alpha: false });
if (!gl) {
  document.getElementById('nogl').style.display = 'flex';
  throw new Error('no webgl2');
}

const $ = id => document.getElementById(id);
const toastEl = $('toast');
let toastTimer = 0;
function toast(msg) {
  toastEl.textContent = msg;
  toastEl.style.display = 'block';
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (toastEl.style.display = 'none'), 1800);
}

/* ================= WebGL 工具 ================= */
function compile(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS))
    throw new Error(gl.getShaderInfoLog(s));
  return s;
}
function program(vs, fs) {
  const p = gl.createProgram();
  const vsh = compile(gl.VERTEX_SHADER, vs);
  const fsh = compile(gl.FRAGMENT_SHADER, fs);
  gl.attachShader(p, vsh);
  gl.attachShader(p, fsh);
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(p);
    gl.deleteProgram(p); gl.deleteShader(vsh); gl.deleteShader(fsh);
    throw new Error(log);
  }
  // 链接后 shader 对象可立即释放 (避免重复加载/上下文丢失前泄漏)
  gl.deleteShader(vsh);
  gl.deleteShader(fsh);
  return p;
}

/* 全屏四边形: 用 gl_VertexID 生成角点, 无需顶点缓冲 */
const VS_QUAD = `#version 300 es
out vec2 v_uv;
void main(){
  vec2 c = vec2((gl_VertexID==1||gl_VertexID==3)?1.0:-1.0,
                (gl_VertexID>=2)?1.0:-1.0);
  v_uv = c * 0.5 + 0.5;
  gl_Position = vec4(c, 0.0, 1.0);
}`;

// 拖尾衰减: 在着色器里直接对上一帧纹理做乘法+减法衰减 (无混合, 规避驱动混合路径)
const FS_FADE = `#version 300 es
precision mediump float;
uniform sampler2D u_prev;
uniform float u_mul;
uniform float u_decay;
in vec2 v_uv;
out vec4 o;
void main(){
  vec3 p = texture(u_prev, v_uv).rgb;
  p = max(p * u_mul - vec3(u_decay), vec3(0.0));
  o = vec4(p, 1.0);
}`;

// 拷贝到屏幕
const FS_COPY = `#version 300 es
precision mediump float;
uniform sampler2D u_tex;
in vec2 v_uv;
out vec4 o;
void main(){ o = vec4(texture(u_tex, v_uv).rgb, 1.0); }`;

/* 天体: 实例化渲染, 每实例 [x, y, radius, r, g, b] */
const VS_BODY = `#version 300 es
layout(location=0) in vec2 a_pos;
layout(location=1) in float a_rad;
layout(location=2) in vec3 a_col;
uniform vec2 u_scale;           // 世界坐标 -> 裁剪坐标
out vec2 v_uv;
out vec3 v_col;
void main(){
  vec2 c = vec2((gl_VertexID==1||gl_VertexID==3)?1.0:-1.0,
                (gl_VertexID>=2)?1.0:-1.0);
  vec2 w = a_pos + c * a_rad * 8.0;   // 四边形比核心大 8 倍以容纳辉光
  gl_Position = vec4(w * u_scale, 0.0, 1.0);
  v_uv = c;
  v_col = a_col;
}`;

const FS_BODY = `#version 300 es
precision highp float;
in vec2 v_uv;
in vec3 v_col;
out vec4 o;
void main(){
  float d = length(v_uv);                       // 0=中心, 1=四边形边缘
  float core = smoothstep(0.22, 0.05, d);       // 明亮核心
  float glow = exp(-d * 4.0) * (1.0 - d) * 0.55; // 柔和辉光, 边界处归零避免台阶
  o = vec4(v_col * (core * 1.3 + glow), 1.0);
}`;

const VS_LINE = `#version 300 es
layout(location=0) in vec2 a_pos;
uniform vec2 u_scale;
void main(){ gl_Position = vec4(a_pos * u_scale, 0.0, 1.0); }`;

const FS_LINE = `#version 300 es
precision mediump float;
uniform vec4 u_color;
out vec4 o;
void main(){ o = vec4(u_color.rgb * u_color.a, 1.0); }`;  // 预乘 alpha, 配合加法混合

const fadeProg = program(VS_QUAD, FS_FADE);
const bodyProg = program(VS_BODY, FS_BODY);
const lineProg = program(VS_LINE, FS_LINE);
const copyProg = program(VS_QUAD, FS_COPY);
const U = {
  prev: gl.getUniformLocation(fadeProg, 'u_prev'),
  mul: gl.getUniformLocation(fadeProg, 'u_mul'),
  decay: gl.getUniformLocation(fadeProg, 'u_decay'),
  bodyScale: gl.getUniformLocation(bodyProg, 'u_scale'),
  lineScale: gl.getUniformLocation(lineProg, 'u_scale'),
  lineColor: gl.getUniformLocation(lineProg, 'u_color'),
  tex: gl.getUniformLocation(copyProg, 'u_tex'),
};

/* ---- 拖尾 ping-pong 渲染目标 (自管理 FBO, 规避 preserveDrawingBuffer 驱动路径) ---- */
let texA = null, texB = null, fbA = null, fbB = null, texW = 0, texH = 0;
function ensureTargets(w, h) {
  if (texA && texW === w && texH === h) return;
  for (const t of [texA, texB]) if (t) gl.deleteTexture(t);
  for (const f of [fbA, fbB]) if (f) gl.deleteFramebuffer(f);
  texW = w; texH = h;
  const mk = () => {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    // resize 重建后清空, 避免未初始化内容形成脏画面
    gl.disable(gl.SCISSOR_TEST);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    return { tex, fb };
  };
  ({ tex: texA, fb: fbA } = mk());
  ({ tex: texB, fb: fbB } = mk());
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
}

const instData = new Float32Array(6 * MAX_BODIES);   // 每实例 [x, y, r, r, g, b]
const lineData = new Float32Array(2 * 8192);         // 线段顶点 [x1,y1,x2,y2,...]

const vaoBody = gl.createVertexArray();
gl.bindVertexArray(vaoBody);
const instBuf = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
gl.bufferData(gl.ARRAY_BUFFER, instData.byteLength, gl.DYNAMIC_DRAW);
gl.enableVertexAttribArray(0);
gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 24, 0);
gl.enableVertexAttribArray(1);
gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 24, 8);
gl.enableVertexAttribArray(2);
gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 24, 12);
gl.vertexAttribDivisor(0, 1);
gl.vertexAttribDivisor(1, 1);
gl.vertexAttribDivisor(2, 1);

const vaoLine = gl.createVertexArray();
gl.bindVertexArray(vaoLine);
const lineBuf = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf);
gl.bufferData(gl.ARRAY_BUFFER, lineData.length * 4, gl.DYNAMIC_DRAW);
gl.enableVertexAttribArray(0);
gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);

/* ================= WASM 物理引擎 ================= */
let W = null;          // wasm 导出
let px, py, ms, pb;    // 内存视图
async function fetchVerifiedWasm() {
  const res = await fetch('wasm/nbody.wasm', { credentials: 'same-origin', cache: 'no-store' });
  if (!res.ok) throw new Error(`wasm HTTP ${res.status}`);
  const buf = await res.arrayBuffer();
  // SHA-384 完整性清单由 build.sh 同步生成 wasm/nbody.wasm.sha384; 公网部署可另由 HTTPS/响应头固定
  const hr = await fetch('wasm/nbody.wasm.sha384', { credentials: 'same-origin', cache: 'no-store' });
  if (!hr.ok) throw new Error(`sha384 manifest HTTP ${hr.status}`);
  const expected = (await hr.text()).trim().toLowerCase();
  if (!/^[0-9a-f]{96}$/.test(expected)) throw new Error('bad sha384 manifest');
  if (!globalThis.crypto || !crypto.subtle) throw new Error('SubtleCrypto unavailable (use localhost/HTTPS)');
  const digest = await crypto.subtle.digest('SHA-384', buf);
  const got = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('');
  if (got !== expected) throw new Error('wasm SHA-384 mismatch');
  return buf;
}
async function loadWasm() {
  const buf = await fetchVerifiedWasm();
  const { instance } = await WebAssembly.instantiate(buf, {});
  const e = instance.exports;
  const mem = e.memory.buffer;
  W = e;
  px = new Float32Array(mem, e.px_ptr(), MAX_BODIES);
  py = new Float32Array(mem, e.py_ptr(), MAX_BODIES);
  ms = new Float32Array(mem, e.ms_ptr(), MAX_BODIES);
  pb = new Float32Array(mem, e.pb_ptr(), 480 * 2);
}

/* ================= 状态与控件 ================= */
const S = {
  paused: false,
  G: 0.01,
  timeScale: 1.0,
  fade: 0.12,
  eps: 0.03,   // 引力软化因子 (星云场景用更大的值模拟"气压")
  bound: 30,   // 天体删除边界 (星云场景收紧以保持树紧凑)
  zoom: 1.0,   // 视野缩放 (1 = 世界高度 2 单位铺满屏幕高)
  aspect: 1,
};
const VSCALE = 2.0;          // 拖动 1 个世界单位 → 初速度 2.0
const MASS_MIN = 2, MASS_MAX = 2000;

function sliderToMass(t) {   // t: 0..100 对数映射 2..2000
  return MASS_MIN * Math.pow(10, (t / 100) * Math.log10(MASS_MAX / MASS_MIN));
}
function massToSlider(m) {
  return (Math.log10(m / MASS_MIN) / Math.log10(MASS_MAX / MASS_MIN)) * 100;
}
function sliderToG(t) {      // 0.001..0.1 对数
  return Math.pow(10, -3 + (t / 100) * 3);
}
const ZOOM_MIN = 0.01, ZOOM_MAX = 500;
function sliderToZoom(t) {   // 0.15..25 对数
  return ZOOM_MIN * Math.pow(ZOOM_MAX / ZOOM_MIN, t / 100);
}
function zoomToSlider(z) {
  return Math.log(z / ZOOM_MIN) / Math.log(ZOOM_MAX / ZOOM_MIN) * 100;
}
function setZoom(z) {
  S.zoom = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, z));
  $('zoom').value = zoomToSlider(S.zoom);
  syncUI();
}
function gToSlider(g) {
  return ((Math.log10(g) + 3) / 3) * 100;
}

function fmtMass(m) { return m >= 100 ? Math.round(m) : m.toFixed(1); }

function syncUI() {
  $('massV').textContent = fmtMass(sliderToMass(+$('mass').value));
  $('gV').textContent = S.G.toPrecision(2);
  $('tsV').textContent = S.timeScale.toFixed(2) + '×';
  $('trV').textContent = S.fade.toFixed(2);
  $('zoomV').textContent = (S.zoom >= 100 ? Math.round(S.zoom) : S.zoom.toFixed(2)) + '×';
}
$('mass').addEventListener('input', syncUI);
$('g').addEventListener('input', () => { S.G = sliderToG(+$('g').value); syncUI(); });
$('ts').addEventListener('input', () => { S.timeScale = +$('ts').value / 100; syncUI(); });
$('tr').addEventListener('input', () => { S.fade = +$('tr').value / 100; syncUI(); });
$('zoom').addEventListener('input', () => { S.zoom = sliderToZoom(+$('zoom').value); syncUI(); });

// 滚轮缩放
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  setZoom(S.zoom * Math.exp(-e.deltaY * 0.0015));
}, { passive: false });

document.querySelectorAll('[data-mass]').forEach(b =>
  b.addEventListener('click', () => {
    $('mass').value = massToSlider(+b.dataset.mass);
    syncUI();
  }));

$('pause').addEventListener('click', () => {
  S.paused = !S.paused;
  $('pause').textContent = S.paused ? '继续' : '暂停';
});
$('clear').addEventListener('click', () => W.clear_bodies());
$('zm').addEventListener('click', () => { W.zero_momentum(); toast('已清除总动量（系统不再整体漂移）'); });

/* ================= 预设场景 ================= */
function presetBinary() {
  S.eps = 0.03;
  S.bound = 30;
  W.clear_bodies();
  const m = 150, d = 0.8;
  const v = Math.sqrt(S.G * m / (2 * d));
  W.add_body(d / 2, 0, 0, v, m);
  W.add_body(-d / 2, 0, 0, -v, m);
}
function presetFig8() {      // Chenciner–Montgomery 八字解, 缩放到画面内
  S.eps = 0.008;             // 八字解对软化敏感, 用小 eps 保持精密周期轨道
  S.bound = 30;
  W.clear_bodies();
  const m = 1 / S.G;         // 保证 G*m = 1, 与标准解一致
  const s = 0.30, k = 1 / Math.sqrt(s);
  const P = 0.97000436, Q = 0.24308753;
  const v1x = 0.4662036850, v1y = 0.4323657300;
  const v3x = -0.9324073700, v3y = -0.8647314600;
  W.add_body(P * s, -Q * s, v1x * k, v1y * k, m);
  W.add_body(-P * s, Q * s, v1x * k, v1y * k, m);
  W.add_body(0, 0, v3x * k, v3y * k, m);
}
function presetNebula() {    // 星云: 数千个轻粒子组成的旋转盘 (Barnes-Hut 加速, 气体行为不合并)
  S.eps = 0.06;              // 大软化 = "气压", 防止穿透弹射
  S.bound = 8;               // 收紧边界, 保持包围盒紧凑
  W.clear_bodies();
  const n = 6000;
  const MTOT = 280;          // 总质量恒定 → 单粒子质量 ∝ 1/N (真正的分子气体状态)
  const items = [];
  let raw = 0;
  for (let i = 0; i < n; i++) {
    const a = Math.random() * Math.PI * 2;
    const r = 0.25 + 0.65 * Math.pow(Math.random(), 0.9);
    const m = 0.4 + 1.6 * Math.pow(Math.random(), 2);
    raw += m;
    items.push({ r, a, m, x: r * Math.cos(a), y: r * Math.sin(a) });
  }
  const k = MTOT / raw;      // 归一化总质量
  // 平滑后的 enclosed mass → 圆轨道速度 (相邻半径速度连续, 避免初始偏心交叉)
  const sorted = [...items].sort((p, q) => p.r - q.r);
  const stair = [];
  let cum = 0;
  for (const p of sorted) { stair.push(cum + p.m / 2); cum += p.m; }
  const SW = 5;
  const mencOf = new Map();
  sorted.forEach((p, i) => {
    let s = 0, c = 0;
    for (let k = Math.max(0, i - SW); k <= Math.min(n - 1, i + SW); k++) { s += stair[k]; c++; }
    mencOf.set(p, s / c);
  });
  for (const p of items) {
    const v = Math.sqrt(S.G * mencOf.get(p) * k / p.r);   // Menc 乘以质量缩放系数 k
    const jit = 1 + (Math.random() - 0.5) * 0.08;
    W.add_body(p.x, p.y, (-p.y / p.r) * v * jit, (p.x / p.r) * v * jit, p.m * k);
  }
  W.zero_momentum();
}
function presetCluster() {   // 旋转星团 (平坦旋转曲线, 类星系盘)
  S.eps = 0.05;
  S.bound = 30;
  W.clear_bodies();
  const n = 50;
  let mtot = 0;
  const items = [];
  for (let i = 0; i < n; i++) {
    const a = Math.random() * Math.PI * 2;
    const r = 0.2 + 0.7 * Math.pow(Math.random(), 0.7);
    const m = 2 + 18 * Math.pow(Math.random(), 2);
    mtot += m;
    items.push([r * Math.cos(a), r * Math.sin(a), m]);
  }
  const rmax = 0.9;
  for (const [x, y, m] of items) {
    const r = Math.hypot(x, y) || 0.01;
    // Menc ∝ r → 平坦旋转曲线, 中心速度不过大, 避免冷坍缩
    const menc = mtot * Math.min(1, r / rmax) * 0.9;
    const v = Math.sqrt(S.G * menc / r);
    const jit = 0.92 + Math.random() * 0.16;
    W.add_body(x, y, (-y / r) * v * jit, (x / r) * v * jit, m);
  }
  W.zero_momentum();
}
$('pBin').addEventListener('click', presetBinary);
$('pFig8').addEventListener('click', () => { presetFig8(); toast('八字三体：著名的周期解'); });
$('pClu').addEventListener('click', presetCluster);
$('pNeb').addEventListener('click', () => { presetNebula(); toast('星云：' + 6000 + ' 粒子 · Barnes-Hut 加速'); });

/* ================= 指针交互: 按下定位, 拖动瞄准, 松开发射 ================= */
let drag = null;
let previewCount = 0;
const tip = $('tip');

function toWorld(e) {
  const r = canvas.getBoundingClientRect();
  return {
    x: ((e.clientX - r.left) / r.width * 2 - 1) * S.aspect / S.zoom,
    y: (1 - (e.clientY - r.top) / r.height * 2) / S.zoom,
  };
}
function curMass() { return sliderToMass(+$('mass').value); }

// 星云团: 在圆内随机撒轻粒子 (质量 <2, 气体行为), 绕团心缓慢旋转
function spawnCloud(d) {
  const R = Math.max(d.r, 0.05);
  const N = Math.min(2000, Math.max(15, Math.round(Math.PI * R * R * 350)));
  let added = 0;
  for (let i = 0; i < N; i++) {
    const a = Math.random() * Math.PI * 2;
    const r = R * Math.sqrt(Math.random());   // 面积均匀分布
    const m = 0.3 + 0.9 * Math.random();
    const vt = 0.35 * r * (1 + (Math.random() - 0.5) * 0.5);
    if (W.add_body(d.cx + r * Math.cos(a), d.cy + r * Math.sin(a),
        -Math.sin(a) * vt, Math.cos(a) * vt, m) < 0) break;
    added++;
  }
  if (added < N) toast('已达天体数上限，仅添加 ' + added + ' 个粒子');
}

canvas.addEventListener('pointerdown', e => {
  const w = toWorld(e);
  if (e.button === 2 || e.shiftKey) {
    drag = { mode: 'cloud', cx: w.x, cy: w.y, r: 0, pointerId: e.pointerId };     // 右键/Shift = 星云团
  } else if (e.button === 0) {
    drag = { mode: 'aim', x0: w.x, y0: w.y, x1: w.x, y1: w.y, pointerId: e.pointerId };
  } else return;
  try { canvas.setPointerCapture(e.pointerId); } catch (_) { /* 合成事件等无活动指针时忽略 */ }
});
// 预览是 CPU 全遍历 (480 步×N), 不能每个 pointermove 都同步跑; 30ms 节流
let previewTimer = 0;
function scheduleAimPreview() {
  if (previewTimer) return;
  previewTimer = setTimeout(() => {
    previewTimer = 0;
    if (!drag || drag.mode !== 'aim') return;
    const vx = (drag.x1 - drag.x0) * VSCALE;
    const vy = (drag.y1 - drag.y0) * VSCALE;
    previewCount = W.preview(drag.x0, drag.y0, vx, vy, curMass(), 1 / 60, 480, S.G, S.eps);
  }, 30);
}
canvas.addEventListener('pointermove', e => {
  if (!drag || (drag.pointerId !== undefined && e.pointerId !== drag.pointerId)) return;
  const w = toWorld(e);
  tip.style.display = 'block';
  tip.style.left = e.clientX + 'px';
  tip.style.top = e.clientY + 'px';
  if (drag.mode === 'aim') {
    drag.x1 = w.x; drag.y1 = w.y;
    const vx = (drag.x1 - drag.x0) * VSCALE;
    const vy = (drag.y1 - drag.y0) * VSCALE;
    scheduleAimPreview();
    tip.textContent = `初速度 ${Math.hypot(vx, vy).toFixed(2)}　质量 ${fmtMass(curMass())}`;
  } else {
    drag.r = Math.hypot(w.x - drag.cx, w.y - drag.cy);
    previewCount = 0;
    const R = Math.max(drag.r, 0.05);
    const N = Math.min(2000, Math.max(15, Math.round(Math.PI * R * R * 350)));
    tip.textContent = `星云半径 ${R.toFixed(2)}　≈${N} 粒子`;
  }
});
canvas.addEventListener('pointerup', e => {
  if (!drag || (drag.pointerId !== undefined && e.pointerId !== drag.pointerId)) return;
  if (previewTimer) { clearTimeout(previewTimer); previewTimer = 0; }
  if (drag.mode === 'aim') {
    const vx = (drag.x1 - drag.x0) * VSCALE;
    const vy = (drag.y1 - drag.y0) * VSCALE;
    if (W.add_body(drag.x0, drag.y0, vx, vy, curMass()) < 0)
      toast('已达天体数上限 (' + MAX_BODIES + ')');
    previewCount = 0;
  } else {
    spawnCloud(drag);
  }
  drag = null;
  tip.style.display = 'none';
});
canvas.addEventListener('pointercancel', e => {
  if (drag && drag.pointerId !== undefined && e.pointerId !== drag.pointerId) return;
  if (previewTimer) { clearTimeout(previewTimer); previewTimer = 0; }
  drag = null; previewCount = 0; tip.style.display = 'none';
});
canvas.addEventListener('contextmenu', e => e.preventDefault());
// 上下文丢失/恢复: 防止静默挂死, 恢复后重建 GL 资源
canvas.addEventListener('webglcontextlost', e => {
  e.preventDefault();
  S.paused = true;
  toast('WebGL 上下文丢失，正在等待恢复…');
});
canvas.addEventListener('webglcontextrestored', () => { location.reload(); });

/* ================= 渲染 ================= */

function radiusOf(m) { return Math.max(0.0032 * Math.cbrt(m), 0.006); }

function colorOf(m) {
  // 质量 → 颜色: 青蓝(轻) → 暖白(中) → 橙(重) → 红(超重)
  const t = Math.min(1, Math.max(0, (Math.log2(m) - 1.5) / 9));
  let r, g, b;
  if (t < 0.35) {
    const k = t / 0.35;
    r = 0.15 + k * 0.85; g = 0.75 + k * 0.20; b = 1.0 - k * 0.15;
  } else if (t < 0.7) {
    const k = (t - 0.35) / 0.35;
    r = 1.0; g = 0.95 - k * 0.50; b = 0.85 - k * 0.70;
  } else {
    const k = (t - 0.7) / 0.3;
    r = 1.0; g = 0.45 - k * 0.25; b = 0.15 - k * 0.05;
  }
  return [r, g, b];
}

function buildInstances() {
  const n = W.count();
  // 渲染半径按屏幕空间钳制: 核心在屏幕上始终约 2~25px (任意缩放下可见且不爆炸)
  const pxPerWorld = (canvas.height / 2) * S.zoom;
  const rMin = 2 / (1.6 * pxPerWorld);
  const rMax = 25 / (1.6 * pxPerWorld);
  for (let i = 0; i < n; i++) {
    const o = i * 6, m = ms[i];
    instData[o] = px[i];
    instData[o + 1] = py[i];
    instData[o + 2] = Math.min(rMax, Math.max(rMin, radiusOf(m)));
    const c = colorOf(m);
    instData[o + 3] = c[0];
    instData[o + 4] = c[1];
    instData[o + 5] = c[2];
  }
  return n;
}

function pushSeg(arr, k, x1, y1, x2, y2) {
  arr[k] = x1; arr[k + 1] = y1; arr[k + 2] = x2; arr[k + 3] = y2;
  return k + 4;
}

function buildAimLines() {
  let k = 0;
  // 预览轨迹 (虚线): 相邻点隔一段画一段
  for (let i = 0; i + 1 < previewCount && k + 4 <= lineData.length; i += 4) {
    k = pushSeg(lineData, k, pb[2 * i], pb[2 * i + 1], pb[2 * (i + 1)], pb[2 * (i + 1) + 1]);
  }
  const nSegTraj = k / 4;
  if (drag && drag.mode === 'cloud') {
    // 星云团预览: 圆周 + 中心十字
    const seg = 48, rr = Math.max(drag.r, 0.02);
    for (let i = 0; i < seg; i++) {
      const a1 = (i / seg) * Math.PI * 2, a2 = ((i + 1) / seg) * Math.PI * 2;
      k = pushSeg(lineData, k, drag.cx + Math.cos(a1) * rr, drag.cy + Math.sin(a1) * rr,
        drag.cx + Math.cos(a2) * rr, drag.cy + Math.sin(a2) * rr);
    }
    k = pushSeg(lineData, k, drag.cx - 0.03, drag.cy, drag.cx + 0.03, drag.cy);
    k = pushSeg(lineData, k, drag.cx, drag.cy - 0.03, drag.cx, drag.cy + 0.03);
  } else if (drag) {
    const { x0, y0, x1, y1 } = drag;
    // 瞄准箭头
    k = pushSeg(lineData, k, x0, y0, x1, y1);
    const dx = x1 - x0, dy = y1 - y0;
    const len = Math.hypot(dx, dy) || 1;
    const ux = dx / len, uy = dy / len;   // 单位方向
    const px_ = -uy, py_ = ux;
    const hs = Math.min(0.035, len * 0.25);
    k = pushSeg(lineData, k, x1, y1, x1 - (ux + px_) * hs * 2, y1 - (uy + py_) * hs * 2);
    k = pushSeg(lineData, k, x1, y1, x1 - (ux - px_) * hs * 2, y1 - (uy - py_) * hs * 2);
    // 发射点准星: 圆周 24 段近似
    const rr = radiusOf(curMass()) * 2.2;
    const seg = 24;
    for (let i = 0; i < seg; i++) {
      const a1 = (i / seg) * Math.PI * 2, a2 = ((i + 1) / seg) * Math.PI * 2;
      k = pushSeg(lineData, k, x0 + Math.cos(a1) * rr, y0 + Math.sin(a1) * rr,
        x0 + Math.cos(a2) * rr, y0 + Math.sin(a2) * rr);
    }
  }
  return { segTraj: nSegTraj, segTotal: k / 4 };
}

function resize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
  const w = Math.floor(innerWidth * dpr);
  const h = Math.floor(innerHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  S.aspect = w / h;
  gl.viewport(0, 0, w, h);
}

let lastT = performance.now();
let fps = 60;
let statTick = 0;

function frame(now) {
  const rawDt = Math.min((now - lastT) / 1000, 1 / 30);
  lastT = now;
  fps += (1 / Math.max(rawDt, 1e-4) - fps) * 0.05;
  resize();

  // 物理: 固定子步长的辛积分 (大量粒子时限制子步数保证帧率)
  if (!S.paused) {
    const n0 = W.count();
    const total = rawDt * S.timeScale;
    const rate = n0 > 1500 ? 120 : 240;   // 大量粒子时降低子步率保帧率
    const sub = Math.min(n0 > 1500 ? 4 : 32, Math.max(1, Math.round(total * rate)));
    const dt = total / sub;
    for (let s = 0; s < sub; s++) W.step(dt, S.G, S.eps);
    W.remove_outside(S.bound);   // 不再用缩放联动放大边界 (会把星云 bound=8 变成 25 悄悄删粒子)
  }

  // ---- 绘制 (ping-pong FBO) ----
  gl.disable(gl.DEPTH_TEST);
  ensureTargets(canvas.width, canvas.height);

  // 1) 拖尾衰减: 上一帧纹理 * mul - 常量 → 当前 FBO (无混合)
  gl.disable(gl.BLEND);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbA);
  gl.useProgram(fadeProg);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, texB);
  gl.uniform1i(U.prev, 0);
  gl.uniform1f(U.mul, 1 - S.fade);
  gl.uniform1f(U.decay, 1.0 / 255);
  gl.bindVertexArray(null);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

  // 2) 天体 (加法混合进 FBO)
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE);
  const n = buildInstances();
  gl.useProgram(bodyProg);
  gl.uniform2f(U.bodyScale, S.zoom / S.aspect, S.zoom);
  gl.bindVertexArray(vaoBody);
  gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
  gl.bufferSubData(gl.ARRAY_BUFFER, 0, instData.subarray(0, 6 * n));
  if (n > 0) gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, n);

  // 3) 瞄准线与预览轨迹
  const { segTraj, segTotal } = buildAimLines();
  if (segTotal > 0) {
    gl.useProgram(lineProg);
    gl.uniform2f(U.lineScale, S.zoom / S.aspect, S.zoom);
    gl.bindVertexArray(vaoLine);
    gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, lineData.subarray(0, segTotal * 4));
    if (segTraj > 0) {
      gl.uniform4f(U.lineColor, 0.4, 0.9, 1.0, 0.55);
      gl.drawArrays(gl.LINES, 0, segTraj * 2);
    }
    if (segTotal > segTraj) {
      gl.uniform4f(U.lineColor, 1.0, 1.0, 1.0, 0.85);
      gl.drawArrays(gl.LINES, segTraj * 2, (segTotal - segTraj) * 2);
    }
  }

  // 4) 拷贝到屏幕
  gl.disable(gl.BLEND);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.useProgram(copyProg);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, texA);
  gl.uniform1i(U.tex, 0);
  gl.bindVertexArray(null);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

  // 交换 ping-pong
  [texA, texB] = [texB, texA];
  [fbA, fbB] = [fbB, fbA];

  // 统计
  if (++statTick >= 20) {
    statTick = 0;
    $('stats').textContent = `天体 ${n} ／ FPS ${Math.round(fps)} ／ G=${S.G.toPrecision(2)}`;
  }
  requestAnimationFrame(frame);
}

/* ================= 启动 ================= */
// 不再把内部引擎/状态挂到 window.__dbg, 避免同源 XSS 直接操纵引擎
loadWasm().then(() => {
  syncUI();
  presetBinary();
  requestAnimationFrame(frame);
}).catch(err => {
  console.error('wasm load failed:', err);
  document.getElementById('nogl').textContent = '加载失败，请确认 wasm/nbody.wasm 已构建并由本地 HTTP 服务提供。';
  document.getElementById('nogl').style.display = 'flex';
});

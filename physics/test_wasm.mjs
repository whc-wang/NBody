// WASM 冒烟测试 (Node): 构建 wasm/nbody.wasm 后运行 node physics/test_wasm.mjs
import fs from 'node:fs';
const instance = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(new URL('../wasm/nbody.wasm', import.meta.url))), {});
const e = instance.exports;
const f32 = (ptr, n) => new Float32Array(e.memory.buffer, ptr, n);
function fail(msg) { console.error('FAIL:', msg); process.exit(1); }
e.clear_bodies();
// 100 个挤在同一象限/重复位置点: 触发 BH 分裂与重合叶链路径
for (let i = 0; i < 100; i++)
  e.add_body(0.1 + (i % 4) * 0.001, 0.1 + ((i >> 2) % 4) * 0.001, 0, 0, 1.0);
if (e.count() !== 100) fail('count after add');
const msBefore = Array.from(f32(e.ms_ptr(), 100));
if (Math.abs(msBefore.reduce((a, b) => a + b, 0) - 100) > 1e-3) fail('initial mass');
// preview 新签名: (x0,y0,vx0,vy0,m,dt,steps,g,eps) — 注意参数顺序, 真实走 10 步积分
const np = e.preview(0, 0, 0.1, 0, 0, 1 / 60, 10, 0.01, 0.06);
if (np !== 11) fail('preview points=' + np);
// 负/微小质量不得被静默钳制 (与 Qt 行为对齐)
e.clear_bodies(); e.add_body(0, 0, 0, 0, 0.001);
if (Math.abs(f32(e.ms_ptr(), 1)[0] - 0.001) > 1e-6) fail('add_body mass clamp');
e.clear_bodies();
// 100 体步进: 质量守恒/无 NaN
for (let i = 0; i < 100; i++) e.add_body(0.1 + (i % 10) * 0.005, 0.1 + ((i / 10) | 0) * 0.005, 0, 0, 1.0);
e.step(1 / 60, 0.01, 0.06);
const msAfter = Array.from(f32(e.ms_ptr(), e.count()));
const px = f32(e.px_ptr(), 100), py = f32(e.py_ptr(), 100);
for (let i = 0; i < 100; i++) if (!Number.isFinite(px[i]) || !Number.isFinite(py[i])) fail('NaN after step');
if (Math.abs(msAfter.reduce((a, b) => a + b, 0) - 100) > 1e-3) fail('mass after step');
console.log('test_wasm: PASS (preview pts=' + np + ', N=' + e.count() + ', mass=' + msAfter.reduce((a, b) => a + b, 0) + ')');

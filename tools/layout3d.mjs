// Precompute a 3D force layout for every step -> viz/layout3d.js (Int16 base64, per-step order = data.js order)
import fs from 'fs'; import vm from 'vm';
import { forceSimulation, forceLink, forceManyBody, forceX, forceY, forceZ } from 'd3-force-3d';
const V = process.argv[2];
const ctx = {}; vm.createContext(ctx);
vm.runInContext(fs.readFileSync(V + '/data.js', 'utf8').replace('const DATA=', 'DATA='), ctx);
const out = {};
for (let t = 1; t <= 49; t++) {
  const d = ctx.DATA[t], n = d.id.length, t0 = Date.now();
  const nodes = Array.from({ length: n }, (_, i) => ({ i })), links = [];
  for (let k = 0; k < d.e.length; k += 2) links.push({ source: d.e[k], target: d.e[k + 1] });
  const sim = forceSimulation(nodes, 3)
    .force('link', forceLink(links).distance(8).strength(0.7))
    .force('charge', forceManyBody().strength(-9).distanceMax(160).theta(1.2))
    .force('x', forceX().strength(0.03)).force('y', forceY().strength(0.03)).force('z', forceZ().strength(0.03))
    .alphaDecay(0.028).stop();
  for (let i = 0; i < 220; i++) sim.tick();
  const r = nodes.map(p => Math.hypot(p.x, p.y, p.z)).sort((a, b) => a - b)[Math.floor(n * 0.98)] || 1;
  const a = new Int16Array(n * 3);
  nodes.forEach((p, i) => ['x', 'y', 'z'].forEach((c, j) => { a[i * 3 + j] = Math.max(-32000, Math.min(32000, p[c] / r * 10000)); }));
  out[t] = { r: Math.round(r), b: Buffer.from(a.buffer).toString('base64') };
  console.log(t, n, 'nodes', Math.round(r), 'radius', Date.now() - t0, 'ms');
}
fs.writeFileSync(V + '/layout3d.js', 'const LAYOUT=' + JSON.stringify(out) + ';'); console.log('DONE');

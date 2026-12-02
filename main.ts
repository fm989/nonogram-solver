// Nonogram solver: exact DP line solving, propagation to a fixed point,
// probing, and depth-first search over line completions / single cells.
// Deterministic: every budget counts work, never the clock; no randomness,
// no environment reads, no network. One run answers every puzzle in
// /input/<id>/puzzle.txt and writes /output/<id>/solution.txt.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2; // unknown, filled, empty
const MAXL = 128;

// Scratch, reused: calls never nest, so sharing is safe.
const fwd = new Uint8Array((MAXL + 1) * (MAXL + 1));
const bwd = new Uint8Array((MAXL + 1) * (MAXL + 1));
const cnt = new Int32Array((MAXL + 1) * (MAXL + 1));
const eP = new Int32Array(MAXL + 1);
const fP = new Int32Array(MAXL + 1);
const ln = new Int8Array(MAXL);
const canF = new Uint8Array(MAXL);
const canE = new Uint8Array(MAXL);
const dif = new Int32Array(MAXL + 1);

function prefix(a) {
  const L = a.length;
  eP[0] = 0; fP[0] = 0;
  for (let i = 0; i < L; i++) {
    eP[i + 1] = eP[i] + (a[i] === E ? 1 : 0);
    fP[i + 1] = fP[i] + (a[i] === F ? 1 : 0);
  }
}
const noE = (a, b) => eP[b] - eP[a] === 0;
const noF = (a, b) => fP[b] - fP[a] === 0;

// Forward/backward placement feasibility for line a against clue.
// fwd[j][i]: first j blocks fit in [0,i); bwd[j][i]: blocks j.. fit in [i,L).
// Returns false when no placement fits.
function dp(a, clue) {
  const L = a.length, k = clue.length, S = L + 1;
  prefix(a);
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], b = j * S;
    fwd[b] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (fwd[b + i - 1] && a[i - 1] !== F) ok = 1;
      else {
        const s = i - len;
        if (s >= 0 && noE(s, i)) {
          if (j === 1) ok = fwd[s];
          else if (s >= 1 && a[s - 1] !== F && fwd[(j - 1) * S + s - 1]) ok = 1;
        }
      }
      fwd[b + i] = ok;
    }
  }
  if (!fwd[k * S + L]) return false;
  for (let j = 0; j <= k; j++) bwd[j * S + L] = j === k ? 1 : 0;
  for (let i = 0; i <= L; i++) bwd[k * S + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], b = j * S;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (bwd[b + i + 1] && a[i] !== F) ok = 1;
      else {
        const e = i + len;
        if (e <= L && noE(i, e)) {
          if (j === k - 1) ok = bwd[k * S + e];
          else if (e < L && a[e] !== F && bwd[(j + 1) * S + e + 1]) ok = 1;
        }
      }
      bwd[b + i] = ok;
    }
  }
  return true;
}

// Whether block j may start at s (needs dp() first).
function placeOk(a, clue, j, s) {
  const L = a.length, k = clue.length, S = L + 1, len = clue[j], e = s + len;
  if (!noE(s, e)) return false;
  let pre, suf;
  if (j === 0) pre = noF(0, s);
  else pre = s >= 1 && a[s - 1] !== F && fwd[j * S + s - 1] === 1;
  if (!pre) return false;
  if (j === k - 1) suf = noF(e, L);
  else suf = e < L && a[e] !== F && bwd[(j + 1) * S + e + 1] === 1;
  return suf;
}

// Solve one line exactly; writes forced cells into a. -1/0/1.
function solveLine(a, clue) {
  const L = a.length, k = clue.length, S = L + 1;
  if (!dp(a, clue)) return -1;
  canF.fill(0, 0, L);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    dif.fill(0, 0, L + 1);
    for (let s = 0; s + len <= L; s++) {
      if (!placeOk(a, clue, j, s)) continue;
      dif[s]++; dif[s + len]--;
    }
    let run = 0;
    for (let i = 0; i < L; i++) { run += dif[i]; if (run > 0) canF[i] = 1; }
  }
  canE.fill(0, 0, L);
  for (let i = 0; i < L; i++) {
    if (a[i] === F) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * S + i] && bwd[j * S + i + 1]) { canE[i] = 1; break; }
    }
  }
  let ch = 0;
  for (let i = 0; i < L; i++) {
    if (a[i] !== U) continue;
    if (canF[i] && !canE[i]) { a[i] = F; ch = 1; }
    else if (canE[i] && !canF[i]) { a[i] = E; ch = 1; }
    else if (!canF[i] && !canE[i]) return -1;
  }
  return ch;
}

// Number of completions of a line, capped at cap (exact below cap).
function countComp(a, clue, cap) {
  const L = a.length, k = clue.length, S = L + 1;
  prefix(a);
  for (let i = 0; i <= L; i++) cnt[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], b = j * S, p = (j - 1) * S;
    cnt[b] = 0;
    for (let i = 1; i <= L; i++) {
      let v = a[i - 1] !== F ? cnt[b + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noE(s, i)) {
        if (j === 1) v += cnt[s];
        else if (s >= 1 && a[s - 1] !== F) v += cnt[p + s - 1];
      }
      cnt[b + i] = v > cap ? cap : v;
    }
  }
  return cnt[k * S + L];
}

// Every completion of a line (at most cap), as full cell arrays.
function enumComp(a, clue, cap) {
  const L = a.length, k = clue.length;
  if (!dp(a, clue)) return [];
  const per = [];
  for (let j = 0; j < k; j++) {
    const arr = [];
    for (let s = 0; s + clue[j] <= L; s++) if (placeOk(a, clue, j, s)) arr.push(s);
    per.push(arr);
  }
  const starts = new Int32Array(k);
  const out = [];
  (function rec(j, min) {
    if (out.length >= cap) return;
    if (j === k) {
      const c = new Int8Array(L).fill(E);
      for (let b = 0; b < k; b++) for (let t = 0; t < clue[b]; t++) c[starts[b] + t] = F;
      out.push(c);
      return;
    }
    for (const s of per[j]) {
      if (s < min) continue;
      starts[j] = s;
      rec(j + 1, s + clue[j] + 1);
      if (out.length >= cap) return;
    }
  })(0, 0);
  return out;
}

// Line solving to a fixed point. seeds: line ids to start from (null = all).
// Line id: 0..H-1 rows, H..H+W-1 cols. Returns 1 solved, 0 stuck, -1 contradiction.
function propagate(g, st, seeds) {
  const { W, H, rows, cols } = st;
  const q = [];
  const inQ = new Uint8Array(H + W);
  const push = (id) => { if (!inQ[id]) { q.push(id); inQ[id] = 1; } };
  if (seeds) for (const id of seeds) push(id);
  else { for (let y = 0; y < H; y++) push(y); for (let x = 0; x < W; x++) push(H + x); }
  for (let h = 0; h < q.length; h++) {
    const id = q[h];
    inQ[id] = 0;
    if (id < H) {
      const b = id * W;
      for (let i = 0; i < W; i++) ln[i] = g[b + i];
      const r = solveLine(ln.subarray(0, W), rows[id]);
      if (++st.work > st.workCap) return 0;
      if (r === -1) return -1;
      if (r === 1) for (let i = 0; i < W; i++) {
        if (g[b + i] !== ln[i]) {
          g[b + i] = ln[i];
          push(H + i);
        }
      }
    } else {
      const x = id - H;
      for (let y = 0; y < H; y++) ln[y] = g[y * W + x];
      const r = solveLine(ln.subarray(0, H), cols[x]);
      if (++st.work > st.workCap) return 0;
      if (r === -1) return -1;
      if (r === 1) for (let y = 0; y < H; y++) {
        if (g[y * W + x] !== ln[y]) {
          g[y * W + x] = ln[y];
          push(y);
        }
      }
    }
  }
  for (let i = 0; i < W * H; i++) if (g[i] === U) return 0;
  return 1;
}

// Probing at the root: try both values for unknown cells; a value that
// contradicts is ruled out. Returns -1/1/0.
function probe(g, st) {
  const { W, H } = st;
  let again = true;
  while (again) {
    again = false;
    for (let i = 0; i < W * H; i++) {
      if (g[i] !== U) continue;
      if (st.trials <= 0) return 0;
      st.trials--;
      const g2 = g.slice();
      g2[i] = F;
      const r = propagate(g2, st, [Math.floor(i / W), H + (i % W)]);
      if (r === -1) {
        g[i] = E;
        const r2 = propagate(g, st, [Math.floor(i / W), H + (i % W)]);
        if (r2 === -1) return -1;
        if (r2 === 1) return 1;
        again = true;
        break;
      }
      if (r === 1) { g.set(g2); return 1; }
      if (st.trials <= 0) return 0;
      st.trials--;
      const g3 = g.slice();
      g3[i] = E;
      const r3 = propagate(g3, st, [Math.floor(i / W), H + (i % W)]);
      if (r3 === -1) {
        g[i] = F;
        const r4 = propagate(g, st, [Math.floor(i / W), H + (i % W)]);
        if (r4 === -1) return -1;
        if (r4 === 1) return 1;
        again = true;
        break;
      }
      if (r3 === 1) { g.set(g3); return 1; }
    }
  }
  return 0;
}

// Pick the branch: the line with the fewest completions; few -> branch over
// its completions, many -> branch on the unknown cell whose row x column
// completion count is smallest (the most constrained crossing).
const rowC = new Float64Array(MAXL);
const colC = new Float64Array(MAXL);
function chooseLine(g, st) {
  const { W, H, rows, cols } = st;
  let bestC = Infinity, br = -1, bc = -1;
  for (let y = 0; y < H; y++) {
    let unk = false;
    for (let x = 0; x < W; x++) if (g[y * W + x] === U) { unk = true; break; }
    if (!unk) { rowC[y] = 0; continue; }
    for (let i = 0; i < W; i++) ln[i] = g[y * W + i];
    const c = countComp(ln.subarray(0, W), rows[y], 1000000);
    rowC[y] = c;
    if (c > 1 && c < bestC) { bestC = c; br = y; bc = -1; }
  }
  for (let x = 0; x < W; x++) {
    let unk = false;
    for (let y = 0; y < H; y++) if (g[y * W + x] === U) { unk = true; break; }
    if (!unk) { colC[x] = 0; continue; }
    for (let y = 0; y < H; y++) ln[y] = g[y * W + x];
    const c = countComp(ln.subarray(0, H), cols[x], 1000000);
    colC[x] = c;
    if (c > 1 && c < bestC) { bestC = c; br = -1; bc = x; }
  }
  if (br < 0 && bc < 0) return null;
  if (bestC <= 32) {
    let comps;
    if (br >= 0) {
      for (let i = 0; i < W; i++) ln[i] = g[br * W + i];
      comps = enumComp(ln.subarray(0, W), rows[br], 32);
    } else {
      for (let y = 0; y < H; y++) ln[y] = g[y * W + bc];
      comps = enumComp(ln.subarray(0, H), cols[bc], 32);
    }
    if (comps.length > 1) return { t: 0, row: br, col: bc, comps };
  }
  let pos = -1, bp = Infinity;
  for (let y = 0; y < H; y++) {
    if (!rowC[y]) continue;
    for (let x = 0; x < W; x++) {
      if (g[y * W + x] !== U || !colC[x]) continue;
      const p = rowC[y] * colC[x];
      if (p < bp) { bp = p; pos = y * W + x; }
    }
  }
  return pos >= 0 ? { t: 1, pos } : null;
}

function dfs(g, st, seeds) {
  const r = propagate(g, st, seeds);
  if (r === -1) return null;
  if (r === 1) return g;
  if (st.work >= st.workCap || st.nodes >= st.nodeCap) return null;
  st.nodes++;
  if (st.depth === 0) {
    st.trials = 60;
    const pr = probe(g, st);
    if (pr === -1) return null;
    if (pr === 1) return g;
  }
  const bl = chooseLine(g, st);
  if (!bl) return null;
  const { W, H } = st;
  if (bl.t === 0) {
    for (const comp of bl.comps) {
      const g2 = g.slice();
      let seeds2;
      if (bl.row >= 0) {
        const b = bl.row * W;
        for (let i = 0; i < W; i++) g2[b + i] = comp[i];
        seeds2 = [];
        for (let x = 0; x < W; x++) seeds2.push(H + x);
      } else {
        for (let y = 0; y < H; y++) g2[y * W + bl.col] = comp[y];
        seeds2 = [];
        for (let y = 0; y < H; y++) seeds2.push(y);
      }
      st.depth++;
      const r2 = dfs(g2, st, seeds2);
      st.depth--;
      if (r2) return r2;
      if (st.work >= st.workCap) return null;
    }
    return null;
  }
  for (const v of [F, E]) {
    const g2 = g.slice();
    g2[bl.pos] = v;
    const seeds2 = [Math.floor(bl.pos / W), H + (bl.pos % W)];
    st.depth++;
    const r2 = dfs(g2, st, seeds2);
    st.depth--;
    if (r2) return r2;
    if (st.work >= st.workCap) return null;
  }
  return null;
}

function parsePuzzle(text) {
  const lines = text.split('\n');
  while (lines.length && lines[lines.length - 1].trim() === '') lines.pop();
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s) => s.trim() === '0' ? [] : s.trim().split(/\s+/).map(Number);
  const rows = [], cols = [];
  for (let y = 0; y < H; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < W; x++) cols.push(clue(lines[1 + H + x]));
  return { W, H, rows, cols };
}

const WORK_CAP = 80000; // line solves per puzzle
const NODE_CAP = 800; // search nodes per puzzle

function solveOne(p) {
  const g = new Int8Array(p.W * p.H);
  const st = {
    W: p.W, H: p.H, rows: p.rows, cols: p.cols,
    work: 0, nodes: 0, depth: 0, trials: 0,
    workCap: WORK_CAP, nodeCap: NODE_CAP,
  };
  return dfs(g, st, null) || g;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const g = solveOne(p);
  const out = [];
  for (let y = 0; y < p.H; y++) {
    let s = '';
    for (let x = 0; x < p.W; x++) s += g[y * p.W + x] === F ? '#' : '.';
    out.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}

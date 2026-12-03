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

// ---------- Belief propagation (option C) ----------
// Weighted forward-backward marginals over the placement automaton.
// Same automaton as the validated Python prototype (bp_proto.py):
//   states ('g',j) gap before clue j, ('h',j) just finished clue j-1
//   (next cell must be empty), ('c',j,t) inside clue j with t cells used.
// lineMarginals returns per-cell P(filled) under per-cell log-odds weights
// from the perpendicular direction, or null when no placement fits.
// Deterministic: fixed orders, no clock, no randomness.

function buildAutomaton(clue, n) {
  const k = clue.length;
  const states = [];
  const idx = new Map();
  for (let j = 0; j <= k; j++) { idx.set('g' + j, states.length); states.push([0, j, 0]); }
  for (let j = 1; j <= k; j++) { idx.set('h' + j, states.length); states.push([1, j, 0]); }
  for (let j = 0; j < k; j++)
    for (let t = 1; t < clue[j]; t++) { idx.set('c' + j + ',' + t, states.length); states.push([2, j, t]); }
  const ns = states.length;
  const trans = [];
  for (let s = 0; s < ns; s++) {
    const [kind, j, t] = states[s];
    const list = [];
    if (kind === 0) {
      list.push([s, 0]);
      if (j < k) {
        if (clue[j] === 1) list.push([idx.get('h' + (j + 1)), 1]);
        else list.push([idx.get('c' + j + ',1'), 1]);
      }
    } else if (kind === 1) {
      list.push([idx.get('g' + j), 0]);
    } else {
      if (t + 1 < clue[j]) list.push([idx.get('c' + j + ',' + (t + 1)), 1]);
      else list.push([idx.get('h' + (j + 1)), 1]);
    }
    trans.push(list);
  }
  const endStates = [idx.get('g' + k)];
  if (k > 0) endStates.push(idx.get('h' + k));
  // Flat transition tables (no per-transition iterator/destructuring).
  const tStart = new Int32Array(ns + 1);
  let total = 0;
  for (let s = 0; s < ns; s++) total += trans[s].length;
  const tNext = new Int32Array(total);
  const tVal = new Int8Array(total);
  let p = 0;
  for (let s = 0; s < ns; s++) {
    tStart[s] = p;
    for (const [nx, v] of trans[s]) { tNext[p] = nx; tVal[p] = v; p++; }
  }
  tStart[ns] = p;
  // Live states per position: forward-reachable AND can still reach an end
  // state (ignoring fixed cells). Transitions stay inside live sets, so
  // the DP loops may iterate live[i] only -- same math, fewer states.
  const fwd = [];
  let cur = new Set([0]);
  fwd.push([0]);
  for (let i = 0; i < n; i++) {
    const nxt = new Set();
    for (const s of cur)
      for (let t = tStart[s]; t < tStart[s + 1]; t++) nxt.add(tNext[t]);
    cur = nxt;
    fwd.push([...cur]);
  }
  const bwd = new Array(n + 1);
  cur = new Set(endStates);
  bwd[n] = [...cur];
  for (let i = n - 1; i >= 0; i--) {
    const prv = new Set();
    for (let s = 0; s < ns; s++) {
      for (let t = tStart[s]; t < tStart[s + 1]; t++) {
        if (cur.has(tNext[t])) { prv.add(s); break; }
      }
    }
    cur = prv;
    bwd[i] = [...cur];
  }
  const live = [];
  for (let i = 0; i <= n; i++) {
    const bs = new Set(bwd[i]);
    live.push(fwd[i].filter((s) => bs.has(s)));
  }
  return { tStart, tNext, tVal, ns, endStates, live };
}

// Scratch for marginals: reused, calls never nest.
const mAlpha = new Float64Array((MAXL + 1) * 128);
const mBeta = new Float64Array((MAXL + 1) * 128);
const mLogA = new Float64Array(MAXL + 1);
const mLogB = new Float64Array(MAXL + 1);
const mW = new Float64Array(MAXL);
const mOut = new Float64Array(MAXL);

function clipLogodds(p) {
  if (p <= 1e-9) return -20;
  if (p >= 1 - 1e-9) return 20;
  return Math.log(p / (1 - p));
}

// a: Int8Array-ish line of U/F/E; logw: per-cell log-odds (0 neutral).
// Returns Float64Array view of mOut (length n) or null.
function lineMarginals(auto, a, logw, n) {
  const { tStart, tNext, tVal, ns, endStates, live } = auto;
  const S = ns;
  for (let i = 0; i < n; i++) {
    if (a[i] === U) {
      let lw = logw[i];
      if (lw > 20) lw = 20; else if (lw < -20) lw = -20;
      mW[i] = Math.exp(lw);
    } else mW[i] = 1;
  }
  // forward: zero ALL alpha/beta slots first. Live-state loops only write
  // live cells, but beta is also read for dead-end targets (true value 0),
  // so stale values from a previous call would corrupt the marginals.
  for (let i = 0; i <= n; i++) {
    for (let s = 0; s < ns; s++) { mAlpha[i * S + s] = 0; mBeta[i * S + s] = 0; }
  }
  mAlpha[0] = 1;
  mLogA[0] = 0;
  for (let i = 0; i < n; i++) {
    const ai = i * S, an = (i + 1) * S, aiw = mW[i], fx = a[i];
    const lv = live[i], lvn = live[i + 1];
    for (let q = 0; q < lv.length; q++) {
      const s = lv[q];
      const v = mAlpha[ai + s];
      if (v === 0) continue;
      for (let t = tStart[s]; t < tStart[s + 1]; t++) {
        const val = tVal[t];
        if (fx === F && val === 0) continue;
        if (fx === E && val === 1) continue;
        mAlpha[an + tNext[t]] += v * (val === 1 ? aiw : 1);
      }
    }
    let tot = 0;
    for (let q = 0; q < lvn.length; q++) tot += mAlpha[an + lvn[q]];
    if (tot === 0) return null;
    mLogA[i + 1] = mLogA[i] + Math.log(tot);
    const inv = 1 / tot;
    for (let q = 0; q < lvn.length; q++) mAlpha[an + lvn[q]] *= inv;
  }
  // backward
  {
    const lvn = live[n];
    for (let q = 0; q < lvn.length; q++) mBeta[n * S + lvn[q]] = 0;
  }
  for (const e of endStates) mBeta[n * S + e] = 1;
  mLogB[n] = 0;
  for (let i = n - 1; i >= 0; i--) {
    const bi = i * S, bn = (i + 1) * S, aiw = mW[i], fx = a[i];
    const lv = live[i];
    for (let q = 0; q < lv.length; q++) {
      const s = lv[q];
      let tot = 0;
      for (let t = tStart[s]; t < tStart[s + 1]; t++) {
        const val = tVal[t];
        if (fx === F && val === 0) continue;
        if (fx === E && val === 1) continue;
        tot += (val === 1 ? aiw : 1) * mBeta[bn + tNext[t]];
      }
      mBeta[bi + s] = tot;
    }
    let tot = 0;
    for (let q = 0; q < lv.length; q++) tot += mBeta[bi + lv[q]];
    if (tot === 0) return null;
    mLogB[i] = mLogB[i + 1] + Math.log(tot);
    const inv = 1 / tot;
    for (let q = 0; q < lv.length; q++) mBeta[bi + lv[q]] *= inv;
  }
  let z = 0;
  for (const e of endStates) z += mAlpha[n * S + e];
  if (z <= 0) return null;
  const logZ = mLogA[n] + Math.log(z);
  for (let i = 0; i < n; i++) {
    const ai = i * S, bn = (i + 1) * S, aiw = mW[i], fx = a[i];
    const lv = live[i];
    let ssum = 0;
    for (let q = 0; q < lv.length; q++) {
      const s = lv[q];
      const v = mAlpha[ai + s];
      if (v === 0) continue;
      for (let t = tStart[s]; t < tStart[s + 1]; t++) {
        if (tVal[t] !== 1) continue;
        const val = tVal[t];
        if (fx === F && val === 0) continue;
        if (fx === E && val === 1) continue;
        ssum += v * aiw * mBeta[bn + tNext[t]];
      }
    }
    if (ssum <= 0) mOut[i] = 0;
    else {
      const lg = mLogA[i] + mLogB[i + 1] + Math.log(ssum) - logZ;
      let p = lg < 0 ? Math.exp(lg) : 1;
      if (p < 0) p = 0; else if (p > 1) p = 1;
      mOut[i] = p;
    }
  }
  return mOut;
}

// BP belief over the whole grid. g: flat Int8Array. Returns Float64Array
// (H*W) of P(filled), or null on contradiction. st carries rowAutos/colAutos.
const bpRmsg = new Float64Array(MAXL * MAXL);
const bpCmsg = new Float64Array(MAXL * MAXL);
const bpBel = new Float64Array(MAXL * MAXL);
const bpLine = new Int8Array(MAXL);
const bpLogw = new Float64Array(MAXL);

function bpBelief(g, st, sweeps) {
  const { W, H } = st, N = W * H;
  // Cold start every node: warm-starting from a parent's messages lands
  // BP on a confidently wrong fixed point on some puzzles (i008: 0 -> 298
  // backtracks). Correctness first; speed comes from the DP loops.
  for (let i = 0; i < N; i++) { bpRmsg[i] = 0; bpCmsg[i] = 0; }
  for (let sw = 0; sw < sweeps; sw++) {
    let maxchg = 0;
    for (let y = 0; y < H; y++) {
      const b = y * W;
      for (let i = 0; i < W; i++) { bpLine[i] = g[b + i]; bpLogw[i] = bpCmsg[b + i]; }
      const m = lineMarginals(st.rowAutos[y], bpLine, bpLogw, W);
      if (!m) return null;
      st.work++;
      if (st.work > st.workCap) return null;
      for (let x = 0; x < W; x++) {
        if (g[b + x] === U) {
          const nv = clipLogodds(m[x]) - bpCmsg[b + x];
          const ch = Math.abs(nv - bpRmsg[b + x]);
          if (ch > maxchg) maxchg = ch;
          bpRmsg[b + x] = 0.5 * bpRmsg[b + x] + 0.5 * nv;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) { bpLine[y] = g[y * W + x]; bpLogw[y] = bpRmsg[y * W + x]; }
      const m = lineMarginals(st.colAutos[x], bpLine, bpLogw, H);
      if (!m) return null;
      st.work++;
      if (st.work > st.workCap) return null;
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        if (g[i] === U) {
          const nv = clipLogodds(m[y]) - bpRmsg[i];
          const ch = Math.abs(nv - bpCmsg[i]);
          if (ch > maxchg) maxchg = ch;
          bpCmsg[i] = 0.5 * bpCmsg[i] + 0.5 * nv;
        }
      }
    }
    if (maxchg < 0.005) break;
  }
  for (let i = 0; i < N; i++) {
    if (g[i] === F) bpBel[i] = 1;
    else if (g[i] === E) bpBel[i] = 0;
    else {
      let tot = bpRmsg[i] + bpCmsg[i];
      if (tot > 20) tot = 20; else if (tot < -20) tot = -20;
      bpBel[i] = 1 / (1 + Math.exp(-tot));
    }
  }
  return bpBel;
}

const BP_CONF = 0.999;
const BP_BATCH = 192;
const BP_SWEEPS = 12;

// Gradual decimation + backtracking. Mirrors bp2.py exactly (same orders,
// same alternatives). Returns solved grid or null.
function bpDfs(g, st) {
  const { W, H } = st, N = W * H;
  const r = propagate(g, st, null);
  if (r === -1) return null;
  if (r === 1) return g;
  if (r === 0 && st.work > st.workCap) return null;
  st.nodes++;
  const bel = bpBelief(g, st, BP_SWEEPS);
  if (!bel) return null;
  // candidates: conf >= BP_CONF, sorted by conf desc, then index asc
  const cands = [];
  for (let i = 0; i < N; i++) {
    if (g[i] !== U) continue;
    const p = bel[i], conf = p > 0.5 ? p : 1 - p;
    if (conf >= BP_CONF) cands.push([conf, i, p > 0.5 ? F : E]);
  }
  cands.sort((a, b) => (b[0] - a[0]) || (a[1] - b[1]));
  if (cands.length) {
    st.batches++;
    const batch = cands.slice(0, BP_BATCH);
    const g2 = g.slice();
    for (const [, i, v] of batch) g2[i] = v;
    let out = bpDfs(g2, st);
    if (out) return out;
    if (st.work > st.workCap) return null;
    st.backtracks++;
    // flip the least-confident cell of the batch
    const [, i0, v0] = batch[batch.length - 1];
    const g3 = g.slice();
    for (let k = 0; k < batch.length - 1; k++) g3[batch[k][1]] = batch[k][2];
    g3[i0] = v0 === F ? E : F;
    out = bpDfs(g3, st);
    if (out) return out;
    if (st.work > st.workCap) return null;
    st.backtracks++;
    // single-cell branch on the most-confident cell
    const [, i1, v1] = batch[0];
    for (const v of [v1, v1 === F ? E : F]) {
      const g4 = g.slice();
      g4[i1] = v;
      out = bpDfs(g4, st);
      if (out) return out;
      if (st.work > st.workCap) return null;
    }
    return null;
  }
  // no confident cell: fall back to the exact line-completion DFS (v3).
  // It fixes whole lines per node at a fraction of a BP node's cost, so
  // the search does not burn a full BP (~1500 calls) to fix one cell.
  // Give the DFS only a sub-budget: if it fails (tail too hard, or an
  // ancestor batch fixed a wrong cell), fall back to single-cell BP
  // branching so the search can still backtrack instead of dying here.
  // dfs only ever adds sound forced cells to g.
  st.unc++;
  const savedNodes = st.nodes, savedCap = st.nodeCap, savedWorkCap = st.workCap;
  st.nodes = 0; st.nodeCap = 100000;
  st.workCap = Math.min(savedWorkCap, st.work + 150000);
  const out = dfs(g, st, null);
  st.nodes = savedNodes; st.nodeCap = savedCap; st.workCap = savedWorkCap;
  if (out) return out;
  if (st.work > st.workCap) return null;
  // single-cell BP branching on the most uncertain cell (old fallback)
  let bi = -1, best = 2;
  for (let i = 0; i < N; i++) {
    if (g[i] !== U) continue;
    const d = Math.abs(bel[i] - 0.5);
    if (d < best) { best = d; bi = i; }
  }
  if (bi < 0) return g;
  const order = bel[bi] > 0.5 ? [F, E] : [E, F];
  for (const v of order) {
    const g2 = g.slice();
    g2[bi] = v;
    const out2 = bpDfs(g2, st);
    if (out2) return out2;
    if (st.work > st.workCap) return null;
  }
  return null;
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

const WORK_CAP = 12000; // line solves per puzzle for the phase-A exact DFS.
// Small puzzles solve within ~9k (i006: 9111); large ones never solve in
// phase A, so a big cap only burns time. BP (phase B) is the fallback.
const NODE_CAP = 800; // search nodes per puzzle
const BP_WORK_CAP = 600000; // line-DP calls per puzzle for the BP phase

function solveOne(p) {
  const g = new Int8Array(p.W * p.H);
  const st = {
    W: p.W, H: p.H, rows: p.rows, cols: p.cols,
    work: 0, nodes: 0, depth: 0, trials: 0,
    workCap: WORK_CAP, nodeCap: NODE_CAP,
    batches: 0, backtracks: 0, unc: 0,
    rowAutos: p.rows.map((c) => buildAutomaton(c, p.W)),
    colAutos: p.cols.map((c) => buildAutomaton(c, p.H)),
  };
  const fast = dfs(g, st, null);
  if (fast) return fast;
  // Phase B: BP + gradual decimation + backtracking (option C).
  // Restart the work budget from the phase-A grid (partially solved).
  st.work = 0;
  st.nodes = 0;
  st.batches = 0;
  st.backtracks = 0;
  st.unc = 0;
  st.workCap = BP_WORK_CAP;
  const bp = bpDfs(g, st);
  return bp || g;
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

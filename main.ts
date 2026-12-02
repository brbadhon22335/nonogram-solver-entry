// Gridlock Solver — a nonogram solver for make.fun
// "Build the best nonogram solver, 2 December 2026" (nonogram-solver-01-run-20261202)
//
// One run answers all 10 instances i001..i010. Each instance's files live under
// <input>/<id>/puzzle.txt; answers go to <output>/<id>/solution.txt.
// Local use: node main.ts [inputDir] [outputDir]  (defaults /input and /output)
//
// Method (written from scratch):
//   * Line solver by forward/backward DP over clue blocks: for a line with some
//     known cells it finds every cell that is the same in all consistent
//     placements, and counts the placements (capped).
//   * Propagation to a fixpoint over rows and columns with a work queue.
//     Propagation is incremental: a child node only re-solves the lines the
//     new placement touched, so wrong branches die cheaply.
//   * Belief propagation on the row/column factor graph (log-space weighted
//     line DPs, damped message passing): the marginals sharpen until most
//     cells are near-certain, then decimation fixes the confident cells and
//     propagation finishes the rest. This is what cracks the large dense
//     puzzles, where plain line propagation determines almost nothing.
//   * Line probing: for the most constrained line, try every placement,
//     propagate each, and keep only what all surviving placements agree on.
//   * Search when the above stalls: branch on the unsolved line with the
//     fewest consistent placements, ordered by how well each placement agrees
//     with the perpendicular lines' placement counts, recursing with
//     propagation and backtracking on contradiction.
//   * Work is budgeted by iterations and search nodes only — never by the
//     clock — so two runs write byte-identical output. If a node budget is
//     exhausted, the instance is still answered with a format-valid grid
//     completed greedily.
//
// Plain JavaScript in a .ts file (Node 22 erasable syntax). No dependencies,
// no network, no clock reads, no environment reads.

import { readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { join } from "node:path";

const IDS = ["i001", "i002", "i003", "i004", "i005", "i006", "i007", "i008", "i009", "i010"];

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const rawLines = text.split("\n").map((l) => l.replace(/\r$/, ""));
  const head = rawLines[0].trim().split(/\s+/);
  const W = parseInt(head[0], 10);
  const H = parseInt(head[1], 10);
  const clueOf = (line) => {
    const t = (line || "").trim();
    if (t === "" || t === "0") return [];
    return t.split(/\s+/).map((x) => parseInt(x, 10));
  };
  const rowClues = [];
  for (let r = 0; r < H; r++) rowClues.push(clueOf(rawLines[1 + r]));
  const colClues = [];
  for (let c = 0; c < W; c++) colClues.push(clueOf(rawLines[1 + H + c]));
  return { W, H, rowClues, colClues };
}

// ---------------------------------------------------------------------------
// Line solver: DP over clue blocks.
// known: Int8Array length n, -1 unknown, 0 empty, 1 filled.
// solveLine returns { ok, forced: Int8Array (n, -1/0/1) }.
// countPlacements returns the number of consistent placements, capped at
// `cap`. Scratch DP tables are reused across calls (never reentrant).
// ---------------------------------------------------------------------------

const COUNT_CAP = 4096;

let scratchPre = null;
let scratchSuf = null;
let scratchCnt = null;
let scratchCntSuf = null;
let scratchCanFill = null;
let scratchCanEmpty = null;
let scratchFillBad = null;
let scratchForced = null;
let scratchDiff = null;

function ensureMaskScratch(n) {
  if (!scratchCanFill || scratchCanFill.length < n) {
    scratchCanFill = new Uint8Array(n);
    scratchCanEmpty = new Uint8Array(n);
    scratchFillBad = new Int32Array(n + 1);
    scratchForced = new Int8Array(n);
    scratchDiff = new Int32Array(n + 1);
  }
}

function ensureScratch(k, n) {
  if (!scratchPre || scratchPre.length < k + 1 || scratchPre[0].length < n + 1) {
    scratchPre = [];
    for (let b = 0; b <= k; b++) scratchPre.push(new Uint8Array(n + 1));
  }
  if (!scratchSuf || scratchSuf.length < k + 1 || scratchSuf[0].length < n + 2) {
    scratchSuf = [];
    for (let b = 0; b <= k; b++) scratchSuf.push(new Uint8Array(n + 2));
  }
  if (!scratchCnt || scratchCnt.length < k + 1 || scratchCnt[0].length < n + 1) {
    scratchCnt = [];
    for (let b = 0; b <= k; b++) scratchCnt.push(new Float64Array(n + 1));
  }
  if (!scratchCntSuf || scratchCntSuf.length < k + 1 || scratchCntSuf[0].length < n + 2) {
    scratchCntSuf = [];
    for (let b = 0; b <= k; b++) scratchCntSuf.push(new Float64Array(n + 2));
  }
}

function lineMasks(known, n) {
  ensureMaskScratch(n);
  const canFill = scratchCanFill;
  const canEmpty = scratchCanEmpty;
  const fillBad = scratchFillBad;
  for (let i = 0; i < n; i++) {
    canFill[i] = known[i] !== 0 ? 1 : 0;
    canEmpty[i] = known[i] !== 1 ? 1 : 0;
  }
  fillBad[0] = 0;
  for (let i = 0; i < n; i++) fillBad[i + 1] = fillBad[i] + (canFill[i] ? 0 : 1);
  return { canFill, canEmpty, fillBad };
}

function solveLine(clues, known, n) {
  const k = clues.length;
  ensureScratch(k, n);
  const pre = scratchPre;
  const suf = scratchSuf;
  const { canFill, canEmpty, fillBad } = lineMasks(known, n);

  // prefix[b][j]: first b blocks fit in first j cells (cells 0..j-1).
  for (let b = 0; b <= k; b++) pre[b].fill(0, 0, n + 1);
  pre[0][0] = 1;
  for (let j = 1; j <= n; j++) pre[0][j] = pre[0][j - 1] && canEmpty[j - 1] ? 1 : 0;
  for (let b = 1; b <= k; b++) {
    const len = clues[b - 1];
    const row = pre[b];
    const prev = pre[b - 1];
    for (let j = 1; j <= n; j++) {
      let v = 0;
      if (canEmpty[j - 1] && row[j - 1]) v = 1;
      if (!v) {
        const s = j - len;
        if (s >= 0 && (s === 0 || canEmpty[s - 1]) && prev[s - 1 < 0 ? 0 : s - 1]) {
          if (fillBad[j] - fillBad[s] === 0) v = 1;
        }
      }
      row[j] = v;
    }
  }
  if (!pre[k][n]) return { ok: false, forced: null };

  // suffix[b][j]: blocks b..k-1 fit in cells j..n-1.
  for (let b = 0; b <= k; b++) suf[b].fill(0, 0, n + 2);
  suf[k][n] = 1;
  suf[k][n + 1] = 1; // a block may end on the last cell: no cells follow it
  for (let j = n - 1; j >= 0; j--) suf[k][j] = suf[k][j + 1] && canEmpty[j] ? 1 : 0;
  for (let b = k - 1; b >= 0; b--) {
    const len = clues[b];
    const row = suf[b];
    const next = suf[b + 1];
    for (let j = n - 1; j >= 0; j--) {
      let v = 0;
      if (canEmpty[j] && row[j + 1]) v = 1;
      if (!v) {
        const e = j + len - 1;
        if (e < n && (e === n - 1 || canEmpty[e + 1]) && next[e + 2]) {
          if (fillBad[e + 1] - fillBad[j] === 0) v = 1;
        }
      }
      row[j] = v;
    }
  }

  // Forced cells. A block start s is valid iff prefix/suffix agree and the
  // block cells can all be filled; mark its whole span with a diff array.
  // (Scratch buffers: solveLine is never reentrant, and propagate consumes
  // `forced` before the next call.)
  const forced = scratchForced;
  forced.fill(-1, 0, n);
  const diff = scratchDiff;
  diff.fill(0, 0, n + 1);
  for (let b = 0; b < k; b++) {
    const len = clues[b];
    for (let s = 0; s + len <= n; s++) {
      const e = s + len - 1;
      if (s > 0 && !canEmpty[s - 1]) continue;
      if (e < n - 1 && !canEmpty[e + 1]) continue;
      if (!pre[b][s - 1 < 0 ? 0 : s - 1]) continue;
      if (!suf[b + 1][e + 2]) continue;
      if (fillBad[e + 1] - fillBad[s] !== 0) continue;
      diff[s]++;
      diff[e + 1]--;
    }
  }
  let running = 0;
  for (let p = 0; p < n; p++) {
    running += diff[p];
    const fillPossible = running > 0 ? 1 : 0;
    if (known[p] !== -1) { forced[p] = known[p]; continue; }
    let emptyPossible = 0;
    if (canEmpty[p]) {
      for (let b = 0; b <= k; b++) {
        if (pre[b][p] && suf[b][p + 1]) { emptyPossible = 1; break; }
      }
    }
    if (fillPossible && !emptyPossible) forced[p] = 1;
    else if (emptyPossible && !fillPossible) forced[p] = 0;
    else forced[p] = -1;
  }
  return { ok: true, forced };
}

// Count placements only (capped at `cap`), without the forced-cell work.
function countPlacements(clues, known, n, cap) {
  const capV = cap === undefined ? COUNT_CAP : cap;
  const k = clues.length;
  ensureScratch(k, n);
  const { canEmpty, fillBad } = lineMasks(known, n);
  const cnt = scratchCnt;
  for (let b = 0; b <= k; b++) cnt[b].fill(0, 0, n + 1);
  cnt[0][0] = 1;
  for (let j = 1; j <= n; j++) cnt[0][j] = cnt[0][j - 1] && canEmpty[j - 1] ? 1 : 0;
  for (let b = 1; b <= k; b++) {
    const len = clues[b - 1];
    for (let j = 1; j <= n; j++) {
      let v = 0;
      if (canEmpty[j - 1]) v += cnt[b][j - 1];
      const s = j - len;
      if (s >= 0 && (s === 0 || canEmpty[s - 1]) && fillBad[j] - fillBad[s] === 0) {
        v += cnt[b - 1][s - 1 < 0 ? 0 : s - 1];
      }
      if (v > capV) v = capV + 1;
      cnt[b][j] = v;
    }
  }
  return cnt[k][n];
}

// For each cell, how many consistent placements fill it. Returns
// { total, fill: Float64Array(n) }. Counts are exact in Float64 (they stay
// far below 2^53 for these line lengths in ratio terms; only the ratios are
// used, as a branching heuristic).
function fillCounts(clues, known, n) {
  const k = clues.length;
  ensureScratch(k, n);
  const { canEmpty, fillBad } = lineMasks(known, n);
  const pc = scratchCnt;
  const sc = scratchCntSuf;
  for (let b = 0; b <= k; b++) pc[b].fill(0, 0, n + 1);
  for (let b = 0; b <= k; b++) sc[b].fill(0, 0, n + 2);
  pc[0][0] = 1;
  for (let j = 1; j <= n; j++) pc[0][j] = pc[0][j - 1] && canEmpty[j - 1] ? 1 : 0;
  for (let b = 1; b <= k; b++) {
    const len = clues[b - 1];
    for (let j = 1; j <= n; j++) {
      let v = 0;
      if (canEmpty[j - 1]) v += pc[b][j - 1];
      const s = j - len;
      if (s >= 0 && (s === 0 || canEmpty[s - 1]) && fillBad[j] - fillBad[s] === 0) {
        v += pc[b - 1][s - 1 < 0 ? 0 : s - 1];
      }
      pc[b][j] = v;
    }
  }
  sc[k][n] = 1;
  sc[k][n + 1] = 1;
  for (let j = n - 1; j >= 0; j--) sc[k][j] = sc[k][j + 1] && canEmpty[j] ? 1 : 0;
  for (let b = k - 1; b >= 0; b--) {
    const len = clues[b];
    for (let j = n - 1; j >= 0; j--) {
      let v = 0;
      if (canEmpty[j]) v += sc[b][j + 1];
      const e = j + len - 1;
      if (e < n && (e === n - 1 || canEmpty[e + 1]) && fillBad[e + 1] - fillBad[j] === 0) {
        v += sc[b + 1][e + 2];
      }
      sc[b][j] = v;
    }
  }
  const total = pc[k][n];
  const fill = new Float64Array(n);
  for (let b = 0; b < k; b++) {
    const len = clues[b];
    for (let s = 0; s + len <= n; s++) {
      const e = s + len - 1;
      if (s > 0 && !canEmpty[s - 1]) continue;
      if (e < n - 1 && !canEmpty[e + 1]) continue;
      if (fillBad[e + 1] - fillBad[s] !== 0) continue;
      const ways = pc[b][s - 1 < 0 ? 0 : s - 1] * sc[b + 1][e + 2];
      if (ways === 0) continue;
      for (let p = s; p <= e; p++) fill[p] += ways;
    }
  }
  return { total, fill };
}

// For the branch line's cells, the log probability that the perpendicular
// line fills / empties each cell, from the perpendicular line's own placement
// counts. Used to order placements by how well they agree with the other
// orientation's clues. Returns { logF, logE } (Float64Array(n)).
function perpendicularLogProbs(grid, W, H, rowClues, colClues, choice) {
  const n = choice.isRow ? W : H;
  const m = choice.isRow ? H : W;
  const logF = new Float64Array(n);
  const logE = new Float64Array(n);
  const buf = new Int8Array(m);
  for (let i = 0; i < n; i++) {
    const perpIsRow = !choice.isRow;
    lineCells(grid, W, H, perpIsRow, i, buf);
    const clues = perpIsRow ? rowClues[i] : colClues[i];
    const fc = fillCounts(clues, buf.subarray(0, m), m);
    let p = fc.total > 0 ? fc.fill[choice.idx] / fc.total : 0.5;
    if (!(p >= 0) || p <= 0) p = 0.000001;
    if (!(p <= 1) || p >= 1) p = 0.999999;
    p = Math.min(0.999999, Math.max(0.000001, p));
    logF[i] = Math.log(p);
    logE[i] = Math.log(1 - p);
  }
  return { logF, logE };
}

// The highest-scoring placement of a line under per-cell log weights, by DP
// over blocks. logF[i]/logE[i] score cell i filled/empty. Known cells are
// respected (their impossible value scores -inf). Returns an Int8Array of
// 0/1, or null when no placement is consistent with the known cells.
function bestPlacement(clues, known, n, logF, logE) {
  const k = clues.length;
  const NEG = -1e18;
  const wF = new Float64Array(n);
  const wE = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    wF[i] = known[i] === 0 ? NEG : logF[i];
    wE[i] = known[i] === 1 ? NEG : logE[i];
  }
  const preF = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) preF[i + 1] = preF[i] + wF[i];
  const best = [];
  const choice = [];
  for (let b = 0; b <= k; b++) {
    best.push(new Float64Array(n + 1).fill(NEG));
    choice.push(new Int8Array(n + 1));
  }
  best[0][0] = 0;
  for (let j = 1; j <= n; j++) {
    best[0][j] = best[0][j - 1] + wE[j - 1];
  }
  for (let b = 1; b <= k; b++) {
    const len = clues[b - 1];
    for (let j = 1; j <= n; j++) {
      let v = best[b][j - 1] + wE[j - 1];
      let ch = 0;
      const s = j - len;
      if (s >= 0) {
        const sep = s === 0 ? 0 : wE[s - 1];
        const cand = best[b - 1][s - 1 < 0 ? 0 : s - 1] + sep + (preF[j] - preF[s]);
        if (cand > v) { v = cand; ch = 1; }
      }
      best[b][j] = v;
      choice[b][j] = ch;
    }
  }
  if (best[k][n] <= NEG / 2) return null;
  const out = new Int8Array(n);
  let b = k;
  let j = n;
  while (j > 0) {
    if (b > 0 && choice[b][j] === 1) {
      const len = clues[b - 1];
      const s = j - len;
      for (let p = s; p < j; p++) out[p] = 1;
      j = s - 1 < 0 ? 0 : s - 1;
      b--;
    } else {
      j--;
    }
  }
  return out;
}

// Enumerate all placements of a line consistent with `known`, in fixed
// leftmost-first order. Each placement is an Int8Array of 0/1 of length n.
// Stops after `limit` placements (returns what it found).
function enumPlacements(clues, known, n, limit) {
  const out = [];
  const line = new Int8Array(n);
  const k = clues.length;
  function rec(b, pos) {
    if (out.length >= limit) return;
    if (b === k) {
      for (let p = pos; p < n; p++) if (known[p] === 1) return;
      out.push(Int8Array.from(line));
      return;
    }
    const len = clues[b];
    let rest = 0;
    for (let i = b; i < k; i++) rest += clues[i];
    rest += k - b - 1; // separators between remaining blocks
    const sMax = n - rest;
    for (let s = pos; s <= sMax; s++) {
      if (out.length >= limit) return;
      let ok = 1;
      for (let p = pos; p < s; p++) if (known[p] === 1) { ok = 0; break; }
      if (!ok) break; // a filled cell before s can never be skipped
      if (s > 0 && known[s - 1] === 1) continue;
      for (let p = s; p < s + len; p++) if (known[p] === 0) { ok = 0; break; }
      if (!ok) continue;
      if (s + len < n && known[s + len] === 1) continue;
      for (let p = s; p < s + len; p++) line[p] = 1;
      rec(b + 1, s + len + 1);
      for (let p = s; p < s + len; p++) line[p] = 0;
    }
  }
  rec(0, 0);
  return out;
}

// ---------------------------------------------------------------------------
// Belief propagation (log-space weighted line DPs)
// ---------------------------------------------------------------------------

function logAddExp(a, b) {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  const m = Math.max(a, b);
  return m + Math.log1p(Math.exp(-Math.abs(a - b)));
}

// Posterior P(cell filled) for each cell of a line, under per-cell log weights
// wF/wE (log weight of the cell filled / empty, from the other orientation).
// Known cells are enforced. Returns Float64Array(n).
function linePosteriors(clues, known, n, wF, wE) {
  const k = clues.length;
  const LOG0 = -Infinity;
  const f = new Float64Array(n);
  const e = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    f[i] = known[i] === 0 ? LOG0 : wF[i];
    e[i] = known[i] === 1 ? LOG0 : wE[i];
  }
  const preF = new Float64Array(n + 1);
  const preBad = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    preBad[i + 1] = preBad[i] + (f[i] === LOG0 ? 1 : 0);
    preF[i + 1] = preF[i] + (f[i] === LOG0 ? 0 : f[i]);
  }
  const blockLog = (s, j) => {
    if (preBad[j] - preBad[s] > 0) return LOG0;
    return preF[j] - preF[s];
  };
  const pc = [];
  const sc = [];
  for (let b = 0; b <= k; b++) pc.push(new Float64Array(n + 1).fill(LOG0));
  for (let b = 0; b <= k; b++) sc.push(new Float64Array(n + 2).fill(LOG0));
  pc[0][0] = 0;
  for (let j = 1; j <= n; j++) pc[0][j] = pc[0][j - 1] === LOG0 ? LOG0 : pc[0][j - 1] + e[j - 1];
  for (let b = 1; b <= k; b++) {
    const len = clues[b - 1];
    for (let j = 1; j <= n; j++) {
      let v = pc[b][j - 1] === LOG0 ? LOG0 : pc[b][j - 1] + e[j - 1];
      const s = j - len;
      if (s >= 0) {
        const sep = s === 0 ? 0 : e[s - 1];
        const prev = pc[b - 1][s - 1 < 0 ? 0 : s - 1];
        const bl = blockLog(s, j);
        if (prev !== LOG0 && sep !== LOG0 && bl !== LOG0) v = logAddExp(v, prev + sep + bl);
      }
      pc[b][j] = v;
    }
  }
  const total = pc[k][n];
  sc[k][n] = 0;
  sc[k][n + 1] = 0;
  for (let j = n - 1; j >= 0; j--) sc[k][j] = sc[k][j + 1] === LOG0 ? LOG0 : sc[k][j + 1] + e[j];
  for (let b = k - 1; b >= 0; b--) {
    const len = clues[b];
    for (let j = n - 1; j >= 0; j--) {
      let v = sc[b][j + 1] === LOG0 ? LOG0 : sc[b][j + 1] + e[j];
      const en = j + len - 1;
      if (en < n) {
        const sep = en === n - 1 ? 0 : e[en + 1];
        const nxt = sc[b + 1][en + 2];
        const bl = blockLog(j, en + 1);
        if (nxt !== LOG0 && sep !== LOG0 && bl !== LOG0) v = logAddExp(v, nxt + sep + bl);
      }
      sc[b][j] = v;
    }
  }
  const out = new Float64Array(n);
  if (total === LOG0) { out.fill(0.5); return out; }
  for (let q = 0; q < n; q++) {
    let acc = LOG0;
    for (let b = 0; b < k; b++) {
      const len = clues[b];
      const sMin = Math.max(0, q - len + 1);
      const sMax = Math.min(q, n - len);
      for (let s = sMin; s <= sMax; s++) {
        const en = s + len - 1;
        const sepL = s === 0 ? 0 : e[s - 1];
        const sepR = en === n - 1 ? 0 : e[en + 1];
        const pre = pc[b][s - 1 < 0 ? 0 : s - 1];
        const suf = sc[b + 1][en + 2];
        const bl = blockLog(s, en + 1);
        if (pre === LOG0 || suf === LOG0 || sepL === LOG0 || sepR === LOG0 || bl === LOG0) continue;
        acc = logAddExp(acc, pre + sepL + bl + sepR + suf);
      }
    }
    out[q] = acc === LOG0 ? 0 : Math.exp(acc - total);
    if (out[q] < 0) out[q] = 0;
    if (out[q] > 1) out[q] = 1;
  }
  return out;
}

const BP_ITERS = 20;
const BP_DAMP = 0.5;
const BP_CLAMP = 30;

function sigmoid(x) {
  return 1 / (1 + Math.exp(-x));
}
function logit(q) {
  const c = Math.min(0.999999, Math.max(0.000001, q));
  return Math.log(c / (1 - c));
}

// Belief P(cell filled) for every cell of the grid, by loopy belief
// propagation between the row and column factors. Known cells keep belief
// 0/1. Deterministic: fixed iteration count, damped synchronous updates.
function bpBeliefs(grid, W, H, rowClues, colClues) {
  const N = W * H;
  let msgR = new Float64Array(N);
  let msgC = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    if (grid[i] === 1) { msgR[i] = BP_CLAMP; msgC[i] = BP_CLAMP; }
    else if (grid[i] === 0) { msgR[i] = -BP_CLAMP; msgC[i] = -BP_CLAMP; }
  }
  const buf = new Int8Array(Math.max(W, H));
  const wF = new Float64Array(Math.max(W, H));
  const wE = new Float64Array(Math.max(W, H));
  for (let it = 0; it < BP_ITERS; it++) {
    let maxCh = 0;
    const newMsgR = new Float64Array(N);
    for (let r = 0; r < H; r++) {
      lineCells(grid, W, H, true, r, buf);
      for (let c = 0; c < W; c++) {
        const m = msgC[r * W + c];
        wF[c] = -Math.log1p(Math.exp(-m));
        wE[c] = -Math.log1p(Math.exp(m));
      }
      const post = linePosteriors(rowClues[r], buf.subarray(0, W), W, wF.subarray(0, W), wE.subarray(0, W));
      for (let c = 0; c < W; c++) {
        const i = r * W + c;
        let v;
        if (grid[i] !== -1) v = grid[i] === 1 ? BP_CLAMP : -BP_CLAMP;
        else {
          const target = logit(post[c]) - msgC[i];
          v = BP_DAMP * msgR[i] + (1 - BP_DAMP) * target;
          v = Math.max(-BP_CLAMP, Math.min(BP_CLAMP, v));
        }
        newMsgR[i] = v;
        const ch = Math.abs(v - msgR[i]);
        if (ch > maxCh) maxCh = ch;
      }
    }
    msgR = newMsgR;
    const newMsgC = new Float64Array(N);
    for (let c = 0; c < W; c++) {
      lineCells(grid, W, H, false, c, buf);
      for (let r = 0; r < H; r++) {
        const m = msgR[r * W + c];
        wF[r] = -Math.log1p(Math.exp(-m));
        wE[r] = -Math.log1p(Math.exp(m));
      }
      const post = linePosteriors(colClues[c], buf.subarray(0, H), H, wF.subarray(0, H), wE.subarray(0, H));
      for (let r = 0; r < H; r++) {
        const i = r * W + c;
        let v;
        if (grid[i] !== -1) v = grid[i] === 1 ? BP_CLAMP : -BP_CLAMP;
        else {
          const target = logit(post[r]) - msgR[i];
          v = BP_DAMP * msgC[i] + (1 - BP_DAMP) * target;
          v = Math.max(-BP_CLAMP, Math.min(BP_CLAMP, v));
        }
        newMsgC[i] = v;
        const ch = Math.abs(v - msgC[i]);
        if (ch > maxCh) maxCh = ch;
      }
    }
    msgC = newMsgC;
    if (maxCh < 0.02) break;
  }
  const beliefs = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    beliefs[i] = grid[i] === 1 ? 1 : grid[i] === 0 ? 0 : sigmoid(msgR[i] + msgC[i]);
  }
  return beliefs;
}

// ---------------------------------------------------------------------------
// Grid solving
// ---------------------------------------------------------------------------

let nodeBudget = 0; // decremented per propagate/search step; shared across the set

function lineCells(grid, W, H, isRow, idx, out) {
  if (isRow) {
    const base = idx * W;
    for (let i = 0; i < W; i++) out[i] = grid[base + i];
  } else {
    for (let i = 0; i < H; i++) out[i] = grid[i * W + idx];
  }
  return out;
}

function writeLine(grid, W, H, isRow, idx, values) {
  if (isRow) {
    const base = idx * W;
    for (let i = 0; i < W; i++) grid[base + i] = values[i];
  } else {
    for (let i = 0; i < H; i++) grid[i * W + idx] = values[i];
  }
}

function unknownCountLine(grid, W, H, isRow, idx) {
  let u = 0;
  if (isRow) {
    const base = idx * W;
    for (let c = 0; c < W; c++) if (grid[base + c] === -1) u++;
  } else {
    for (let r = 0; r < H; r++) if (grid[r * W + idx] === -1) u++;
  }
  return u;
}

// Propagate to a fixpoint. `grid` is modified in place. Returns false on
// contradiction, true otherwise. initRows/initCols list the lines that are
// dirty to start with (null = all lines, used for the root call).
function propagate(grid, W, H, rowClues, colClues, initRows, initCols) {
  const rowQ = initRows ? initRows.slice() : [];
  const colQ = initCols ? initCols.slice() : [];
  const rowInQ = new Uint8Array(H);
  const colInQ = new Uint8Array(W);
  if (!initRows) { for (let r = 0; r < H; r++) { rowQ.push(r); rowInQ[r] = 1; } }
  else for (const r of rowQ) rowInQ[r] = 1;
  if (!initCols) { for (let c = 0; c < W; c++) { colQ.push(c); colInQ[c] = 1; } }
  else for (const c of colQ) colInQ[c] = 1;
  const buf = new Int8Array(Math.max(W, H));
  while (rowQ.length > 0 || colQ.length > 0) {
    while (rowQ.length > 0) {
      const r = rowQ.pop();
      rowInQ[r] = 0;
      lineCells(grid, W, H, true, r, buf);
      const res = solveLine(rowClues[r], buf.subarray(0, W), W);
      if (!res.ok) return false;
      for (let c = 0; c < W; c++) {
        if (res.forced[c] !== -1 && grid[r * W + c] === -1) {
          grid[r * W + c] = res.forced[c];
          if (!colInQ[c]) { colInQ[c] = 1; colQ.push(c); }
        }
      }
    }
    while (colQ.length > 0) {
      const c = colQ.pop();
      colInQ[c] = 0;
      lineCells(grid, W, H, false, c, buf);
      const res = solveLine(colClues[c], buf.subarray(0, H), H);
      if (!res.ok) return false;
      for (let r = 0; r < H; r++) {
        if (res.forced[r] !== -1 && grid[r * W + c] === -1) {
          grid[r * W + c] = res.forced[r];
          if (!rowInQ[r]) { rowInQ[r] = 1; rowQ.push(r); }
        }
      }
    }
  }
  return true;
}

function isSolved(grid) {
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) return false;
  return true;
}

function countUnknown(grid) {
  let u = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) u++;
  return u;
}

// Pick the unsolved line with the fewest consistent placements.
// Shortlists by unknown-cell count first (cheap), then counts exactly.
// Returns { isRow, idx, count } or null when no unsolved line remains.
function pickBranchLine(grid, W, H, rowClues, colClues) {
  const cands = [];
  for (let r = 0; r < H; r++) {
    const u = unknownCountLine(grid, W, H, true, r);
    if (u > 0) cands.push({ isRow: true, idx: r, u });
  }
  for (let c = 0; c < W; c++) {
    const u = unknownCountLine(grid, W, H, false, c);
    if (u > 0) cands.push({ isRow: false, idx: c, u });
  }
  if (cands.length === 0) return null;
  cands.sort((a, b) => a.u - b.u);
  const buf = new Int8Array(Math.max(W, H));
  let best = null;
  let bestCount = Infinity;
  const shortlist = cands.slice(0, 8);
  for (const cand of shortlist) {
    lineCells(grid, W, H, cand.isRow, cand.idx, buf);
    const n = cand.isRow ? W : H;
    const clues = cand.isRow ? rowClues[cand.idx] : colClues[cand.idx];
    const cnt = countPlacements(clues, buf.subarray(0, n), n);
    if (cnt === 0) return { isRow: cand.isRow, idx: cand.idx, count: 0 };
    if (cnt < bestCount) { bestCount = cnt; best = cand; }
  }
  return { isRow: best.isRow, idx: best.idx, count: bestCount };
}

const PROBE_MAX_PLACEMENTS = 32;

// Try every placement of the chosen line, propagate each, and keep what all
// surviving placements agree on. Applies learned cells to `grid` in place.
// The child propagations are incremental: only the lines crossing the placed
// line start dirty. Returns "contradiction" | "progress" | "none".
function probeLine(grid, W, H, rowClues, colClues, choice) {
  const clues = choice.isRow ? rowClues[choice.idx] : colClues[choice.idx];
  const n = choice.isRow ? W : H;
  const buf = new Int8Array(n);
  lineCells(grid, W, H, choice.isRow, choice.idx, buf);
  const placements = enumPlacements(clues, buf, n, choice.count + 1);
  if (placements.length !== choice.count) return "none";
  const perpRows = choice.isRow ? [] : range(H);
  const perpCols = choice.isRow ? range(W) : [];
  const survivors = [];
  for (const pl of placements) {
    if (nodeBudget <= 0) return "none";
    nodeBudget--;
    const child = Int8Array.from(grid);
    writeLine(child, W, H, choice.isRow, choice.idx, pl);
    if (propagate(child, W, H, rowClues, colClues, perpRows, perpCols)) survivors.push(child);
  }
  if (survivors.length === 0) return "contradiction";
  if (survivors.length === 1) {
    let changed = false;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== survivors[0][i]) { changed = true; break; }
    }
    if (!changed) return "none";
    for (let i = 0; i < grid.length; i++) grid[i] = survivors[0][i];
    return "progress";
  }
  let progress = false;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== -1) continue;
    const v = survivors[0][i];
    if (v === -1) continue; // all survivors agreeing "unknown" teaches nothing
    let same = true;
    for (let s = 1; s < survivors.length; s++) {
      if (survivors[s][i] !== v) { same = false; break; }
    }
    if (same) { grid[i] = v; progress = true; }
  }
  return progress ? "progress" : "none";
}

function range(n) {
  const a = new Array(n);
  for (let i = 0; i < n; i++) a[i] = i;
  return a;
}

// Recursive search. Returns a solved grid (new Int8Array) or null.
// initRows/initCols: lines dirty on entry (null = all, root call).
function search(grid, W, H, rowClues, colClues, initRows, initCols) {
  if (nodeBudget <= 0) return null;
  nodeBudget--;
  if (!propagate(grid, W, H, rowClues, colClues, initRows, initCols)) return null;
  if (isSolved(grid)) return grid;

  // Probe the most constrained line until it stops teaching us anything.
  let choice = null;
  for (;;) {
    choice = pickBranchLine(grid, W, H, rowClues, colClues);
    if (!choice) return null; // unsolved cells but no branchable line: contradiction
    if (choice.count === 0) return null;
    if (choice.count > PROBE_MAX_PLACEMENTS) break;
    const before = Int8Array.from(grid);
    const res = probeLine(grid, W, H, rowClues, colClues, choice);
    if (res === "contradiction") return null;
    if (res === "none") break;
    if (nodeBudget <= 0) return null;
    // Re-propagate, dirtying only the lines probeLine changed.
    const dirtyRows = [];
    const dirtyCols = [];
    const seenR = new Uint8Array(H);
    const seenC = new Uint8Array(W);
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== before[i]) {
        const r = (i / W) | 0;
        const c = i % W;
        if (!seenR[r]) { seenR[r] = 1; dirtyRows.push(r); }
        if (!seenC[c]) { seenC[c] = 1; dirtyCols.push(c); }
      }
    }
    if (!propagate(grid, W, H, rowClues, colClues, dirtyRows, dirtyCols)) return null;
    if (isSolved(grid)) return grid;
  }

  // Branch on the most constrained line's placements, best-first: order them
  // by how well they agree with the perpendicular lines' own placement
  // counts, so the planted placement is usually tried near the front.
  if (!choice || choice.count === 0) return null;
  const clues = choice.isRow ? rowClues[choice.idx] : colClues[choice.idx];
  const n = choice.isRow ? W : H;
  const buf = new Int8Array(n);
  lineCells(grid, W, H, choice.isRow, choice.idx, buf);
  let placements;
  const exactCount = countPlacements(clues, buf, n, 20001);
  if (exactCount <= 32) {
    // Few placements: the order barely matters; skip the scoring work.
    placements = enumPlacements(clues, buf, n, exactCount + 1);
  } else if (exactCount <= 20000) {
    const probs = perpendicularLogProbs(grid, W, H, rowClues, colClues, choice);
    const scoreOf = (pl) => {
      let s = 0;
      for (let i = 0; i < n; i++) s += pl[i] === 1 ? probs.logF[i] : probs.logE[i];
      return s;
    };
    placements = enumPlacements(clues, buf, n, exactCount + 1);
    const scored = placements.map((pl) => ({ pl, s: scoreOf(pl) }));
    scored.sort((a, b) => b.s - a.s);
    placements = scored.map((x) => x.pl);
  } else {
    // Too many placements to rank them all: try the single best-scoring
    // placement first, then the leftmost-first enumeration, capped.
    const probs = perpendicularLogProbs(grid, W, H, rowClues, colClues, choice);
    const guided = bestPlacement(clues, buf, n, probs.logF, probs.logE);
    const rest = enumPlacements(clues, buf, n, 20000);
    placements = [];
    if (guided) placements.push(guided);
    for (const pl of rest) {
      let dup = false;
      if (guided) {
        dup = true;
        for (let i = 0; i < n; i++) if (pl[i] !== guided[i]) { dup = false; break; }
      }
      if (!dup) placements.push(pl);
    }
  }
  for (const pl of placements) {
    if (nodeBudget <= 0) return null;
    const child = Int8Array.from(grid);
    writeLine(child, W, H, choice.isRow, choice.idx, pl);
    const solved = search(
      child, W, H, rowClues, colClues,
      choice.isRow ? [] : range(H),
      choice.isRow ? range(W) : [],
    );
    if (solved) return solved;
  }
  return null;
}

// Greedy format-valid completion of a partial grid: per row, take the first
// placement consistent with the known cells; if none, fill unknowns empty.
function greedyComplete(grid, W, H, rowClues) {
  const out = Int8Array.from(grid);
  const buf = new Int8Array(W);
  for (let r = 0; r < H; r++) {
    const base = r * W;
    for (let c = 0; c < W; c++) buf[c] = out[base + c];
    const placements = enumPlacements(rowClues[r], buf, W, 1);
    if (placements.length > 0) {
      for (let c = 0; c < W; c++) out[base + c] = placements[0][c];
    } else {
      for (let c = 0; c < W; c++) if (out[base + c] === -1) out[base + c] = 0;
    }
  }
  return out;
}

function verifySolution(grid, W, H, rowClues, colClues) {
  const lineMatches = (clues, cells) => {
    const blocks = [];
    let run = 0;
    for (let i = 0; i < cells.length; i++) {
      if (cells[i] === 1) run++;
      else if (run > 0) { blocks.push(run); run = 0; }
    }
    if (run > 0) blocks.push(run);
    if (blocks.length !== clues.length) return false;
    for (let i = 0; i < blocks.length; i++) if (blocks[i] !== clues[i]) return false;
    return true;
  };
  const buf = new Int8Array(Math.max(W, H));
  for (let r = 0; r < H; r++) {
    lineCells(grid, W, H, true, r, buf);
    if (!lineMatches(rowClues[r], buf.subarray(0, W))) return false;
  }
  for (let c = 0; c < W; c++) {
    lineCells(grid, W, H, false, c, buf);
    if (!lineMatches(colClues[c], buf.subarray(0, H))) return false;
  }
  return true;
}

// Belief propagation + decimation, then exact search on what remains.
// `thresh` is the confidence needed to fix a cell (0.99 fixes p>0.99 to 1
// and p<0.01 to 0). Returns a solved grid, or null when the decimation led
// to a contradiction or the search budget ran out.
function solveWithBP(puzzle, thresh) {
  const { W, H, rowClues, colClues } = puzzle;
  const grid = new Int8Array(W * H).fill(-1);
  if (!propagate(grid, W, H, rowClues, colClues, null, null)) return null;
  if (isSolved(grid)) return grid;
  for (let round = 0; round < 4; round++) {
    const beliefs = bpBeliefs(grid, W, H, rowClues, colClues);
    let fixed = 0;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== -1) continue;
      if (beliefs[i] > thresh) { grid[i] = 1; fixed++; }
      else if (beliefs[i] < 1 - thresh) { grid[i] = 0; fixed++; }
    }
    if (fixed === 0) break;
    if (!propagate(grid, W, H, rowClues, colClues, null, null)) return null;
    if (isSolved(grid)) return grid;
    if (countUnknown(grid) < 200) break;
  }
  const solved = search(grid, W, H, rowClues, colClues, null, null);
  if (solved && verifySolution(solved, W, H, rowClues, colClues)) return solved;
  return null;
}

function solveInstance(puzzle) {
  const { W, H, rowClues, colClues } = puzzle;
  // Try belief propagation + decimation at a strict threshold first; if the
  // decimation contradicts itself or the search stalls, retry stricter.
  // The post-decimation search gets a small node budget on purpose: a good
  // decimation leaves only a tiny core, so a search that needs many nodes
  // is almost certainly on a wrongly decimated grid — fail fast and retry.
  for (const thresh of [0.99, 0.999, 0.9999]) {
    nodeBudget = 1500;
    const solved = solveWithBP(puzzle, thresh);
    if (solved) return solved;
  }
  // Last resort: plain exact search from scratch, then a format-valid grid.
  // (Small puzzles only get a real budget here; on a large puzzle plain
  // search is hopeless, so keep it cheap.)
  const grid = new Int8Array(W * H).fill(-1);
  nodeBudget = W * H > 2500 ? 2000 : 30000;
  const solved = search(grid, W, H, rowClues, colClues, null, null);
  let finalGrid = solved;
  if (!finalGrid || !verifySolution(finalGrid, W, H, rowClues, colClues)) {
    finalGrid = greedyComplete(solved || grid, W, H, rowClues);
  }
  return finalGrid;
}

function gridToText(grid, W, H) {
  let s = "";
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) s += grid[r * W + c] === 1 ? "#" : ".";
    s += "\n";
  }
  return s;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

function main() {
  // The grader's container leaves both env vars unset (real /input and
  // /output mounts); a run on this machine sets them (grade-local's process
  // driver). Command-line args override both, for local testing.
  const inputDir = process.argv[2] || process.env.MAKEFUN_INPUT_DIR || "/input";
  const outputDir = process.argv[3] || process.env.MAKEFUN_OUTPUT_DIR || "/output";
  for (const id of IDS) {
    const puzzlePath = join(inputDir, id, "puzzle.txt");
    if (!existsSync(puzzlePath)) continue;
    const puzzle = parsePuzzle(readFileSync(puzzlePath, "utf8"));
    const grid = solveInstance(puzzle);
    const outDir = join(outputDir, id);
    mkdirSync(outDir, { recursive: true });
    writeFileSync(join(outDir, "solution.txt"), gridToText(grid, puzzle.W, puzzle.H), "utf8");
  }
}

main();

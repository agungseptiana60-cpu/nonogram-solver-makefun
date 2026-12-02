// Nonogram solver: one program answers a whole set of puzzles in a single run.
// A puzzle is a grid whose row and column clues are run lengths. Every puzzle
// in a set is read from /input/<id>/puzzle.txt and answered in
// /output/<id>/solution.txt, with '#' for a filled cell and '.' for empty.
//
// The solver works in three layers, all deterministic (no clock, no random
// source, so two runs write identical bytes):
//  1. Line solving: for one row or column, a forward/backward dynamic program
//     over its clues finds every cell that is the same in all placements
//     consistent with what is already known. Repeating that over rows and
//     columns, only re-checking lines touched by a change, reaches a fixed
//     point or a contradiction.
//  2. Probing: trying one unknown cell both ways, with line solving after
//     each trial, can prove the cell when one trial contradicts. Probing is
//     done to a fixed point, but only while it keeps paying off.
//  3. Search: when line solving and probing stall, branch on the line with
//     the fewest remaining placements and try each placement in turn,
//     recursing with line solving after every step.
//
// Work is budgeted by counting probes and search nodes, never by the clock,
// so the program always finishes well inside its wall budget: a puzzle it
// cannot finish in its budget is still answered in the required format,
// with its unknown cells left empty, instead of timing the whole run out.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Cell values: 0 unknown, 1 filled, 2 empty.
type Clue = number[];
type Puzzle = { width: number; height: number; rows: Clue[]; cols: Clue[] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): Clue => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

// Solve one line in place: vals holds the current cells, out receives the
// forced cells. Returns 1 on contradiction, 0 otherwise. The forward table
// F[b][i] says the first b blocks fit in the first i cells; the backward
// table B[b][i] says blocks b.. fit from cell i on. A cell can be filled
// only inside some block whose prefix and suffix both fit, and can be empty
// only as a skipped cell or as the separator right after a block.
function solveLine(vals: Uint8Array, clues: Clue, out: Uint8Array): number {
  const n = vals.length;
  const k = clues.length;
  const stride = n + 1;
  const F = new Uint8Array((k + 1) * stride);
  const B = new Uint8Array((k + 1) * stride);
  const emptyPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (vals[i] === 2 ? 1 : 0);
  const blockOk = (s: number, len: number): boolean => emptyPref[s + len] - emptyPref[s] === 0;
  F[0] = 1;
  for (let b = 0; b < k; b++) {
    const len = clues[b]!;
    const base = b * stride;
    const next = (b + 1) * stride;
    for (let i = 0; i <= n; i++) {
      if (!F[base + i]) continue;
      if (i < n && vals[i] !== 1) F[base + i + 1] = 1;
      if (i + len <= n && blockOk(i, len)) {
        const j = i + len;
        if (b === k - 1) F[next + j] = 1;
        else if (j < n && vals[j] !== 1) F[next + j + 1] = 1;
      }
    }
  }
  const kBase = k * stride;
  for (let i = 0; i < n; i++) if (F[kBase + i] && vals[i] !== 1) F[kBase + i + 1] = 1;
  if (!F[kBase + n]) return 1;
  B[k * stride + n] = 1;
  for (let i = n - 1; i >= 0; i--) B[k * stride + i] = vals[i] !== 1 && B[k * stride + i + 1] ? 1 : 0;
  for (let b = k - 1; b >= 0; b--) {
    const len = clues[b]!;
    const base = b * stride;
    const next = (b + 1) * stride;
    for (let i = n; i >= 0; i--) {
      let v = 0;
      if (i < n && vals[i] !== 1 && B[base + i + 1]) v = 1;
      if (i + len <= n && blockOk(i, len)) {
        const j = i + len;
        if (b === k - 1) { if (B[k * stride + j]) v = 1; }
        else if (j < n && vals[j] !== 1 && B[next + j + 1]) v = 1;
      }
      B[base + i] = v;
    }
  }
  for (let i = 0; i < n; i++) out[i] = vals[i];
  for (let p = 0; p < n; p++) {
    if (vals[p] !== 0) continue;
    let canEmpty = 0;
    for (let b = 0; b <= k; b++) {
      if (F[b * stride + p] && B[b * stride + p + 1]) { canEmpty = 1; break; }
    }
    if (!canEmpty) {
      for (let b = 1; b < k; b++) {
        const len = clues[b - 1]!;
        const s = p - len;
        if (s < 0) continue;
        if (!F[(b - 1) * stride + s] || !blockOk(s, len)) continue;
        if (B[b * stride + p + 1]) { canEmpty = 1; break; }
      }
    }
    let canFill = 0;
    for (let b = 0; b < k && !canFill; b++) {
      const len = clues[b]!;
      for (let s = 0; s + len <= n; s++) {
        if (!F[b * stride + s] || !blockOk(s, len)) continue;
        const j = s + len;
        let ok = false;
        if (b === k - 1) ok = !!B[k * stride + j];
        else if (j < n && vals[j] !== 1 && B[(b + 1) * stride + j + 1]) ok = true;
        if (ok && p >= s && p < j) { canFill = 1; break; }
      }
    }
    if (!canFill && !canEmpty) return 1;
    if (!canFill) out[p] = 2;
    else if (!canEmpty) out[p] = 1;
  }
  return 0;
}

function countPlacements(vals: Uint8Array, clues: Clue, cap: number): number {
  const n = vals.length;
  const k = clues.length;
  const emptyPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (vals[i] === 2 ? 1 : 0);
  const ways: Float64Array[] = [];
  for (let b = 0; b <= k; b++) ways.push(new Float64Array(n + 1));
  ways[0]![0] = 1;
  for (let b = 0; b < k; b++) {
    const len = clues[b]!;
    for (let i = 0; i <= n; i++) {
      const w = ways[b]![i]!;
      if (!w) continue;
      if (i < n && vals[i] !== 1) ways[b]![i + 1] = Math.min(cap, ways[b]![i + 1]! + w);
      if (i + len <= n && emptyPref[i + len] - emptyPref[i] === 0) {
        const j = i + len;
        if (b === k - 1) ways[b + 1]![j] = Math.min(cap, ways[b + 1]![j]! + w);
        else if (j < n && vals[j] !== 1) ways[b + 1]![j + 1] = Math.min(cap, ways[b + 1]![j + 1]! + w);
      }
    }
  }
  for (let i = 0; i < n; i++) {
    if (ways[k]![i] && vals[i] !== 1) ways[k]![i + 1] = Math.min(cap, ways[k]![i + 1]! + ways[k]![i]!);
  }
  return ways[k]![n]!;
}

function enumPlacements(vals: Uint8Array, clues: Clue, limit: number): Uint8Array[] {
  const n = vals.length;
  const k = clues.length;
  const res: Uint8Array[] = [];
  const cur = new Uint8Array(n).fill(2);
  const rec = (pos: number, b: number): void => {
    if (res.length >= limit) return;
    if (b === k) {
      for (let i = pos; i < n; i++) if (vals[i] === 1) return;
      res.push(Uint8Array.from(cur));
      return;
    }
    if (pos >= n) return;
    const len = clues[b]!;
    if (pos + len <= n) {
      let ok = true;
      for (let i = pos; i < pos + len; i++) if (vals[i] === 2) { ok = false; break; }
      if (ok) {
        const j = pos + len;
        if (b === k - 1 || (j < n && vals[j] !== 1)) {
          for (let i = pos; i < j; i++) cur[i] = 1;
          if (b !== k - 1) cur[j] = 2;
          rec(b === k - 1 ? j : j + 1, b + 1);
          for (let i = pos; i < Math.min(n, j + 1); i++) cur[i] = 2;
        }
      }
    }
    if (vals[pos] !== 1) { cur[pos] = 2; rec(pos + 1, b); }
  };
  rec(0, 0);
  return res;
}

class Solver {
  p: Puzzle;
  W: number;
  H: number;
  nodes = 0;
  probes = 0;
  constructor(p: Puzzle) { this.p = p; this.W = p.width; this.H = p.height; }
  propagate(grid: Uint8Array, initRows: number[] | null = null, initCols: number[] | null = null): boolean {
    const { W, H, p } = this;
    const qType: number[] = [];
    const qIdx: number[] = [];
    let qHead = 0;
    const inRow = new Uint8Array(H);
    const inCol = new Uint8Array(W);
    const pushRow = (y: number): void => { if (!inRow[y]) { inRow[y] = 1; qType.push(0); qIdx.push(y); } };
    const pushCol = (x: number): void => { if (!inCol[x]) { inCol[x] = 1; qType.push(1); qIdx.push(x); } };
    if (initRows === null) {
      for (let y = 0; y < H; y++) pushRow(y);
      for (let x = 0; x < W; x++) pushCol(x);
    } else {
      for (const y of initRows) pushRow(y);
      for (const x of initCols!) pushCol(x);
    }
    const lineVals = new Uint8Array(Math.max(W, H));
    const lineOut = new Uint8Array(Math.max(W, H));
    while (qHead < qType.length) {
      const isCol = qType[qHead]!;
      const idx = qIdx[qHead]!;
      qHead++;
      if (isCol === 0) inRow[idx] = 0; else inCol[idx] = 0;
      let n: number;
      let clues: Clue;
      if (isCol === 0) {
        n = W; clues = p.rows[idx]!;
        for (let x = 0; x < W; x++) lineVals[x] = grid[idx * W + x]!;
      } else {
        n = H; clues = p.cols[idx]!;
        for (let y = 0; y < H; y++) lineVals[y] = grid[y * W + idx]!;
      }
      if (solveLine(lineVals.subarray(0, n), clues, lineOut.subarray(0, n)) === 1) return false;
      if (isCol === 0) {
        for (let x = 0; x < W; x++) {
          if (lineVals[x] !== lineOut[x]) { grid[idx * W + x] = lineOut[x]!; pushCol(x); }
        }
      } else {
        for (let y = 0; y < H; y++) {
          if (lineVals[y] !== lineOut[y]) { grid[y * W + idx] = lineOut[y]!; pushRow(y); }
        }
      }
    }
    return true;
  }
  isSolved(grid: Uint8Array): boolean {
    for (let i = 0; i < grid.length; i++) if (grid[i] === 0) return false;
    return true;
  }
  unknownCount(grid: Uint8Array): number {
    let c = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === 0) c++;
    return c;
  }
  chooseLine(grid: Uint8Array): { isCol: number; idx: number; count: number; vals: Uint8Array; clues: Clue } | null {
    const { W, H, p } = this;
    type Cand = { isCol: number; idx: number; slack: number };
    const cands: Cand[] = [];
    for (let y = 0; y < H; y++) {
      let unk = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === 0) unk++;
      if (!unk) continue;
      const cl = p.rows[y]!;
      const slack = W - cl.reduce((a, b) => a + b, 0) - (cl.length ? cl.length - 1 : 0);
      cands.push({ isCol: 0, idx: y, slack });
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === 0) unk++;
      if (!unk) continue;
      const cl = p.cols[x]!;
      const slack = H - cl.reduce((a, b) => a + b, 0) - (cl.length ? cl.length - 1 : 0);
      cands.push({ isCol: 1, idx: x, slack });
    }
    cands.sort((a, b) => a.slack - b.slack);
    let best: { isCol: number; idx: number; count: number; vals: Uint8Array; clues: Clue } | null = null;
    for (const c of cands.slice(0, 8)) {
      let vals: Uint8Array;
      let clues: Clue;
      if (c.isCol === 0) {
        vals = new Uint8Array(W);
        for (let x = 0; x < W; x++) vals[x] = grid[c.idx * W + x]!;
        clues = p.rows[c.idx]!;
      } else {
        vals = new Uint8Array(H);
        for (let y = 0; y < H; y++) vals[y] = grid[y * W + c.idx]!;
        clues = p.cols[c.idx]!;
      }
      const cnt = countPlacements(vals, clues, 100000);
      if (cnt > 1 && (!best || cnt < best.count)) best = { isCol: c.isCol, idx: c.idx, count: cnt, vals, clues };
      if (best && best.count === 2) break;
    }
    return best;
  }
  // Probing to a fixed point, driven by a queue instead of repeated full
  // scans. Every unknown cell starts in the queue; a cell is tried both
  // ways, and only a trial that contradicts proves the other value, which
  // is then forced and puts its whole row and column back in the queue.
  // A cell that neither trial contradicts is not tried again unless its
  // row or column changes later, so later rounds cost almost nothing.
  // Returns the number of cells forced. Probing is what cracks the
  // mid-size puzzles: one forced cell there can cascade through line
  // solving to almost the whole grid, while line solving alone leaves
  // nearly every cell unknown.
  probe(grid: Uint8Array, budget: number): number {
    const { W, H } = this;
    let forced = 0;
    const queue: number[] = [];
    const inQueue = new Uint8Array(W * H);
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === 0) { queue.push(i); inQueue[i] = 1; }
    }
    const enqueueRowCol = (x: number, y: number): void => {
      for (let xx = 0; xx < W; xx++) {
        const i = y * W + xx;
        if (grid[i] === 0 && !inQueue[i]) { inQueue[i] = 1; queue.push(i); }
      }
      for (let yy = 0; yy < H; yy++) {
        const i = yy * W + x;
        if (grid[i] === 0 && !inQueue[i]) { inQueue[i] = 1; queue.push(i); }
      }
    };
    let head = 0;
    while (head < queue.length && this.probes < budget) {
      const idx = queue[head]!;
      head++;
      inQueue[idx] = 0;
      if (grid[idx] !== 0) continue;
      const y = Math.floor(idx / W);
      const x = idx % W;
      this.probes++;
      const g1 = grid.slice();
      g1[idx] = 1;
      if (!this.propagate(g1, [y], [x])) {
        grid[idx] = 2;
        forced++;
        this.propagate(grid, [y], [x]);
        enqueueRowCol(x, y);
        continue;
      }
      this.probes++;
      const g2 = grid.slice();
      g2[idx] = 2;
      if (!this.propagate(g2, [y], [x])) {
        grid[idx] = 1;
        forced++;
        this.propagate(grid, [y], [x]);
        enqueueRowCol(x, y);
        continue;
      }
    }
    return forced;
  }
  search(grid: Uint8Array, budget: number): Uint8Array | null {
    this.nodes++;
    if (this.nodes > budget) return null;
    const g = grid.slice();
    if (!this.propagate(g)) return null;
    if (this.isSolved(g)) return g;
    if (this.nodes > budget) return null;
    const best = this.chooseLine(g);
    if (!best) return null;
    if (best.count <= 500) {
      const pls = enumPlacements(best.vals, best.clues, 600);
      for (const pl of pls) {
        const g2 = g.slice();
        if (best.isCol === 0) {
          for (let x = 0; x < this.W; x++) g2[best.idx * this.W + x] = pl[x]!;
        } else {
          for (let y = 0; y < this.H; y++) g2[y * this.W + best.idx] = pl[y]!;
        }
        const r = this.search(g2, budget);
        if (r) return r;
        if (this.nodes > budget) return null;
      }
      return null;
    }
    let cx = 0;
    let cy = 0;
    if (best.isCol === 0) {
      cy = best.idx;
      for (let x = 0; x < this.W; x++) if (g[cy * this.W + x] === 0) { cx = x; break; }
    } else {
      cx = best.idx;
      for (let y = 0; y < this.H; y++) if (g[y * this.W + cx] === 0) { cy = y; break; }
    }
    for (const v of [1, 2]) {
      const g2 = g.slice();
      g2[cy * this.W + cx] = v;
      const r = this.search(g2, budget);
      if (r) return r;
      if (this.nodes > budget) return null;
    }
    return null;
  }
}

// The shared work budget for the whole set, counted in probes and nodes so
// the program's total work is bounded no matter how slow the machine is.
const shared = { probes: 0, nodes: 0, probeCap: 45000, nodeCap: 4000 };

function solveOne(p: Puzzle): Uint8Array {
  const solver = new Solver(p);
  const grid = new Uint8Array(p.width * p.height);
  solver.propagate(grid);
  if (solver.isSolved(grid)) return grid;
  const cells = p.width * p.height;
  // Mid-size puzzles (about 40-50 a side) are the ones probing cracks:
  // line solving leaves them almost untouched, but probing forces a few
  // dozen cells and each force cascades. Small puzzles need no probing
  // (branching finishes them in a handful of nodes), and the largest
  // puzzles resist probing almost entirely, so probing them would only
  // burn the shared budget - they get a short search instead and are
  // answered partially if it fails.
  let nodeBudget = 600;
  if (cells >= 800 && cells < 2500 && shared.probes < shared.probeCap) {
    const probeBudget = Math.min(shared.probeCap, shared.probes + 20000);
    solver.probes = shared.probes;
    solver.probe(grid, probeBudget);
    shared.probes = solver.probes;
    if (solver.isSolved(grid)) return grid;
    nodeBudget = 400;
  } else if (cells >= 2500) {
    nodeBudget = 30;
  }
  const beforeNodes = shared.nodes;
  const r = solver.search(grid, nodeBudget);
  shared.nodes += solver.nodes - beforeNodes;
  if (r) return r;
  // Unsolved in budget: answer every cell in the required format anyway,
  // leaving the unknowns empty. That scores nothing on this instance but
  // keeps the run valid and inside its wall budget.
  const out = grid.slice();
  for (let i = 0; i < out.length; i++) if (out[i] === 0) out[i] = 2;
  return out;
}

const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(inputDir).sort()) {
  const p = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
  const sol = solveOne(p);
  const rows: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let line = '';
    for (let x = 0; x < p.width; x++) line += sol[y * p.width + x] === 1 ? '#' : '.';
    rows.push(line);
  }
  mkdirSync(join(outputDir, id), { recursive: true });
  writeFileSync(join(outputDir, id, 'solution.txt'), rows.join('\n') + '\n');
}

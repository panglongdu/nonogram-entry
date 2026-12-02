// Nonogram solver: exact line solving by dynamic programming, propagation to a
// fixed point, full cell probing, and deterministic depth-first search with a
// work budget (counted in line solves, never the wall clock), so two runs
// write the same bytes.
//
// Input:  /input/<id>/puzzle.txt — "<width> <height>", then one line of block
// lengths per row (top to bottom), then one per column (left to right);
// an empty line's clue is "0".
// Output: /output/<id>/solution.txt — one line per row, '#' filled, '.' empty.
// Every instance is answered in the stated format even if the search runs out
// of budget (unknown cells written as '.'): a wrong grid scores 0 for that
// instance, but the other nine are unaffected.
//
// Why this shape: the puzzles are random planted grids at density ~0.5,
// filtered so line solving alone cannot finish them, and each instance is
// all-or-nothing. Cell probing — trying every unknown cell both ways and
// keeping what all trials agree on — is what cracks the mid-size puzzles:
// it derives far more per node than branching on a whole line's placements,
// which explodes on these densities. Probing is charged against the same
// work budget, so a hard puzzle degrades to its partial grid instead of
// eating the whole set's wall.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  return { width: width!, height: height!, rows, cols };
}

/**
 * Scratch buffers reused by every line solve of one puzzle, so the hot path
 * allocates nothing. Sized for the puzzle's longest line and longest clue.
 */
interface Scratch {
  preF: Int32Array;
  preE: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  canEmpty: Uint8Array;
  cover: Int32Array;
  stride: number;
}

function makeScratch(maxLen: number, maxBlocks: number): Scratch {
  const stride = maxLen + 1;
  return {
    preF: new Int32Array(maxLen + 1),
    preE: new Int32Array(maxLen + 1),
    fwd: new Uint8Array((maxBlocks + 1) * stride),
    bwd: new Uint8Array((maxBlocks + 1) * stride),
    canEmpty: new Uint8Array(maxLen),
    cover: new Int32Array(maxLen + 1),
    stride,
  };
}

/**
 * Solve one line exactly: every placement of the clue's blocks that fits the
 * line's known cells is considered; cells all placements agree on are written
 * to `out` (FILLED / EMPTY / UNKNOWN). Returns false when no placement fits.
 *
 * Two feasibility tables: fwd[j][i] says blocks 0..j-1 fit inside [0, i),
 * bwd[j][i] says blocks j..k-1 fit inside [i, L). A cell can be empty when
 * some split puts it outside every block; it can be filled when some block
 * placement covers it. Prefix sums over the known FILLED / EMPTY cells make
 * each range test O(1).
 */
function solveLine(
  line: Int8Array,
  clue: number[],
  out: Int8Array,
  s: Scratch,
): boolean {
  const L = line.length;
  const k = clue.length;
  const { preF, preE, fwd, bwd, canEmpty, cover, stride: W } = s;
  // The tables are reused across calls: cells the loops below never write
  // (fwd[j][0] and bwd[j][L]) must be zeroed, or stale values from a
  // previous line would read as feasible placements.
  fwd.fill(0, 0, (k + 1) * W);
  bwd.fill(0, 0, (k + 1) * W);
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i]! + (line[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i]! + (line[i] === EMPTY ? 1 : 0);
  }
  const noF = (a: number, b: number): boolean => preF[b]! - preF[a]! === 0;
  const noE = (a: number, b: number): boolean => preE[b]! - preE[a]! === 0;

  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const st = i - len;
        if (st >= 0 && noE(st, i)) {
          if (j === 1) ok = fwd[st] === 1;
          else ok = st >= 1 && line[st - 1] !== FILLED && fwd[(j - 1) * W + st - 1] === 1;
        }
      }
      fwd[j * W + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W + L] !== 1) return false;

  for (let i = 0; i <= L; i++) bwd[k * W + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noE(i, e)) {
          if (j === k - 1) ok = bwd[k * W + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
        }
      }
      bwd[j * W + i] = ok ? 1 : 0;
    }
  }

  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  for (let c = 0; c <= L; c++) cover[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let st = 0; st + len <= L; st++) {
      if (!noE(st, st + len)) continue;
      const left =
        j === 0
          ? fwd[st] === 1
          : st >= 1 && line[st - 1] !== FILLED && fwd[j * W + st - 1] === 1;
      if (!left) continue;
      const e = st + len;
      const right =
        j === k - 1
          ? bwd[k * W + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
      if (!right) continue;
      cover[st] = cover[st]! + 1;
      cover[e] = cover[e]! - 1;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += cover[c]!;
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

type Status = 'solved' | 'stuck' | 'contradiction';

interface Work {
  calls: number;
  limit: number;
}

/** Whether a fully known line's filled runs are exactly its clue. */
function lineMatches(line: Int8Array, clue: number[]): boolean {
  let j = 0;
  let run = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === FILLED) run++;
    else if (run > 0) {
      if (j >= clue.length || clue[j] !== run) return false;
      j++;
      run = 0;
    }
  }
  if (run > 0) {
    if (j >= clue.length || clue[j] !== run) return false;
    j++;
  }
  return j === clue.length;
}

/**
 * Line solving to a fixed point on `grid` (changed in place). Only lines
 * flagged dirty are revisited; a line that changes marks the crossing lines
 * dirty, and a fully known dirty line is re-checked against its clue (a
 * placement may have overwritten its cells since it was last checked).
 * Returns 'solved' when no cell is unknown, 'contradiction' when a line has
 * no fitting placement, 'stuck' otherwise (or when the work budget runs out).
 */
function propagate(
  p: Puzzle,
  grid: Int8Array,
  work: Work,
  s: Scratch,
  dirtyRows: Uint8Array,
  dirtyCols: Uint8Array,
): Status {
  const { width: W, height: H } = p;
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!dirtyRows[y]) continue;
      dirtyRows[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x]!;
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        if (!lineMatches(rowBuf, p.rows[y]!)) return 'contradiction';
        continue;
      }
      if (++work.calls > work.limit) return 'stuck';
      if (!solveLine(rowBuf, p.rows[y]!, rowOut, s)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x]!;
          dirtyCols[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!dirtyCols[x]) continue;
      dirtyCols[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x]!;
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        if (!lineMatches(colBuf, p.cols[x]!)) return 'contradiction';
        continue;
      }
      if (++work.calls > work.limit) return 'stuck';
      if (!solveLine(colBuf, p.cols[x]!, colOut, s)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y]!;
          dirtyRows[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return 'stuck';
  }
  return verify(p, grid) ? 'solved' : 'contradiction';
}

/** Dirty flags for every line. */
function allDirty(p: Puzzle): [Uint8Array, Uint8Array] {
  return [new Uint8Array(p.height).fill(1), new Uint8Array(p.width).fill(1)];
}

/** Whether a grid with no unknown cell satisfies every clue. */
function verify(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = p;
  const clueOf = (cells: Int8Array): number[] => {
    const out: number[] = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), p.rows[y]!)) return false;
  }
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
    if (!same(clueOf(col), p.cols[x]!)) return false;
  }
  return true;
}

/**
 * Probing on `grid` (changed in place): after propagation, unknown cells are
 * tried filled and empty on a copy, propagating each trial from just the
 * trial cell's row and column; a value that contradicts is ruled out (the
 * other trial's grid, propagation included, is kept), and cells both trials
 * agree on are set. Repeats until a full pass moves nothing. Returns the
 * settled status.
 *
 * On large grids a full pass would try thousands of cells, two propagations
 * each, so a pass only probes the most constrained cells: the ones on the
 * lines (rows or columns) with the fewest unknown cells. Small grids probe
 * every unknown cell.
 */
function probe(p: Puzzle, grid: Int8Array, work: Work, s: Scratch): Status {
  const { width: W, height: H } = p;
  const [dr, dc] = allDirty(p);
  let status = propagate(p, grid, work, s, dr, dc);
  if (status !== 'stuck') return status;
  const CANDIDATES = 384;
  for (let moved = true; moved; ) {
    moved = false;
    // Rank unknown cells by the most constrained line through them.
    const rowUnknown = new Int32Array(H);
    const colUnknown = new Int32Array(W);
    let unknownTotal = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          rowUnknown[y]++;
          colUnknown[x]++;
          unknownTotal++;
        }
      }
    }
    let cells: number[] = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) cells.push(i);
    }
    if (unknownTotal > 2500) {
      // A full pass would try thousands of cells, two propagations each, so
      // only the most constrained cells are probed; smaller grids probe
      // every unknown cell, which is what cracks the mid-size puzzles.
      cells.sort((a, b) => {
        const sa = Math.min(rowUnknown[(a / W) | 0]!, colUnknown[a % W]!);
        const sb = Math.min(rowUnknown[(b / W) | 0]!, colUnknown[b % W]!);
        return sa - sb || a - b;
      });
      cells = cells.slice(0, CANDIDATES);
    }
    for (const cell of cells) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work.calls > work.limit) return 'stuck';
      const y = (cell / W) | 0;
      const x = cell % W;
      const trials: (Int8Array | null)[] = [null, null];
      const statuses: Status[] = ['stuck', 'stuck'];
      for (let t = 0; t < 2; t++) {
        const g = grid.slice();
        g[cell] = t === 0 ? FILLED : EMPTY;
        const tdr = new Uint8Array(H);
        const tdc = new Uint8Array(W);
        tdr[y] = 1;
        tdc[x] = 1;
        const st = propagate(p, g, work, s, tdr, tdc);
        statuses[t] = st;
        trials[t] = st === 'contradiction' ? null : g;
        if (st === 'solved') {
          grid.set(g);
          return 'solved';
        }
      }
      if (statuses[0] === 'contradiction' && statuses[1] === 'contradiction') {
        return 'contradiction';
      }
      if (statuses[0] === 'contradiction' || statuses[1] === 'contradiction') {
        grid.set(trials[statuses[0] === 'contradiction' ? 1 : 0]!);
        moved = true;
        continue;
      }
      let changed = false;
      const a = trials[0]!;
      const b = trials[1]!;
      const cdr = new Uint8Array(H);
      const cdc = new Uint8Array(W);
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a[i] !== UNKNOWN && a[i] === b[i]) {
          grid[i] = a[i]!;
          cdr[(i / W) | 0] = 1;
          cdc[i % W] = 1;
          changed = true;
        }
      }
      if (changed) {
        status = propagate(p, grid, work, s, cdr, cdc);
        if (status !== 'stuck') return status;
        moved = true;
      }
    }
  }
  return 'stuck';
}

/** Copy one line of a grid into `buf` (length = the line's length). */
function readLine(p: Puzzle, grid: Int8Array, row: boolean, index: number, buf: Int8Array): void {
  const { width: W } = p;
  if (row) {
    for (let x = 0; x < W; x++) buf[x] = grid[index * W + x]!;
  } else {
    for (let y = 0; y < p.height; y++) buf[y] = grid[y * W + index]!;
  }
}

/** Write a placement mask into a grid line. */
function applyPlacement(
  grid: Int8Array,
  p: Puzzle,
  row: boolean,
  index: number,
  mask: bigint,
): void {
  const { width: W } = p;
  const len = row ? W : p.height;
  for (let i = 0; i < len; i++) {
    const v = (mask >> BigInt(i)) & 1n ? FILLED : EMPTY;
    if (row) grid[index * W + i] = v;
    else grid[i * W + index] = v;
  }
}

/**
 * Count the placements of a line's blocks that fit its known cells, capped at
 * `cap + 1` (a count above the cap is reported as cap + 1). Uses the forward
 * table with counts instead of booleans.
 */
function countPlacements(
  line: Int8Array,
  clue: number[],
  cap: number,
  s: Scratch,
): number {
  const L = line.length;
  const k = clue.length;
  const { preF, preE, fwd, stride: W } = s;
  fwd.fill(0, 0, (k + 1) * W);
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i]! + (line[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i]! + (line[i] === EMPTY ? 1 : 0);
  }
  const noF = (a: number, b: number): boolean => preF[b]! - preF[a]! === 0;
  const noE = (a: number, b: number): boolean => preE[b]! - preE[a]! === 0;
  const add = (a: number, b: number): number => {
    const v = a + b;
    return v > cap ? cap + 1 : v;
  };
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v = add(v, fwd[j * W + i - 1]!);
      const st = i - len;
      if (st >= 0 && noE(st, i)) {
        if (j === 1) v = add(v, fwd[st]!);
        else if (st >= 1 && line[st - 1] !== FILLED) v = add(v, fwd[(j - 1) * W + st - 1]!);
      }
      fwd[j * W + i] = v;
    }
  }
  return fwd[k * W + L]!;
}

/**
 * Enumerate a line's placements (each a BigInt mask of filled cells, bit c =
 * cell c) that fit its known cells, in order of increasing block starts,
 * stopping after `cap` placements. Returns null when there are more than cap.
 */
function listPlacements(
  line: Int8Array,
  clue: number[],
  cap: number,
): bigint[] | null {
  const L = line.length;
  const out: bigint[] = [];
  let over = false;
  const rec = (j: number, pos: number, mask: bigint): void => {
    if (over) return;
    if (j === clue.length) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      out.push(mask);
      if (out.length > cap) over = true;
      return;
    }
    const len = clue[j]!;
    let rest = 0;
    for (let t = j + 1; t < clue.length; t++) rest += clue[t]! + 1;
    for (let st = pos; st + len + rest <= L; st++) {
      if (st > pos) {
        let bad = false;
        for (let i = pos; i < st; i++) if (line[i] === FILLED) bad = true;
        if (bad) break;
      }
      let bad = false;
      for (let i = st; i < st + len; i++) if (line[i] === EMPTY) bad = true;
      if (bad) continue;
      let m = mask;
      for (let i = st; i < st + len; i++) m |= 1n << BigInt(i);
      rec(j + 1, st + len + 1, m);
      if (over) return;
    }
  };
  rec(0, 0, 0n);
  return over ? null : out;
}

/** The unsolved line with the fewest consistent placements (capped). */
function pickMinLine(
  p: Puzzle,
  grid: Int8Array,
  work: Work,
  s: Scratch,
  cap: number,
): { row: boolean; index: number; count: number } | null {
  const { width: W, height: H } = p;
  const buf = new Int8Array(Math.max(W, H));
  let bestRow = true;
  let bestIndex = -1;
  let bestCount = Infinity;
  const scan = (row: boolean, index: number, len: number): void => {
    readLine(p, grid, row, index, buf);
    let n = 0;
    for (let i = 0; i < len; i++) if (buf[i] === UNKNOWN) n++;
    if (n === 0) return;
    const c = countPlacements(
      buf.subarray(0, len),
      row ? p.rows[index]! : p.cols[index]!,
      cap,
      s,
    );
    work.calls++;
    if (c > 0 && c < bestCount) {
      bestCount = c;
      bestRow = row;
      bestIndex = index;
    }
  };
  for (let y = 0; y < H; y++) {
    scan(true, y, W);
    if (bestCount <= 2) break;
  }
  if (bestCount > 2) {
    for (let x = 0; x < W; x++) {
      scan(false, x, H);
      if (bestCount <= 2) break;
    }
  }
  return bestIndex < 0 ? null : { row: bestRow, index: bestIndex, count: bestCount };
}

/**
 * Line probing on `grid` (changed in place): take the unsolved line with the
 * fewest consistent placements and try each of its placements on a copy,
 * propagating each. Placements that contradict are ruled out; cells every
 * surviving placement agrees on are set. Repeats while a round sets a cell,
 * up to `rounds` rounds. Returns the settled status. This is far cheaper
 * than cell probing on large grids (one line's placements, not thousands of
 * cells), and it is what prunes lines cell probing cannot afford to try.
 */
function lineProbe(
  p: Puzzle,
  grid: Int8Array,
  work: Work,
  s: Scratch,
  rounds: number,
): Status {
  const { width: W, height: H } = p;
  const buf = new Int8Array(Math.max(W, H));
  for (let round = 0; round < rounds; round++) {
    if (work.calls > work.limit) return 'stuck';
    const best = pickMinLine(p, grid, work, s, 256);
    if (!best) return 'stuck';
    const { row: bestRow, index: bestIndex } = best;
    const len = bestRow ? W : H;
    readLine(p, grid, bestRow, bestIndex, buf);
    const placements = listPlacements(
      buf.subarray(0, len),
      bestRow ? p.rows[bestIndex]! : p.cols[bestIndex]!,
      256,
    );
    if (!placements || placements.length <= 1) return 'stuck';
    const survivors: Int8Array[] = [];
    for (const mask of placements) {
      const g = grid.slice();
      applyPlacement(g, p, bestRow, bestIndex, mask);
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      if (bestRow) {
        dr[bestIndex] = 1;
        for (let x = 0; x < W; x++) dc[x] = 1;
      } else {
        dc[bestIndex] = 1;
        for (let y = 0; y < H; y++) dr[y] = 1;
      }
      const status = propagate(p, g, work, s, dr, dc);
      if (status === 'contradiction') continue;
      if (status === 'solved') {
        grid.set(g);
        return 'solved';
      }
      if (work.calls > work.limit) return 'stuck';
      survivors.push(g);
    }
    if (survivors.length === 0) return 'contradiction';
    let changed = false;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const v = survivors[0]![i];
      if (v === UNKNOWN) continue;
      let agree = true;
      for (let t = 1; t < survivors.length; t++) {
        if (survivors[t]![i] !== v) {
          agree = false;
          break;
        }
      }
      if (agree) {
        grid[i] = v;
        changed = true;
      }
    }
    if (!changed) return 'stuck';
    const [dr, dc] = allDirty(p);
    const status = propagate(p, grid, work, s, dr, dc);
    if (status !== 'stuck') return status;
  }
  return 'stuck';
}

/** The unknown cell to branch on: the first unknown cell of the line (row or column) with the fewest unknown cells. */
function branchCell(p: Puzzle, grid: Int8Array): number {
  const { width: W, height: H } = p;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

/** Count unknown cells in a grid. */
function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

/**
 * Solve one puzzle: probe to a fixed point, then depth-first search, probing
 * at every node. Returns the solved grid, or the best partial grid when the
 * work budget runs out.
 */
function solve(p: Puzzle, work: Work, s: Scratch): Int8Array {
  const grid = new Int8Array(p.width * p.height);
  const visit = (g: Int8Array): Int8Array | null => {
    if (work.calls > work.limit) return null;
    let status = probe(p, g, work, s);
    if (work.calls > work.limit) return null;
    if (status === 'contradiction') return null;
    if (status === 'solved') return g;
    // Line probing prunes whole lines cell probing cannot afford on large
    // grids; when it sets a cell, cell probing runs again on the result.
    for (let round = 0; round < 4; round++) {
      const before = countUnknown(g);
      status = lineProbe(p, g, work, s, 3);
      if (work.calls > work.limit) return null;
      if (status === 'contradiction') return null;
      if (status === 'solved') return g;
      if (countUnknown(g) === before) break;
      status = probe(p, g, work, s);
      if (work.calls > work.limit) return null;
      if (status === 'contradiction') return null;
      if (status === 'solved') return g;
    }
    // Branch on a whole line when the most constrained line has few
    // placements: one placement fixes the entire line, which prunes far
    // harder than a single cell. Otherwise fall back to a single cell.
    const minLine = pickMinLine(p, g, work, s, 16);
    if (minLine && minLine.count <= 16) {
      const { width: W, height: H } = p;
      const buf = new Int8Array(Math.max(W, H));
      const len = minLine.row ? W : H;
      readLine(p, g, minLine.row, minLine.index, buf);
      const placements = listPlacements(
        buf.subarray(0, len),
        minLine.row ? p.rows[minLine.index]! : p.cols[minLine.index]!,
        16,
      );
      if (placements) {
        for (const mask of placements) {
          const next = g.slice();
          applyPlacement(next, p, minLine.row, minLine.index, mask);
          const found = visit(next);
          if (found) return found;
          if (work.calls > work.limit) return null;
        }
        return null;
      }
    }
    const cell = branchCell(p, g);
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const next = g.slice();
      next[cell] = v;
      const found = visit(next);
      if (found) return found;
      if (work.calls > work.limit) return null;
    }
    return null;
  };
  return visit(grid) ?? grid;
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// One work budget for the whole set, counted in line solves: the instances
// are solved in id order and share it, so a single hard puzzle cannot eat
// the whole wall and leave the rest unanswered. Each instance also has its
// own cap, so the four large ones split the remaining budget instead of the
// first one taking it all. At ~23k line solves a second locally, 900k calls
// is roughly 40 seconds — inside the 60-second wall with margin for a
// slower sandbox.
const work: Work = { calls: 0, limit: 900000 };
const GLOBAL_LIMIT = 900000;
const PER_INSTANCE_LIMIT = 220000;

for (const id of readdirSync(INPUT).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const maxLen = Math.max(puzzle.width, puzzle.height);
  const maxBlocks = Math.max(
    ...puzzle.rows.map((r) => r.length),
    ...puzzle.cols.map((c) => c.length),
  );
  const scratch = makeScratch(maxLen, maxBlocks);
  work.limit = Math.min(GLOBAL_LIMIT, work.calls + PER_INSTANCE_LIMIT);
  const grid = solve(puzzle, work, scratch);
  work.limit = GLOBAL_LIMIT;
  const lines: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    lines.push(row);
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), lines.join('\n') + '\n');
}

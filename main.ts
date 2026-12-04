// Nonogram solver — exact line solving (dynamic programming) iterated to a
// fixed point, exact single-cell probing, belief-propagation decimation
// with probe verification, and deterministic backtracking search.
//
// Approach (original work):
//  * Each row/column is solved exactly with a forward/backward DP over its
//    block clues: a cell is forced filled/empty when it takes that value in
//    every placement consistent with the cells already known. A capped DP
//    count of each line's completions is kept alongside.
//  * Lines are re-solved only when a crossing line changed one of their
//    cells (dirty queue), until no line changes any more.
//  * Exact probing: try a cell both ways with full propagation; if one
//    way contradicts, the other is forced. This also detects a poisoned
//    state (both ways contradict), which is how a wrong decimation pin
//    is caught: belief propagation can be confidently wrong, and a
//    poisoned decimation snapshot is skipped in favour of an earlier one.
//  * Decimation runs under two belief-propagation configs (12 and 40
//    iterations); each round's snapshot is probe-verified before the
//    exact DFS is attempted on it, latest snapshot first.
//  * If cells are still unknown, branch: pick the undecided line with the
//    fewest completions. When it has few completions (<= 32) branch over
//    whole-line placements; otherwise branch on the single cell whose
//    exact DP marginals are most balanced, majority value first.
//  * Search is in place with a trail (cells only ever go unknown -> known,
//    so undo is just resetting trailed cells), and is budgeted by node
//    count, never by wall time, so two runs produce byte-identical output.
//    No clock, no randomness, no environment reads, no network. Fixed
//    iteration order everywhere.
//
// Input:  /input/<id>/puzzle.txt  ("W H", H row clues, W column clues,
//         an empty clue is "0"; overridable with MAKEFUN_INPUT_DIR).
// Output: /output/<id>/solution.txt, one line per row of '#' / '.'.
//         (Overridable with MAKEFUN_OUTPUT_DIR.)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Cap for DP completion counts. Large enough that the "fewest completions"
// ordering and the marginal ratios stay meaningful; small enough that
// products of two capped counts stay exact in a double.
const COUNT_CAP = 1e12;
// Branch over whole-line placements only when the line has at most this
// many completions; otherwise branch on a single balanced cell.
const LINE_BRANCH_MAX = 32;
// How many completions to enumerate when sampling is not needed (the
// enumeration itself is capped by the count check above).
const ENUM_CAP = 64;

// ---------------------------------------------------------------------------
// Per-line DP machinery. One instance is reused for every line of a puzzle;
// its scratch tables are sized for the puzzle's longest line / most blocks.
// F[i][j]: first j blocks can be placed inside cells [0..i), every cell of
//   [0..i) not covered by a block being known non-filled.
// G[i][j]: blocks j..k-1 can be placed inside cells [i..n).
// C[i][j]: number of ways (capped) to place the first j blocks in [0..i).
// C2[i][j]: number of ways (capped) to place blocks j..k-1 in [i..n).
// Indexing is flat: i * stride + j, stride = maxK + 1.
// ---------------------------------------------------------------------------
class LineDP {
  constructor(maxN, maxK) {
    this.maxN = maxN;
    this.maxK = maxK;
    this.stride = maxK + 1;
    const size = (maxN + 1) * (maxK + 1);
    this.F = new Uint8Array(size);
    this.G = new Uint8Array(size);
    this.C = new Float64Array(size);
    this.C2 = new Float64Array(size);
    this.Fw = new Float64Array(size);
    this.Bw = new Float64Array(size);
    this.prefE = new Int32Array(maxN + 1);
    this.diff = new Int32Array(maxN + 1);
    this.forced = new Int8Array(maxN);
    this.vals = new Int8Array(maxN);
  }

  // No known-empty cell in vals[a..b).
  blockOk(a, b) {
    return this.prefE[b] - this.prefE[a] === 0;
  }

  buildPref(vals, n) {
    const p = this.prefE;
    p[0] = 0;
    for (let i = 0; i < n; i++) p[i + 1] = p[i] + (vals[i] === EMPTY ? 1 : 0);
  }

  // Fill F, G, C and C2 for this line in one forward + one backward pass.
  // Returns false when no placement fits. After a true return, C holds the
  // (capped) forward completion counts and C2 the suffix counts, so the
  // total count is C[n][k] and balancedCell can run without another pass.
  fillFG(vals, n, clues, k) {
    const F = this.F;
    const G = this.G;
    const C = this.C;
    const C2 = this.C2;
    const s = this.stride;
    this.buildPref(vals, n);
    F[0] = 1;
    C[0] = 1;
    for (let j = 1; j <= k; j++) {
      F[j] = 0;
      C[j] = 0;
    }
    for (let i = 1; i <= n; i++) {
      const gapOk = vals[i - 1] !== FILLED;
      F[i * s] = gapOk && F[(i - 1) * s] ? 1 : 0;
      C[i * s] = gapOk ? C[(i - 1) * s] : 0;
      for (let j = 1; j <= k; j++) {
        let v = 0;
        let cnt = 0;
        if (gapOk && F[(i - 1) * s + j]) v = 1;
        if (gapOk) cnt = C[(i - 1) * s + j];
        const b = clues[j - 1];
        if (i >= b && this.blockOk(i - b, i) && (i - b === 0 || vals[i - b - 1] !== FILLED)) {
          const prev = i - b - 1;
          const base = prev < 0 ? (j - 1 === 0 ? 1 : 0) : F[prev * s + j - 1];
          if (base) v = 1;
          const baseCnt = prev < 0 ? (j - 1 === 0 ? 1 : 0) : C[prev * s + j - 1];
          cnt += baseCnt;
        }
        F[i * s + j] = v;
        C[i * s + j] = cnt > COUNT_CAP ? COUNT_CAP : cnt;
      }
    }
    if (!F[n * s + k]) return false;
    G[n * s + k] = 1;
    C2[n * s + k] = 1;
    for (let j = 0; j < k; j++) {
      G[n * s + j] = 0;
      C2[n * s + j] = 0;
    }
    for (let i = n - 1; i >= 0; i--) {
      const gapOk = vals[i] !== FILLED;
      G[i * s + k] = gapOk && G[(i + 1) * s + k] ? 1 : 0;
      C2[i * s + k] = gapOk ? C2[(i + 1) * s + k] : 0;
      for (let j = k - 1; j >= 0; j--) {
        let v = 0;
        let cnt = 0;
        if (gapOk && G[(i + 1) * s + j]) v = 1;
        if (gapOk) cnt = C2[(i + 1) * s + j];
        const b = clues[j];
        if (i + b <= n && this.blockOk(i, i + b)) {
          const e = i + b;
          if (e === n) {
            if (j + 1 === k) {
              v = 1;
              cnt += 1;
            }
          } else if (vals[e] !== FILLED && G[(e + 1) * s + j + 1]) {
            v = 1;
            cnt += C2[(e + 1) * s + j + 1];
          }
        }
        G[i * s + j] = v;
        C2[i * s + j] = cnt > COUNT_CAP ? COUNT_CAP : cnt;
      }
    }
    return true;
  }

  // Total (capped) completions after fillFG ran for this line.
  totalCount(n, k) {
    return this.C[n * this.stride + k];
  }

  // Using the F/G tables just built, work out each cell's forced value into
  // this.forced (UNKNOWN / FILLED / EMPTY). Returns false on contradiction.
  // O(n*k): a cell can be empty iff some split point works; a cell can be
  // filled iff some block placement covers it (difference array over all
  // feasible block placements).
  forcedFromFG(vals, n, clues, k) {
    const F = this.F;
    const G = this.G;
    const s = this.stride;
    const forced = this.forced;
    const diff = this.diff;
    for (let i = 0; i <= n; i++) diff[i] = 0;
    for (let j = 0; j < k; j++) {
      const b = clues[j];
      for (let st = 0; st + b <= n; st++) {
        if (!this.blockOk(st, st + b)) continue;
        let before;
        if (j === 0) {
          before = F[st * s] === 1;
        } else {
          before = st > 0 && vals[st - 1] !== FILLED && F[(st - 1) * s + j] === 1;
        }
        if (!before) continue;
        const e = st + b;
        let after;
        if (e === n) {
          after = j + 1 === k;
        } else {
          after = vals[e] !== FILLED && G[(e + 1) * s + j + 1] === 1;
        }
        if (!after) continue;
        diff[st]++;
        diff[e]--;
      }
    }
    let running = 0;
    for (let c = 0; c < n; c++) {
      running += diff[c];
      const canFill = running > 0;
      let canEmpty = false;
      if (vals[c] !== FILLED) {
        for (let j = 0; j <= k; j++) {
          if (F[c * s + j] && G[(c + 1) * s + j]) {
            canEmpty = true;
            break;
          }
        }
      }
      if (vals[c] === FILLED && !canFill) return false;
      if (vals[c] === EMPTY && !canEmpty) return false;
      if (vals[c] === UNKNOWN && !canEmpty && !canFill) return false;
      forced[c] = canFill && !canEmpty ? FILLED : !canFill && canEmpty ? EMPTY : UNKNOWN;
    }
    return true;
  }

  // Capped number of completions of this line (needs only prefE + C).
  countLine(vals, n, clues, k) {
    const C = this.C;
    const s = this.stride;
    this.buildPref(vals, n);
    C[0] = 1;
    for (let j = 1; j <= k; j++) C[j] = 0;
    for (let i = 1; i <= n; i++) {
      C[i * s] = vals[i - 1] !== FILLED ? C[(i - 1) * s] : 0;
      for (let j = 1; j <= k; j++) {
        let v = vals[i - 1] !== FILLED ? C[(i - 1) * s + j] : 0;
        const b = clues[j - 1];
        if (i >= b && this.blockOk(i - b, i) && (i - b === 0 || vals[i - b - 1] !== FILLED)) {
          const prev = i - b - 1;
          v += prev < 0 ? (j - 1 === 0 ? 1 : 0) : C[prev * s + j - 1];
        }
        C[i * s + j] = v > COUNT_CAP ? COUNT_CAP : v;
      }
    }
    return C[n * s + k];
  }

  // Enumerate up to `cap` completions of this line (F/G must be current for
  // it). Each completion is an Int8Array of length n (FILLED/EMPTY).
  // Deterministic: block starts tried in ascending order.
  enumerate(vals, n, clues, k, cap) {
    const out = [];
    const starts = [];
    const F = this.F;
    const G = this.G;
    const s = this.stride;
    const self = this;
    function rec(j, minS) {
      if (out.length >= cap) return;
      if (j === k) {
        const line = new Int8Array(n).fill(EMPTY);
        for (let t = 0; t < k; t++) {
          const st = starts[t];
          for (let c = st; c < st + clues[t]; c++) line[c] = FILLED;
        }
        out.push(line);
        return;
      }
      const b = clues[j];
      for (let st = minS; st + b <= n; st++) {
        if (out.length >= cap) return;
        if (!self.blockOk(st, st + b)) continue;
        let before;
        if (j === 0) {
          before = F[st * s] === 1;
        } else {
          before = st > 0 && vals[st - 1] !== FILLED && F[(st - 1) * s + j] === 1;
        }
        if (!before) continue;
        const e = st + b;
        let after;
        if (e === n) {
          after = j + 1 === k;
        } else {
          after = vals[e] !== FILLED && G[(e + 1) * s + j + 1] === 1;
        }
        if (!after) continue;
        starts.push(st);
        rec(j + 1, e + 1);
        starts.pop();
      }
    }
    rec(0, 0);
    return out;
  }

  // For the most balanced undecided cell of this line, return
  // { cell, fillWays, emptyWays } using exact DP marginals (C and C2).
  // fillFG must have run for this line (C/C2 current).
  balancedCell(vals, n, clues, k) {
    const C = this.C;
    const C2 = this.C2;
    const s = this.stride;
    let bestCell = -1;
    let bestDiff = Infinity;
    let bestFill = 0;
    let bestEmpty = 0;
    for (let c = 0; c < n; c++) {
      if (vals[c] !== UNKNOWN) continue;
      let emptyWays = 0;
      for (let j = 0; j <= k; j++) {
        emptyWays += C[c * s + j] * C2[(c + 1) * s + j];
        if (emptyWays > COUNT_CAP) emptyWays = COUNT_CAP;
      }
      let fillWays = 0;
      for (let j = 0; j < k; j++) {
        const b = clues[j];
        const sMin = Math.max(0, c - b + 1);
        const sMax = Math.min(c, n - b);
        for (let st = sMin; st <= sMax; st++) {
          if (!this.blockOk(st, st + b)) continue;
          let before;
          if (j === 0) {
            before = C[st * s];
          } else {
            before = st > 0 && vals[st - 1] !== FILLED ? C[(st - 1) * s + j] : 0;
          }
          if (!before) continue;
          const e = st + b;
          let after;
          if (e === n) {
            after = j + 1 === k ? 1 : 0;
          } else {
            after = vals[e] !== FILLED ? C2[(e + 1) * s + j + 1] : 0;
          }
          fillWays += before * after;
          if (fillWays > COUNT_CAP) fillWays = COUNT_CAP;
        }
      }
      const diff = Math.abs(fillWays - emptyWays);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestCell = c;
        bestFill = fillWays;
        bestEmpty = emptyWays;
      }
    }
    return { cell: bestCell, fillWays: bestFill, emptyWays: bestEmpty };
  }

  // Weighted marginals: P(cell filled) for every cell under the line clue,
  // where a[i] is the weight of cell i being filled and b[i] the weight of
  // it being empty (pins are folded into the weights: a pinned-filled cell
  // has b = 0, a pinned-empty cell has a = 0). Plain doubles; weights are
  // clamped to [1e-4, 1] by the caller so products stay representable.
  // Fills out[i] with P(filled) in [0, 1] (0.5 when the total weight is 0).
  weightedMarginals(n, clues, k, a, b, out) {
    const Fw = this.Fw;
    const Bw = this.Bw;
    const s = this.stride;
    Fw[0] = 1;
    for (let j = 1; j <= k; j++) Fw[j] = 0;
    for (let i = 1; i <= n; i++) {
      Fw[i * s] = Fw[(i - 1) * s] * b[i - 1];
      for (let j = 1; j <= k; j++) {
        let v = Fw[(i - 1) * s + j] * b[i - 1];
        const bl = clues[j - 1];
        if (i >= bl) {
          let prod = 1;
          for (let t = i - bl; t < i; t++) {
            prod *= a[t];
            if (prod === 0) break;
          }
          if (prod !== 0) {
            const prev = i - bl - 1;
            if (prev < 0) {
              if (j - 1 === 0) v += prod;
            } else {
              v += Fw[prev * s + j - 1] * b[prev] * prod;
            }
          }
        }
        Fw[i * s + j] = v;
      }
    }
    Bw[n * s + k] = 1;
    for (let j = 0; j < k; j++) Bw[n * s + j] = 0;
    for (let i = n - 1; i >= 0; i--) {
      Bw[i * s + k] = Bw[(i + 1) * s + k] * b[i];
      for (let j = k - 1; j >= 0; j--) {
        let v = Bw[(i + 1) * s + j] * b[i];
        const bl = clues[j];
        if (i + bl <= n) {
          let prod = 1;
          for (let t = i; t < i + bl; t++) {
            prod *= a[t];
            if (prod === 0) break;
          }
          if (prod !== 0) {
            const e = i + bl;
            if (e === n) {
              if (j + 1 === k) v += prod;
            } else {
              v += b[e] * Bw[(e + 1) * s + j + 1] * prod;
            }
          }
        }
        Bw[i * s + j] = v;
      }
    }
    for (let c = 0; c < n; c++) {
      let pEmpty = 0;
      if (b[c] !== 0) {
        for (let j = 0; j <= k; j++) pEmpty += Fw[c * s + j] * Bw[(c + 1) * s + j];
        pEmpty *= b[c];
      }
      let pFill = 0;
      for (let j = 0; j < k; j++) {
        const bl = clues[j];
        const sMin = Math.max(0, c - bl + 1);
        const sMax = Math.min(c, n - bl);
        for (let st = sMin; st <= sMax; st++) {
          let prod = 1;
          for (let t = st; t < st + bl; t++) {
            prod *= a[t];
            if (prod === 0) break;
          }
          if (prod === 0) continue;
          let before;
          if (j === 0) {
            before = Fw[st * s];
          } else {
            before = st > 0 ? Fw[(st - 1) * s + j] * b[st - 1] : 0;
          }
          if (before === 0) continue;
          const e = st + bl;
          let after;
          if (e === n) {
            after = j + 1 === k ? 1 : 0;
          } else {
            after = b[e] * Bw[(e + 1) * s + j + 1];
          }
          if (after === 0) continue;
          pFill += before * prod * after;
        }
      }
      const tot = pFill + pEmpty;
      out[c] = tot > 0 ? pFill / tot : 0.5;
    }
  }

  // Marginals for a single cell of this line: whether it can be filled /
  // empty, and the (capped) number of completions each way. Requires
  // fillFG to have run for this line (F, G, C, C2, prefE current).
  cellMarginal(vals, n, clues, k, pos) {
    const C = this.C;
    const C2 = this.C2;
    const F = this.F;
    const G = this.G;
    const s = this.stride;
    let canEmpty = false;
    let canFill = false;
    let emptyWays = 0;
    let fillWays = 0;
    if (vals[pos] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (F[pos * s + j] && G[(pos + 1) * s + j]) {
          canEmpty = true;
          emptyWays += C[pos * s + j] * C2[(pos + 1) * s + j];
          if (emptyWays > COUNT_CAP) emptyWays = COUNT_CAP;
        }
      }
    }
    if (vals[pos] !== EMPTY) {
      for (let j = 0; j < k; j++) {
        const b = clues[j];
        const sMin = Math.max(0, pos - b + 1);
        const sMax = Math.min(pos, n - b);
        for (let st = sMin; st <= sMax; st++) {
          if (!this.blockOk(st, st + b)) continue;
          let before;
          if (j === 0) {
            before = C[st * s];
          } else {
            before = st > 0 && vals[st - 1] !== FILLED ? C[(st - 1) * s + j] : 0;
          }
          if (!before) continue;
          const e = st + b;
          let after;
          if (e === n) {
            after = j + 1 === k ? 1 : 0;
          } else {
            after = vals[e] !== FILLED ? C2[(e + 1) * s + j + 1] : 0;
          }
          if (!after) continue;
          canFill = true;
          fillWays += before * after;
          if (fillWays > COUNT_CAP) fillWays = COUNT_CAP;
        }
      }
    }
    return { canFill, canEmpty, fillWays, emptyWays };
  }
}

// ---------------------------------------------------------------------------
// Whole-puzzle solver. In-place DFS with a trail: cells only ever change
// UNKNOWN -> FILLED/EMPTY, so undo is resetting trailed cells to UNKNOWN.
// Line completion counts are cached per line with a version stamp that is
// bumped whenever a cell of the line is set or unset; forcing cells that
// are in every completion does not change a line's count, so a count stays
// valid across its own line's forcing.
// ---------------------------------------------------------------------------
class Solver {
  constructor(width, height, rowClues, colClues, nodeLimit) {
    this.W = width;
    this.H = height;
    this.rowClues = rowClues;
    this.colClues = colClues;
    this.nodeLimit = nodeLimit;
    this.nodes = 0;
    this.nodeLimit = nodeLimit;
    // Per-attempt node cap, set by searchTop before each top-level
    // search; Infinity when no attempt is running.
    this.attemptLimit = Infinity;
    this.aborted = false;
    const maxN = Math.max(width, height);
    let maxK = 0;
    for (const cl of rowClues) maxK = Math.max(maxK, cl.length);
    for (const cl of colClues) maxK = Math.max(maxK, cl.length);
    this.dp = new LineDP(maxN, maxK);
    this.grid = new Int8Array(width * height);
    // Line ids: 0..H-1 rows, H..H+W-1 columns.
    this.nLines = width + height;
    this.ver = new Int32Array(this.nLines);
    this.cnt = new Float64Array(this.nLines);
    this.cntVer = new Int32Array(this.nLines).fill(-1);
    this.dirtyR = new Uint8Array(height);
    this.dirtyC = new Uint8Array(width);
    this.queue = new Int32Array(this.nLines);
    this.qLen = 0;
    this.trail = new Int32Array(width * height);
    this.trailLen = 0;
    this.solution = null;
    // Belief-propagation beliefs P(filled) per cell, set by solve() before
    // the DFS on a hard residual; search() uses them to order branches.
    // Null when no beliefs are available (small puzzles).
    this.beliefs = null;
  }

  // Reset to a fresh grid (a copy) with empty trail/queue/caches, so the
  // solver can be reused for another attempt on the same puzzle.
  // NOTE: this.nodes is deliberately NOT cleared: it is the puzzle-wide
  // work budget shared by every search attempt, so a failed attempt
  // spends budget the later attempts cannot re-spend. (Scratch solvers
  // never search, so their counters stay 0.)
  reset(grid) {
    this.grid = grid.slice();
    this.trailLen = 0;
    this.qLen = 0;
    this.dirtyR.fill(0);
    this.dirtyC.fill(0);
    this.ver.fill(0);
    this.cntVer.fill(-1);
    this.aborted = false;
    this.solution = null;
    this.beliefs = null;
  }

  markRow(r) {
    if (!this.dirtyR[r]) {
      this.dirtyR[r] = 1;
      this.queue[this.qLen++] = r;
    }
  }

  markCol(c) {
    if (!this.dirtyC[c]) {
      this.dirtyC[c] = 1;
      this.queue[this.qLen++] = this.H + c;
    }
  }

  // Assign a cell (must currently be UNKNOWN), trail it, bump the versions
  // of its row and column, and mark the crossing line dirty.
  setCell(r, c, v) {
    const idx = r * this.W + c;
    this.grid[idx] = v;
    this.trail[this.trailLen++] = idx;
    this.ver[r]++;
    this.ver[this.H + c]++;
    if (v !== UNKNOWN) {
      // The line this cell belongs to will be re-solved via its crossing
      // line; mark the crossing line dirty. The caller marks its own line
      // as needed (a solved line needs no re-solve).
      if (this._settingRow) this.markCol(c);
      else this.markRow(r);
    }
  }

  // Undo all trail entries back to `mark` (exclusive): reset cells to
  // UNKNOWN, bump versions of affected lines, clear the dirty queue.
  undo(mark) {
    for (let i = this.trailLen - 1; i >= mark; i--) {
      const idx = this.trail[i];
      const r = Math.floor(idx / this.W);
      const c = idx - r * this.W;
      this.grid[idx] = UNKNOWN;
      this.ver[r]++;
      this.ver[this.H + c]++;
    }
    this.trailLen = mark;
    this.qLen = 0;
    this.dirtyR.fill(0);
    this.dirtyC.fill(0);
  }

  // Capped completion count of a line, recomputed only when its version
  // moved since the cached count was taken.
  lineCount(id) {
    if (this.cntVer[id] === this.ver[id]) return this.cnt[id];
    const dp = this.dp;
    const vals = dp.vals;
    let n;
    let clues;
    if (id < this.H) {
      n = this.W;
      clues = this.rowClues[id];
      for (let c = 0; c < n; c++) vals[c] = this.grid[id * this.W + c];
    } else {
      const c = id - this.H;
      n = this.H;
      clues = this.colClues[c];
      for (let r = 0; r < n; r++) vals[r] = this.grid[r * this.W + c];
    }
    const count = dp.countLine(vals, n, clues, clues.length);
    this.cnt[id] = count;
    this.cntVer[id] = this.ver[id];
    return count;
  }

  // Solve one line; apply forced cells (trailed) and refresh its count.
  // Returns false on contradiction.
  solveRow(r) {
    const dp = this.dp;
    const W = this.W;
    const vals = dp.vals;
    for (let c = 0; c < W; c++) vals[c] = this.grid[r * W + c];
    const clues = this.rowClues[r];
    if (!dp.fillFG(vals, W, clues, clues.length)) return false;
    if (!dp.forcedFromFG(vals, W, clues, clues.length)) return false;
    const count = dp.totalCount(W, clues.length);
    const forced = dp.forced;
    this._settingRow = true;
    for (let c = 0; c < W; c++) {
      const f = forced[c];
      if (f !== UNKNOWN && f !== vals[c]) this.setCell(r, c, f);
    }
    this._settingRow = false;
    // Forcing cells present in every completion leaves the count unchanged.
    this.cnt[r] = count;
    this.cntVer[r] = this.ver[r];
    return true;
  }

  solveCol(c) {
    const dp = this.dp;
    const W = this.W;
    const H = this.H;
    const vals = dp.vals;
    for (let r = 0; r < H; r++) vals[r] = this.grid[r * W + c];
    const clues = this.colClues[c];
    if (!dp.fillFG(vals, H, clues, clues.length)) return false;
    if (!dp.forcedFromFG(vals, H, clues, clues.length)) return false;
    const count = dp.totalCount(H, clues.length);
    const forced = dp.forced;
    this._settingRow = false;
    for (let r = 0; r < H; r++) {
      const f = forced[r];
      if (f !== UNKNOWN && f !== vals[r]) this.setCell(r, c, f);
    }
    // Forcing cells present in every completion leaves the count unchanged.
    this.cnt[this.H + c] = count;
    this.cntVer[this.H + c] = this.ver[this.H + c];
    return true;
  }

  // Propagate to a fixed point. Returns false on contradiction.
  propagate() {
    while (this.qLen > 0) {
      const id = this.queue[--this.qLen];
      if (id < this.H) {
        if (!this.dirtyR[id]) continue;
        this.dirtyR[id] = 0;
        if (!this.solveRow(id)) return false;
      } else {
        const c = id - this.H;
        if (!this.dirtyC[c]) continue;
        this.dirtyC[c] = 0;
        if (!this.solveCol(c)) return false;
      }
    }
    return true;
  }

  // Single-cell probing (exact): for each unknown cell, try both values
  // in a scratch solver with full propagation. If one value contradicts,
  // pin the other here and re-propagate. Sweeps repeat to a fixed point.
  // `budget` counts trials (a deterministic work bound). Returns the
  // number of pins made, or -1 if this grid itself contradicts — which
  // can only happen when the grid was already unsatisfiable (e.g. it
  // contains a wrong belief-propagation pin): every pin made before
  // the -1 is sound relative to a satisfiable grid, so a -1 proves the
  // input grid was poisoned and the caller must discard this state.
  // On a -1 the solver is left mid-sweep; the caller must reset it.
  probe(scratch, budget) {
    let pins = 0;
    let trials = 0;
    let changed = true;
    while (changed && trials < budget) {
      changed = false;
      for (let idx = 0; idx < this.grid.length; idx++) {
        if (trials >= budget) break;
        if (this.grid[idx] !== UNKNOWN) continue;
        const r = Math.floor(idx / this.W);
        const c = idx - r * this.W;
        let contraF = false;
        let contraE = false;
        scratch.reset(this.grid);
        scratch.setCell(r, c, FILLED);
        scratch.markRow(r);
        scratch.markCol(c);
        trials++;
        if (!scratch.propagate()) contraF = true;
        if (!contraF) {
          scratch.reset(this.grid);
          scratch.setCell(r, c, EMPTY);
          scratch.markRow(r);
          scratch.markCol(c);
          trials++;
          if (!scratch.propagate()) contraE = true;
        }
        if (contraF && contraE) return -1;
        if (contraF || contraE) {
          const v = contraF ? EMPTY : FILLED;
          this.setCell(r, c, v);
          if (!this.propagate()) return -1;
          pins++;
          changed = true;
        }
      }
    }
    return pins;
  }

  isComplete() {
    const g = this.grid;
    for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) return false;
    return true;
  }

  // Apply one branch assignment (a whole line placement), trailed, with
  // crossing lines marked dirty.
  applyPlacement(id, placement) {
    if (id < this.H) {
      const r = id;
      this._settingRow = true;
      for (let c = 0; c < this.W; c++) {
        if (this.grid[r * this.W + c] === UNKNOWN) this.setCell(r, c, placement[c]);
      }
      this._settingRow = false;
    } else {
      const c = id - this.H;
      this._settingRow = false;
      for (let r = 0; r < this.H; r++) {
        if (this.grid[r * this.W + c] === UNKNOWN) this.setCell(r, c, placement[r]);
      }
    }
  }

  applyCell(id, pos, value) {
    if (id < this.H) {
      this._settingRow = true;
      this.setCell(id, pos, value);
      this._settingRow = false;
    } else {
      this._settingRow = false;
      this.setCell(pos, id - this.H, value);
    }
  }

  // Top-level search entry: cap this attempt at `budget` nodes on top of
  // the puzzle-wide node budget. Returns true when a solution was found.
  searchTop(budget) {
    this.attemptLimit = this.nodes + budget;
    return this.search();
  }

  search() {
    this.nodes++;
    if (this.nodes > this.nodeLimit || this.nodes > this.attemptLimit) {
      this.aborted = true;
      return false;
    }
    const mark = this.trailLen;
    if (!this.propagate()) {
      this.undo(mark);
      return false;
    }
    if (this.isComplete()) {
      this.solution = this.grid.slice();
      return true;
    }
    // Pick the undecided line with the fewest completions (rows first on
    // ties, then lowest index — fully deterministic).
    let bestId = -1;
    let bestCount = Infinity;
    for (let id = 0; id < this.nLines; id++) {
      const n = this.lineCount(id);
      if (n > 1 && n < bestCount) {
        bestCount = n;
        bestId = id;
      }
    }
    if (bestId < 0) {
      this.undo(mark);
      return false;
    }
    const dp = this.dp;
    const isRow = bestId < this.H;
    const n = isRow ? this.W : this.H;
    const clues = isRow ? this.rowClues[bestId] : this.colClues[bestId - this.H];
    const vals = dp.vals;
    if (isRow) {
      for (let c = 0; c < n; c++) vals[c] = this.grid[bestId * this.W + c];
    } else {
      const c = bestId - this.H;
      for (let r = 0; r < n; r++) vals[r] = this.grid[r * this.W + c];
    }
    if (!dp.fillFG(vals, n, clues, clues.length)) {
      this.undo(mark);
      return false;
    }
    if (bestCount <= LINE_BRANCH_MAX) {
      const placements = dp.enumerate(vals, n, clues, clues.length, ENUM_CAP);
      let ordered = placements;
      if (this.beliefs) {
        // Try the most BP-consistent placements first: score each by its
        // BP log-likelihood over the line's cells.
        const scored = placements.map((pl, idx) => {
          let sc = 0;
          for (let i = 0; i < n; i++) {
            const gidx = isRow ? bestId * this.W + i : i * this.W + (bestId - this.H);
            let b = this.beliefs[gidx];
            if (b < 1e-6) b = 1e-6;
            else if (b > 1 - 1e-6) b = 1 - 1e-6;
            sc += pl[i] === FILLED ? Math.log(b) : Math.log(1 - b);
          }
          return { pl, sc, idx };
        });
        scored.sort((a, b) => (b.sc - a.sc) || (a.idx - b.idx));
        ordered = scored.map((x) => x.pl);
      }
      for (const p of ordered) {
        const bmark = this.trailLen;
        this.applyPlacement(bestId, p);
        if (this.search()) return true;
        if (this.aborted) return false;
        this.undo(bmark);
      }
      this.undo(mark);
      return false;
    }
    // Many completions: branch on a single cell. With BP beliefs,
    // pick the unknown cell on this line where BP is most confident and
    // try BP's preferred value first (BP is far more accurate than the
    // single-line marginals here); otherwise fall back to the most
    // balanced cell by exact DP marginals.
    let cell = -1;
    let first = FILLED;
    if (this.beliefs) {
      let bestConf = -1;
      for (let i = 0; i < n; i++) {
        if (vals[i] !== UNKNOWN) continue;
        const gidx = isRow ? bestId * this.W + i : i * this.W + (bestId - this.H);
        const b = this.beliefs[gidx];
        const conf = b >= 0.5 ? b : 1 - b;
        if (conf > bestConf) {
          bestConf = conf;
          cell = i;
          first = b >= 0.5 ? FILLED : EMPTY;
        }
      }
    }
    if (cell < 0) {
      const bal = dp.balancedCell(vals, n, clues, clues.length);
      if (bal.cell < 0) {
        this.undo(mark);
        return false;
      }
      cell = bal.cell;
      first = bal.fillWays >= bal.emptyWays ? FILLED : EMPTY;
    }
    const second = first === FILLED ? EMPTY : FILLED;
    const bmark = this.trailLen;
    this.applyCell(bestId, cell, first);
    if (this.search()) return true;
    if (this.aborted) return false;
    this.undo(bmark);
    this.applyCell(bestId, cell, second);
    if (this.search()) return true;
    if (this.aborted) return false;
    this.undo(bmark);
    this.undo(mark);
    return false;
  }

  // Belief-propagation decimation from `pins` (a sound grid) with
  // `iters` BP iterations per round. Returns one snapshot grid per
  // accepted round, latest last. A snapshot is only a candidate: BP
  // pins are heuristic and a round can pin a wrong cell without any
  // line contradicting, so the caller must probe-verify a snapshot
  // before searching it. Sets this.solution when decimation alone
  // completes the puzzle.
  decimate(pins, iters) {
    const snaps = [];
    let curPins = pins.slice();
    const LADDER = [0.99, 0.999, 0.9999, 0.99999];
    for (let round = 0; round < 10; round++) {
      const beliefs = computeBeliefs(this.W, this.H, this.rowClues, this.colClues, curPins, iters);
      let accepted = false;
      for (let t = 0; t < LADDER.length; t++) {
        const thr = LADDER[t];
        const newPins = curPins.slice();
        let nPin = 0;
        for (let i = 0; i < newPins.length; i++) {
          if (newPins[i] === UNKNOWN && (beliefs[i] >= thr || beliefs[i] <= 1 - thr)) {
            newPins[i] = beliefs[i] >= 0.5 ? FILLED : EMPTY;
            nPin++;
          }
        }
        if (nPin === 0) continue;
        const s = new Solver(this.W, this.H, this.rowClues, this.colClues, this.nodeLimit);
        s.reset(newPins);
        for (let r = 0; r < this.H; r++) s.markRow(r);
        for (let c = 0; c < this.W; c++) s.markCol(c);
        if (!s.propagate()) continue;
        curPins = s.grid.slice();
        accepted = true;
        if (s.isComplete()) {
          this.solution = curPins;
          snaps.push(curPins.slice());
          return snaps;
        }
        break;
      }
      if (!accepted) break;
      snaps.push(curPins.slice());
    }
    return snaps;
  }

  // Number of unknown cells in the current grid.
  unknownCount() {
    let u = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) u++;
    return u;
  }

  // Solve the puzzle.
  //  1. Exact propagation to a fixed point.
  //  2. If only a few cells are left, the exact DFS finishes it.
  //  3. BP decimation under two configs (12 and 40 BP iterations —
  //     sharper beliefs pin far more cells but are also more often
  //     confidently wrong), each walked back from its latest snapshot:
  //     a snapshot is probe-verified first, and a probe contradiction
  //     proves it poisoned, so it is skipped and an earlier snapshot
  //     (predating the wrong pin) is tried instead. The DFS is only
  //     attempted on a verified snapshot with a small residual.
  //     Snapshots too large for the DFS are skipped unverified: probing
  //     cannot shrink them enough to matter.
  //  4. Fallbacks: DFS on the propagated grid without BP guidance,
  //     then the row constructor. Best-effort grid if all else fails.
  // All work is budgeted by counts (probe trials, DFS nodes), never by
  // wall time, so runs are deterministic. Returns the solution grid,
  // or the best-effort propagated grid.
  solve() {
    for (let r = 0; r < this.H; r++) this.markRow(r);
    for (let c = 0; c < this.W; c++) this.markCol(c);
    if (!this.propagate()) return this.grid;
    if (this.isComplete()) {
      this.solution = this.grid.slice();
      return this.solution;
    }
    const pins = this.grid.slice();
    const unk = this.unknownCount();
    if (unk <= 60) {
      const ok = this.searchTop(SEARCH_NODES_PER_ATTEMPT);
      if (ok && this.solution) return this.solution;
      this.reset(pins);
    }
    // One scratch solver, reused for every probe call on this puzzle.
    const scratch = new Solver(this.W, this.H, this.rowClues, this.colClues, this.nodeLimit);
    const CONFIGS = [12, 40];
    for (let ci = 0; ci < CONFIGS.length; ci++) {
      const snaps = this.decimate(pins, CONFIGS[ci]);
      if (this.solution) return this.solution;
      for (let si = snaps.length - 1; si >= 0; si--) {
        this.reset(snaps[si]);
        for (let r = 0; r < this.H; r++) this.markRow(r);
        for (let c = 0; c < this.W; c++) this.markCol(c);
        if (!this.propagate()) continue;
        if (this.unknownCount() > VERIFY_MAX_UNKNOWN) continue;
        const v = this.probe(scratch, VERIFY_PROBE_TRIALS);
        if (v < 0) continue; // poisoned snapshot: skip it
        if (this.isComplete()) {
          this.solution = this.grid.slice();
          return this.solution;
        }
        if (this.unknownCount() > DFS_MAX_UNKNOWN) continue;
        const beliefs = computeBeliefs(this.W, this.H, this.rowClues, this.colClues, this.grid, 12);
        this.beliefs = beliefs;
        const ok = this.searchTop(SEARCH_NODES_PER_ATTEMPT);
        this.beliefs = null;
        if (ok && this.solution) return this.solution;
        // Otherwise keep walking back to earlier snapshots.
      }
    }
    // Fallbacks on the propagated grid: DFS without BP guidance,
    // then the row constructor.
    this.reset(pins);
    for (let r = 0; r < this.H; r++) this.markRow(r);
    for (let c = 0; c < this.W; c++) this.markCol(c);
    if (!this.propagate()) return pins;
    if (this.unknownCount() <= DFS_MAX_UNKNOWN) {
      this.beliefs = null;
      const ok = this.searchTop(SEARCH_NODES_PER_ATTEMPT);
      if (ok && this.solution) return this.solution;
    }
    const ctor = new RowConstructor(this.W, this.H, this.rowClues, this.colClues, pins, ctorLevelBudget(this.W, this.H), null);
    if (ctor.solve() && ctor.solution) return ctor.solution;
    return pins;
  }
}

// ---------------------------------------------------------------------------
// Row-by-row constructive search, for puzzles where line propagation
// leaves almost everything unknown (random dense grids). Rows are placed
// most-constrained-first; before placing a row, every column's DP is run
// on its current prefix (placed rows + propagated pins below) to get, for
// the next cell, the allowed values. Row placements are enumerated
// best-first (A* over the row DP with a Viterbi upper bound), most
// consistent first, and the search backtracks at row granularity. Exact
// and deterministic: the enumeration order is fixed and the work is
// budgeted by level computations, never by wall time.
// ---------------------------------------------------------------------------
class PlacementEnum {
  constructor(n, clue, allowed, sF, sE) {
    this.n = n;
    this.k = clue.length;
    this.clue = clue;
    this.allowed = allowed;
    this.sF = sF;
    this.sE = sE;
    const s = this.k + 1;
    this.stride = s;
    // Viterbi upper bound: best[pos][j] = max future score from state
    // (pos, block j) onward, -Infinity when no completion exists.
    this.best = new Float64Array((n + 1) * s).fill(-Infinity);
    this.best[n * s + this.k] = 0;
    for (let pos = n - 1; pos >= 0; pos--) {
      for (let j = this.k; j >= 0; j--) {
        let b = -Infinity;
        if ((allowed[pos] & 2) !== 0) {
          const nb = this.best[(pos + 1) * s + j];
          if (nb > -Infinity) b = Math.max(b, sE[pos] + nb);
        }
        if (j < this.k) {
          const bl = clue[j];
          const e = pos + bl;
          if (e <= n) {
            let ok = true;
            let sc = 0;
            for (let c = pos; c < e; c++) {
              if ((allowed[c] & 1) === 0) {
                ok = false;
                break;
              }
              sc += sF[c];
            }
            if (ok) {
              if (e === n) {
                const nb = this.best[n * s + j + 1];
                if (nb > -Infinity) b = Math.max(b, sc + nb);
              } else if ((allowed[e] & 2) !== 0) {
                const nb = this.best[(e + 1) * s + j + 1];
                if (nb > -Infinity) b = Math.max(b, sc + sE[e] + nb);
              }
            }
          }
        }
        this.best[pos * s + j] = b;
      }
    }
    this.heap = [];
    this.seq = 0;
    if (this.best[0] > -Infinity) this.push(0, 0, 0, null, null);
  }

  // Max-heap on (priority, -seq): highest score bound first, earliest
  // inserted first on ties, so the order is fully deterministic.
  cmp(a, b) {
    if (a.prio !== b.prio) return a.prio - b.prio;
    return b.seq - a.seq;
  }

  // Heap nodes carry a parent pointer + the values added by this step,
  // so a node is a few numbers (no assignment array is copied per node).
  // A complete placement is materialised by walking the parent chain.
  push(pos, j, score, parent, added) {
    const prio = score + this.best[pos * this.stride + j];
    const node = { prio, seq: this.seq++, pos, j, score, parent, added };
    const h = this.heap;
    h.push(node);
    let i = h.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (this.cmp(h[p], h[i]) >= 0) break;
      const t = h[p];
      h[p] = h[i];
      h[i] = t;
      i = p;
    }
  }

  pop() {
    const h = this.heap;
    const top = h[0];
    const last = h.pop();
    if (h.length > 0) {
      h[0] = last;
      let i = 0;
      for (;;) {
        const l = i * 2 + 1;
        const r = l + 1;
        let m = i;
        if (l < h.length && this.cmp(h[l], h[m]) > 0) m = l;
        if (r < h.length && this.cmp(h[r], h[m]) > 0) m = r;
        if (m === i) break;
        const t = h[m];
        h[m] = h[i];
        h[i] = t;
        i = m;
      }
    }
    return top;
  }

  // Next placement in decreasing score order, or null when exhausted.
  next() {
    while (this.heap.length > 0) {
      const node = this.pop();
      const pos = node.pos;
      const j = node.j;
      const score = node.score;
      if (pos === this.n) {
        // Materialise the placement by walking the parent chain.
        const out = new Int8Array(this.n);
        let p = node;
        let w = this.n;
        while (p !== null && p.added !== null) {
          const a = p.added;
          for (let t = a.length - 1; t >= 0; t--) out[--w] = a[t];
          p = p.parent;
        }
        return out;
      }
      if ((this.allowed[pos] & 2) !== 0) {
        const nb = this.best[(pos + 1) * this.stride + j];
        if (nb > -Infinity) {
          this.push(pos + 1, j, score + this.sE[pos], node, [EMPTY]);
        }
      }
      if (j < this.k) {
        const bl = this.clue[j];
        const e = pos + bl;
        if (e <= this.n) {
          let ok = true;
          let sc = 0;
          for (let c = pos; c < e; c++) {
            if ((this.allowed[c] & 1) === 0) {
              ok = false;
              break;
            }
            sc += this.sF[c];
          }
          if (ok) {
            if (e === this.n) {
              const nb = this.best[this.n * this.stride + j + 1];
              if (nb > -Infinity) {
                const added = new Array(bl).fill(FILLED);
                this.push(this.n, j + 1, score + sc, node, added);
              }
            } else if ((this.allowed[e] & 2) !== 0) {
              const nb = this.best[(e + 1) * this.stride + j + 1];
              if (nb > -Infinity) {
                const added = new Array(bl).fill(FILLED);
                added.push(EMPTY);
                this.push(e + 1, j + 1, score + sc + this.sE[e], node, added);
              }
            }
          }
        }
      }
    }
    return null;
  }
}

// Belief propagation over the grid (loopy sum-product, damped).
// Messages are extrinsic: a row factor's message to a cell is the
// inclusive marginal with that cell's own incoming weight divided out,
// so no message double-counts itself. Pins are folded into the weights
// and their messages stay pinned. Returns a belief P(filled) per cell.
function computeBeliefs(width, height, rowClues, colClues, pins, iterations) {
  const W = width;
  const H = height;
  const maxN = Math.max(W, H);
  let maxK = 0;
  for (const cl of rowClues) maxK = Math.max(maxK, cl.length);
  for (const cl of colClues) maxK = Math.max(maxK, cl.length);
  const dp = new LineDP(maxN, maxK);
  const msgR = new Float64Array(W * H).fill(0.5);
  const msgC = new Float64Array(W * H).fill(0.5);
  for (let i = 0; i < W * H; i++) {
    if (pins[i] === FILLED) {
      msgR[i] = 1;
      msgC[i] = 1;
    } else if (pins[i] === EMPTY) {
      msgR[i] = 0;
      msgC[i] = 0;
    }
  }
  const a = new Float64Array(maxN);
  const b = new Float64Array(maxN);
  const out = new Float64Array(maxN);
  const DAMP = 0.5;
  const clamp01 = (v) => (v < 0.0001 ? 0.0001 : v > 0.9999 ? 0.9999 : v);
  for (let it = 0; it < iterations; it++) {
    // Row pass: weights are the column messages; convert the inclusive
    // marginals to extrinsic row messages.
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        const idx = r * W + c;
        if (pins[idx] === FILLED) {
          a[c] = 1;
          b[c] = 0;
        } else if (pins[idx] === EMPTY) {
          a[c] = 0;
          b[c] = 1;
        } else {
          const m = clamp01(msgC[idx]);
          a[c] = m;
          b[c] = 1 - m;
        }
      }
      dp.weightedMarginals(W, rowClues[r], rowClues[r].length, a, b, out);
      for (let c = 0; c < W; c++) {
        const idx = r * W + c;
        if (pins[idx] !== UNKNOWN) continue;
        const inc = out[c];
        const ef = inc / a[c];
        const ee = (1 - inc) / b[c];
        const tot = ef + ee;
        const v = tot > 0 ? clamp01(ef / tot) : 0.5;
        msgR[idx] = DAMP * msgR[idx] + (1 - DAMP) * v;
      }
    }
    // Column pass: weights are the row messages.
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) {
        const idx = r * W + c;
        if (pins[idx] === FILLED) {
          a[r] = 1;
          b[r] = 0;
        } else if (pins[idx] === EMPTY) {
          a[r] = 0;
          b[r] = 1;
        } else {
          const m = clamp01(msgR[idx]);
          a[r] = m;
          b[r] = 1 - m;
        }
      }
      dp.weightedMarginals(H, colClues[c], colClues[c].length, a, b, out);
      for (let r = 0; r < H; r++) {
        const idx = r * W + c;
        if (pins[idx] !== UNKNOWN) continue;
        const inc = out[r];
        const ef = inc / a[r];
        const ee = (1 - inc) / b[r];
        const tot = ef + ee;
        const v = tot > 0 ? clamp01(ef / tot) : 0.5;
        msgC[idx] = DAMP * msgC[idx] + (1 - DAMP) * v;
      }
    }
  }
  const beliefs = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) {
    if (pins[i] === FILLED) {
      beliefs[i] = 1;
    } else if (pins[i] === EMPTY) {
      beliefs[i] = 0;
    } else {
      const pr = msgR[i];
      const pc = msgC[i];
      const num = pr * pc;
      const den = num + (1 - pr) * (1 - pc);
      beliefs[i] = den > 0 ? num / den : 0.5;
    }
  }
  return beliefs;
}

class RowConstructor {
  constructor(width, height, rowClues, colClues, pins, levelBudget, beliefs) {
    this.W = width;
    this.H = height;
    this.rowClues = rowClues;
    this.colClues = colClues;
    this.pins = pins;
    this.beliefs = beliefs || null;
    this.grid = new Int8Array(width * height);
    let maxK = 0;
    for (const cl of rowClues) maxK = Math.max(maxK, cl.length);
    for (const cl of colClues) maxK = Math.max(maxK, cl.length);
    this.dp = new LineDP(Math.max(width, height), maxK);
    this.colVals = new Int8Array(Math.max(width, height));
    this.levelBudget = levelBudget;
    this.levelsUsed = 0;
    this.aborted = false;
    this.levelValid = new Uint8Array(height);
    this.levelData = new Array(height);
    this.levelEnum = new Array(height);
    this.solution = null;
    // Rows are placed most-constrained-first: fewest completions of the
    // row clue on its own first (exact DP count on an all-unknown line),
    // ties by lowest index. The placed set at level r is exactly the
    // first r rows of this order, so levelOf[row] < r tests "placed".
    const counts = new Float64Array(height);
    const blank = new Int8Array(width);
    for (let r = 0; r < height; r++) {
      counts[r] = this.dp.countLine(blank, width, rowClues[r], rowClues[r].length);
    }
    this.rowOrder = Array.from({ length: height }, (_, i) => i).sort((a, b) => {
      if (counts[a] !== counts[b]) return counts[a] - counts[b];
      return a - b;
    });
    this.levelOf = new Int32Array(height);
    for (let lv = 0; lv < height; lv++) this.levelOf[this.rowOrder[lv]] = lv;
  }

  // Allowed values + log-scores for the level-r row's cells, from every
  // column's DP on its current prefix (placed rows + pins below).
  // Returns null when some cell has no value. rr is the actual row.
  computeLevel(r) {
    this.levelsUsed++;
    if (this.levelsUsed > this.levelBudget) {
      this.aborted = true;
      return null;
    }
    const dp = this.dp;
    const W = this.W;
    const H = this.H;
    const rr = this.rowOrder[r];
    const levelOf = this.levelOf;
    const allowed = new Uint8Array(W);
    const sF = new Float64Array(W);
    const sE = new Float64Array(W);
    for (let c = 0; c < W; c++) {
      const clues = this.colClues[c];
      const vals = this.colVals;
      for (let i = 0; i < H; i++) vals[i] = levelOf[i] < r ? this.grid[i * W + c] : this.pins[i * W + c];
      if (!dp.fillFG(vals, H, clues, clues.length)) return null;
      const m = dp.cellMarginal(vals, H, clues, clues.length, rr);
      const pin = this.pins[rr * W + c];
      const canF = m.canFill && pin !== EMPTY;
      const canE = m.canEmpty && pin !== FILLED;
      if (!canF && !canE) return null;
      allowed[c] = (canF ? 1 : 0) | (canE ? 2 : 0);
      if (this.beliefs) {
        // BP beliefs (global, joint-aware) guide the placement scores;
        // feasibility still comes from the column DP above. Beliefs are
        // clamped so a wrong belief never rules a value out entirely.
        const p = this.beliefs[rr * W + c];
        const pc = p < 0.01 ? 0.01 : p > 0.99 ? 0.99 : p;
        sF[c] = canF ? Math.log(pc) : -Infinity;
        sE[c] = canE ? Math.log(1 - pc) : -Infinity;
      } else {
        const tot = m.fillWays + m.emptyWays;
        sF[c] = canF ? Math.log(m.fillWays / tot) : -Infinity;
        sE[c] = canE ? Math.log(m.emptyWays / tot) : -Infinity;
      }
    }
    return { allowed, sF, sE };
  }

  lineOk(idx, isRow) {
    const clues = isRow ? this.rowClues[idx] : this.colClues[idx];
    const n = isRow ? this.W : this.H;
    let j = 0;
    let run = 0;
    for (let i = 0; i < n; i++) {
      const v = isRow ? this.grid[idx * this.W + i] : this.grid[i * this.W + idx];
      if (v === FILLED) {
        run++;
      } else if (run > 0) {
        if (j >= clues.length || clues[j] !== run) return false;
        j++;
        run = 0;
      }
    }
    if (run > 0) {
      if (j >= clues.length || clues[j] !== run) return false;
      j++;
    }
    return j === clues.length;
  }

  verify() {
    for (let r = 0; r < this.H; r++) if (!this.lineOk(r, true)) return false;
    for (let c = 0; c < this.W; c++) if (!this.lineOk(c, false)) return false;
    return true;
  }

  search(r) {
    if (r === this.H) {
      if (this.verify()) {
        this.solution = this.grid.slice();
        return true;
      }
      return false;
    }
    const rr = this.rowOrder[r];
    if (!this.levelValid[r]) {
      const data = this.computeLevel(r);
      if (!data) return false;
      this.levelData[r] = data;
      this.levelEnum[r] = new PlacementEnum(this.W, this.rowClues[rr], data.allowed, data.sF, data.sE);
      this.levelValid[r] = 1;
    }
    const en = this.levelEnum[r];
    for (;;) {
      if (this.aborted) return false;
      const p = en.next();
      if (!p) return false;
      for (let c = 0; c < this.W; c++) this.grid[rr * this.W + c] = p[c];
      // 1-step lookahead: the next row must still have a valid placement.
      // Placements that strand the next row are skipped without recursing.
      // The next row's data/enumerator are cached for the recursion.
      if (r + 1 < this.H) {
        this.levelValid[r + 1] = 0;
        const dataNext = this.computeLevel(r + 1);
        if (!dataNext) continue;
        const enumNext = new PlacementEnum(this.W, this.rowClues[this.rowOrder[r + 1]], dataNext.allowed, dataNext.sF, dataNext.sE);
        if (enumNext.best[0] <= -Infinity) continue;
        this.levelData[r + 1] = dataNext;
        this.levelEnum[r + 1] = enumNext;
        this.levelValid[r + 1] = 1;
        for (let i = r + 2; i < this.H; i++) this.levelValid[i] = 0;
      }
      if (this.search(r + 1)) return true;
      if (this.aborted) return false;
    }
  }

  solve() {
    return this.search(0);
  }
}

// Work budgets (counts, never wall time — runs stay deterministic).
// Probe trials for verifying one decimation snapshot: enough to catch a
// poisoned snapshot and to pin extra cells on a sound one.
const VERIFY_PROBE_TRIALS = 8000;
// Only snapshots with at most this many unknown cells are probe-verified
// at all: a larger residual cannot reach DFS size by probing (probing
// pins ~100-200 cells), so verifying it only burns trials.
const VERIFY_MAX_UNKNOWN = 1200;
// The DFS is only attempted on a verified snapshot with at most this many
// unknown cells; a larger residual needs far more nodes than the budget.
const DFS_MAX_UNKNOWN = 800;
// DFS nodes per top-level attempt; the puzzle-wide cap below bounds the
// sum over all attempts.
const SEARCH_NODES_PER_ATTEMPT = 4000;

// Node budget per puzzle, shared by every search attempt (see reset()).
// A solvable residual needs only tens of nodes; the cap only bounds
// hopeless attempts, at ~1 ms/node worst case.
function nodeLimitFor(width, height) {
  return 12000;
}

// Level-computation budget for the row constructor, scaled by size.
// A level computation runs one DP per column, so this bounds the work
// deterministically (never by wall time).
// The row-constructor fallback budget. It has never solved a puzzle the
// DFS could not, and each level is expensive (a full column-DP sweep plus
// a lookahead), so cap it hard: it may only spend a couple of seconds.
function ctorLevelBudget(width, height) {
  return 300;
}

function parseClue(line) {
  const t = (line ?? '').trim();
  if (t === '' || t === '0') return [];
  return t.split(/\s+/).map(Number);
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(INPUT).sort()) {
  const text = readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8');
  const lines = text.split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const rowClues = [];
  const colClues = [];
  for (let r = 0; r < height; r++) rowClues.push(parseClue(lines[1 + r]));
  for (let c = 0; c < width; c++) colClues.push(parseClue(lines[1 + height + c]));
  const solver = new Solver(width, height, rowClues, colClues, nodeLimitFor(width, height));
  const grid = solver.solve();
  const out = [];
  for (let r = 0; r < height; r++) {
    let s = '';
    for (let c = 0; c < width; c++) s += grid[r * width + c] === FILLED ? '#' : '.';
    out.push(s);
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), out.join('\n') + '\n');
}

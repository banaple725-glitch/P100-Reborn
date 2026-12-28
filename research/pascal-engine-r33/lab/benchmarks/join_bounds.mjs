// SPDX-License-Identifier: MIT
// Independent intervals in us, all in one validated destination clock.
// Caller verifies event linkage, all-input consumer, and scope of each bound.
// Observer placement never makes an upper bound an exact readiness timestamp.
const time = x => Number.isFinite(x) && Math.abs(x) <= Number.MAX_SAFE_INTEGER;
const interval = v => Array.isArray(v) && v.length === 2 &&
  time(v[0]) && time(v[1]) && v[0] <= v[1];
const key = x => typeof x === "string" && x.trim().length > 0;

export function analyzeJoinBounds(j) {
  const unresolved = { state: "unresolved" };
  if (!j || j.clock_verified !== true || j.all_inputs_required !== true ||
      !time(j.consumer) || !interval(j.local) ||
      !Array.isArray(j.expected) || !Array.isArray(j.arrivals)) return unresolved;
  const expected = new Map();
  for (const e of j.expected) {
    if (!e || !key(e.id) || !key(e.record) || expected.has(e.id)) return unresolved;
    expected.set(e.id, e.record);
  }
  const observed = new Map();
  for (const a of j.arrivals) {
    if (!a || !key(a.id) || !expected.has(a.id) || a.record !== expected.get(a.id) ||
        observed.has(a.id) || !interval(a.range)) return unresolved;
    observed.set(a.id, a.range);
  }
  if (observed.size !== expected.size) return unresolved;

  const C = j.consumer;
  const entries = Array.from(expected.keys(), id => [id, observed.get(id)]);
  const input = [j.local, ...entries.map(([, range]) => range)];
  if (input.some(([lo]) => lo > C)) return { state: "inconsistent" };
  const r = input.map(([lo, hi]) => [lo, Math.min(hi, C)]);
  const readyLo = Math.max(...r.map(v => v[0]));
  const readyHi = Math.max(...r.map(v => v[1]));
  const positive = x => Math.max(0, x);
  const tail = r.length === 1 ? [0, 0] : [
    positive(Math.max(...r.slice(1).map(v => v[0])) - r[0][1]),
    positive(Math.max(...r.slice(1).map(v => v[1])) - r[0][0]),
  ];
  const branches = entries.map(([id], idx) => {
    const i = idx + 1;
    const other = r.filter((_, k) => i !== k);
    const lo = positive(r[i][0] - Math.max(...other.map(v => v[1])));
    const hi = positive(r[i][1] - Math.max(...other.map(v => v[0])));
    return { id, singleBranchCeiling: [lo, hi], certifiedLatest: lo > 0 };
  });
  return { state: r.every(([lo, hi]) => lo === hi) ? "exact" : "bounded",
    tail, residual: [C - readyHi, C - readyLo], branches };
}

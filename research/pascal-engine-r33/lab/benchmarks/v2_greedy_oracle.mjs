// SPDX-License-Identifier: MIT
// CPU reference only: finite FP32 scores, global token IDs, no CUDA calls.
// Inputs already contain exactly the valid entries; do not pass tile padding.
const better = (a,b) => a && (!b || a.score > b.score ||
  (a.score === b.score && a.id < b.id)) ? a : b;
export function greedyPartitionOracle(size, partitions, tile=1024) {
  if (!Number.isSafeInteger(size) || size < 1 || !Number.isSafeInteger(tile) ||
      tile < 1 || !Array.isArray(partitions)) return {state:"invalid"};
  const ranges = [];
  for (const p of partitions) {
    if (!p || !Number.isSafeInteger(p.first) || p.first < 0 || p.first > size ||
        !(Array.isArray(p.scores) || p.scores instanceof Float32Array) ||
        p.scores.length > size-p.first) return {state:"invalid"};
    if (p.scores.length) ranges.push(p);
  }
  ranges.sort((a,b)=>a.first-b.first);
  let next=0;
  for (const p of ranges) {
    if (p.first !== next) return {state:"invalid"};
    next+=p.scores.length;
  }
  if (next !== size) return {state:"invalid"};
  let result=null;
  for (const p of ranges) {
    let local=null;
    for (let i=0;i<p.scores.length;) {
      const end = i+Math.min(tile,p.scores.length-i);
      let best=null;
      for (;i<end;i++) {
        const score=p.scores[i];
        if (!Number.isFinite(score) || Math.fround(score) !== score) return {state:"non-fp32"};
        best=better({id:p.first+i,score},best);
      }
      local=better(best,local);
    }
    result=better(local,result);
  }
  return {state:"ok",...result};
}

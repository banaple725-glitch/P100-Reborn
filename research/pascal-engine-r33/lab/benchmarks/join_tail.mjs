// SPDX-License-Identifier: MIT
// A join-attribution method for explicit host-staged expert returns.
// All timestamps must be microseconds in one independently validated clock domain.
// arrival = result usable by the consumer after its required event, not DMA submission.
// expected = active auxiliary branches only. Missing is not inactive.
// This diagnostic does not predict full-step speed or change a formal acceptance gate.
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

export const analyze = (j)=>{
  if(j.clock_verified!==true || !Number.isFinite(j.local) || !Number.isFinite(j.consumer) || !Array.isArray(j.expected) || new Set(j.expected).size!==j.expected.length) return {state:"unresolved"};
  const ids=Object.keys(j.arrivals??{});
  if(ids.length!==j.expected.length || j.expected.some(k=>!Object.hasOwn(j.arrivals,k)||!Number.isFinite(j.arrivals[k])))return {state:"unresolved"};
  const ranks=[["local",j.local],...j.expected.map(k=>[k,j.arrivals[k]])].sort((a,b)=>b[1]-a[1]);
  if(j.consumer<ranks[0][1])return {state:"inconsistent"};
  const tail=ranks[0][1]-j.local, residual=j.consumer-ranks[0][1];
  return {state:"ok",tail,residual,singleBranchCeiling:tail>0?ranks[0][1]-ranks[1][1]:0,critical:ranks.filter(x=>x[1]===ranks[0][1]).map(x=>x[0])};
};

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const input = readFileSync(process.argv[2] ?? 0, 'utf8');
  for (const [i, line] of input.split(/\r?\n/).entries()) {
    if (!line.trim()) continue;
    const j = JSON.parse(line);
    console.log(JSON.stringify({ line: i + 1, step: j.step, layer: j.layer, join: j.join, ...analyze(j) }));
  }
}

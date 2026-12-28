// SPDX-License-Identifier: MIT
// CPU semantic reference for post-bias interleaved GPT-OSS expert projection.
export function gptOssSwiglu(interleaved){
  if (!(Array.isArray(interleaved)||interleaved instanceof Float32Array)||
      (interleaved.length&1)!==0)throw new RangeError("Expected complete gate/linear pairs");
  const out=[];
  for(let i=0;i<interleaved.length;i+=2){
    const [g,u]=[interleaved[i],interleaved[i+1]];
    if(!Number.isFinite(g)||!Number.isFinite(u))throw new RangeError("Expected finite inputs");
    const gate=Math.min(g,7), lin=Math.max(-7,Math.min(u,7)), x=1.702*gate;
    const e=Math.exp(-Math.abs(x));
    const s=x>=0?1/(1+e):e/(1+e);
    out.push((gate*s)*(lin+1));
  }
  return out;
}

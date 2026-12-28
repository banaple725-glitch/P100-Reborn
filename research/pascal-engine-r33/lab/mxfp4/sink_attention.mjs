// SPDX-License-Identifier: MIT
// One-head CPU bridge to the F15 normalized-output / natural-log LSE interface.
// Inputs: already scaled logits, absolute positions, fixed-size value vectors.
export function sinkAttention(slices,q,window,sink,dim){
  if(!Number.isSafeInteger(q)||q<0||!Number.isSafeInteger(window)||window<0||
     !Number.isSafeInteger(dim)||dim<=0||!Array.isArray(slices)||
     !(sink===-Infinity||Number.isFinite(sink)))throw new RangeError("Invalid query");
  const empty=()=>Array(dim).fill(0);
  const summarize=rows=>{
    if(!rows.length)return {lse:-Infinity,value:empty()};
    const m=rows.reduce((x,r)=>Math.max(x,r.score),-Infinity);
    let z=0;const v=empty();
    for(const r of rows){
      const w=Math.exp(r.score-m);z+=w;
      for(let j=0;j<dim;j++)v[j]+=w*r.value[j];
    }
    return {lse:m+Math.log(z),value:v.map(x=>x/z)};
  };
  const pos=new Set(), partials=Array.from(slices).map(slice=>{
    if(!Array.isArray(slice))throw new RangeError("Invalid slice");
    return summarize(Array.from(slice).filter(r=>{
      if(!r||!Number.isSafeInteger(r.pos)||r.pos<0||pos.has(r.pos))
        throw new RangeError("Duplicate or invalid position");
      pos.add(r.pos);
      if(r.pos>q||(window&&q-r.pos>=window))return false;
      if(!Number.isFinite(r.score)||!Array.isArray(r.value)||r.value.length!==dim||
         Array.from(r.value).some(x=>!Number.isFinite(x)))throw new RangeError("Invalid visible key");
      return true;
    }));
  });
  if(sink!==-Infinity)partials.push({lse:sink,value:empty()});
  const result=summarize(partials.filter(r=>r.lse!==-Infinity)
    .map(r=>({score:r.lse,value:r.value})));
  return {...result,partials};
}

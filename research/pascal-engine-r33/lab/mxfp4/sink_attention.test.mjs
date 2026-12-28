// SPDX-License-Identifier: MIT
import {sinkAttention} from "./sink_attention.mjs";
const eq=(a,b)=>a===b||Math.abs(a-b)<2e-12*Math.max(1,Math.abs(a),Math.abs(b));
const assert=(b,m)=>{if(!b)throw Error(m);};
const row=(pos,score,value)=>({pos,score,value:[value]});
let a=sinkAttention([[row(4,0,4)],[row(5,0,8)],[]],5,2,0,1);
assert(eq(a.value[0],4)&&eq(a.lse,Math.log(3))&&a.partials.length===4,"one sink");
a=sinkAttention([[row(3,999,99),row(4,0,8),row(6,999,99)]],5,2,0,1);
assert(eq(a.value[0],4)&&eq(a.lse,Math.log(2)),"causal + window edge");
a=sinkAttention([[],[row(6,0,5)]],5,0,7,1);
assert(a.value[0]===0&&a.lse===7,"sink only");
a=sinkAttention([[]],5,0,-Infinity,1);
assert(a.value[0]===0&&a.lse===-Infinity,"no valid inputs");
a=sinkAttention([[row(4,1000,8)]],5,0,1000,1);
assert(eq(a.value[0],4)&&eq(a.lse,1000+Math.log(2)),"stable large scores");
let rejected=false;
try{sinkAttention([[row(1,0,1)],[row(1,0,2)]],5,0,0,1);}catch(e){rejected=e instanceof RangeError;}
assert(rejected,"overlap");
let cases=0;
for(let seed=0;seed<32;seed++){
 const rows=Array.from({length:9},(_,i)=>({pos:20+i,score:((seed*13+i*7)%29-14)/2,value:[i-4,seed%11-i]}));
 for(const win of [0,1,2,5])for(const sink of [-Infinity,-9,0,9]){
  const q=19+seed%11;const mask=rows.filter(r=>r.pos<=q&&(win===0||r.pos>q-win));
  const den=sink===-Infinity?0:Math.exp(sink);
  const z=mask.reduce((s,r)=>s+Math.exp(r.score),den);
  const v=[0,1].map(j=>z?mask.reduce((s,r)=>s+Math.exp(r.score)*r.value[j],0)/z:0);
  for(const split of [0,1,5,9]){
   const a=sinkAttention([rows.slice(split),[],rows.slice(0,split)],q,win,sink,2);
   assert(eq(a.lse,z?Math.log(z):-Infinity)&&v.every((x,j)=>eq(x,a.value[j])),"dense oracle "+seed);
   cases++;
  }
 }
}
if(cases!==2048)throw Error("case count");

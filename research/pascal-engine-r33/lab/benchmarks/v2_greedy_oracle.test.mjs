// SPDX-License-Identifier: MIT
import { greedyPartitionOracle } from "./v2_greedy_oracle.mjs";
const verify = fn => {
const invoke=(size,parts,tile)=>fn(size,parts.map(([first,scores])=>({first,scores})),tile);
const expect=(condition,msg)=>{if(!condition)throw Error(msg);};
const result=(s,p,t,id,score)=>{const r=invoke(s,p,t);
  expect(r.state==="ok"&&r.id===id&&Object.is(r.score,score),JSON.stringify({r,id,score}));};
result(4,[[2,[7,7]],[0,[0,7]]],1,1,7);
result(2,[[1,[0]],[0,[-0]]],3,0,-0);
result(2,[[2,[]],[0,[-9,-8]]],1,1,-8);
result(3,[[0,[-9,-8,-10]]],2,1,-8);
expect(invoke(4,[[0,[1,1]],[1,[1]],[3,[1]]]).state==="invalid","compensated overlap+hole");
expect(invoke(3,[[0,[1]],[2,[1]]]).state==="invalid","hole");
expect(invoke(2,[[0,[1,1,1]]]).state==="invalid","padding");
for(const x of [NaN,Infinity,-Infinity,0.1])expect(invoke(1,[[0,[x]]]).state==="non-fp32","numeric policy");
const sz=248320;
const p=[];for(let i=0;i<9;i++){const lo=Math.floor(sz*i/9), hi=Math.floor(sz*(i+1)/9);const a=new Float32Array(hi-lo);a.fill(-1);p.push([lo,a]);}
p[2][1][4]=2;p[8][1][p[8][1].length-1]=2;
result(sz,p.slice().reverse(),1024,p[2][0]+4,2);
p[2][1][4]=-1;
result(sz,p.slice().reverse(),1024,sz-1,2);
let cases=0;
for(let size=1;size<=6;size++) for(let n=0;n<3**size;n++) {
  const scores=Array.from({length:size},(_,i)=>Math.floor(n/3**i)%3-1);
  const max=Math.max(...scores), id=scores.indexOf(max);
  for(let mask=0;mask<2**(size-1);mask++) {
    const parts=[];let lo=0;
    for(let j=1;j<=size;j++) if(j===size || ((mask>>(j-1))&1)) {
      parts.unshift([lo,scores.slice(lo,j)]);lo=j;
    }
    for(const tile of [1,2,5]){result(size,parts,tile,id,max);cases++;}
  }
}
return cases;

};
console.log(`v2_greedy_oracle: 13 targeted cases + ${verify(greedyPartitionOracle)} exhaustive cases passed`);

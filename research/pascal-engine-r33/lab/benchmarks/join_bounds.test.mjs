// SPDX-License-Identifier: MIT
import { analyzeJoinBounds } from "./join_bounds.mjs";
const run = (analyzeJoinBounds) => {
const eq=(a,b)=>{if(JSON.stringify(a)!==JSON.stringify(b))throw Error(JSON.stringify({a,b}));};
const row=(local, pair, consumer=120)=>({clock_verified:true,all_inputs_required:true,local,consumer,expected:pair.map(([id])=>({id,record:id+"-42"})),arrivals:pair.map(([id,range])=>({id,record:id+"-42",range}))});
const ref=row([100,102],[["a",[94,96]],["b",[103,105]],["c",[112,116]]]);
let s=analyzeJoinBounds(ref);
eq([s.state,s.tail,s.residual,s.branches.at(-1)],["bounded",[10,16],[4,8],{id:"c",singleBranchCeiling:[7,13],certifiedLatest:true}]);
s=analyzeJoinBounds(row([100,100],[["a",[115,115]],["b",[115,115]]]));
eq([s.state,s.tail,s.residual,s.branches.map(x=>x.singleBranchCeiling)],["exact",[15,15],[5,5],[[0,0],[0,0]]]);
s=analyzeJoinBounds(row([100,101],[]));
eq([s.tail,s.residual,s.branches],[[0,0],[19,20],[]]);
s=analyzeJoinBounds(row([100,105],[["a",[110,130]]]));
eq([s.tail,s.residual],[[5,20],[0,10]]);
for(const bad of [{...ref,clock_verified:false},{...ref,all_inputs_required:false},{...ref,arrivals:ref.arrivals.slice(1)},{...ref,arrivals:ref.arrivals.map((x,i)=>i?x:{...x,record:"a-43"})},{...ref,expected:[ref.expected[0],ref.expected[0],ref.expected[2]]},{...ref,arrivals:[...ref.arrivals,ref.arrivals[0]]},row([0,1],[["a",[8,1]]])])eq(analyzeJoinBounds(bad).state,"unresolved");
eq(analyzeJoinBounds(row([0,1],[["a",[121,122]]])).state,"inconsistent");
const ints=[];for(let l=0;l<=3;l++)for(let h=l;h<=4;h++)ints.push([l,h]);
const range=([l,h],c)=>Array.from({length:1+Math.min(h,c)-l},(_,i)=>l+i);
const bounds=a=>[Math.min(...a),Math.max(...a)];
let n=0;for(const l of ints)for(const a of ints)for(const b of ints) {
  const c=3, s=analyzeJoinBounds(row(l,[["a",a],["b",b]],c));
  const tail=[], residual=[], aa=[], bb=[];
  for(const x of range(l,c))for(const y of range(a,c))for(const z of range(b,c)){
    tail.push(Math.max(0,y-x,z-x));residual.push(c-Math.max(x,y,z));
    aa.push(Math.max(0,y-Math.max(x,z)));bb.push(Math.max(0,z-Math.max(x,y)));
  }
  eq([s.tail,s.residual,s.branches.map(v=>v.singleBranchCeiling)],[bounds(tail),bounds(residual),[bounds(aa),bounds(bb)]]);
  n++;
}
return n;
};
console.log(`12 targeted cases and ${run(analyzeJoinBounds)} exhaustive interval tuples passed`);

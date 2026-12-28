// SPDX-License-Identifier: MIT
import {decodeMxfp4Block} from "./mxfp4_fp16.mjs";
const assert=(x)=>{if(!x)throw Error("MXFP4 oracle mismatch");};
const signed=[0,.5,1,1.5,2,3,4,6,-0,-.5,-1,-1.5,-2,-3,-4,-6];
const bytes=Uint8Array.from({length:16},(_,i)=>i|((15-i)<<4));
const fp16=new Float16Array(32), ref=new Uint16Array(fp16.buffer);
for(let s=0;s<255;s++){
 const {bits,counts}=decodeMxfp4Block(bytes,s);
 const tally={exact:0,rounded:0,underflow:0,overflow:0,invalidScale:0};
 for(let i=0;i<32;i++){
  const code=(i&1)?15-(i>>1):i>>1, x=signed[code]*2**(s-127);
  fp16[i]=x; const y=fp16[i];
  assert(bits[i]===ref[i]);
  tally[Object.is(x,y)?"exact":!Number.isFinite(y)?"overflow":y===0?"underflow":"rounded"]++;
 }
 assert(Object.keys(tally).every(k=>tally[k]===counts[k]));
}
const nan=decodeMxfp4Block(bytes,255);
assert(nan.bits.every(x=>x===0x7e00) && nan.counts.invalidScale===32);
for(const [a,s] of [[new Uint8Array(15),123],[bytes,-1],[bytes,256],[bytes,1.5],[Array(16).fill(0),123]]){
 let rejected=false;
 try{decodeMxfp4Block(a,s);}catch(e){rejected=e instanceof RangeError;}
 assert(rejected);
}

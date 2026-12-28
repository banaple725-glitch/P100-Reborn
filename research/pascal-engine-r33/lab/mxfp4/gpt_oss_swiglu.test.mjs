// SPDX-License-Identifier: MIT
import {gptOssSwiglu} from "./gpt_oss_swiglu.mjs";
const check=(ok,msg)=>{if(!ok)throw Error(msg);};
const eq=(a,b)=>Math.abs(a-b)<=2e-13*Math.max(1,Math.abs(a),Math.abs(b));
const at=(g,u)=>gptOssSwiglu([g,u])[0];
check(at(1,0)>0.84,"+1 linear term");
check(at(1,-1)===0,"exact linear cancellation");
check(at(-20,1)<0&&Math.abs(at(-20,1))<1e-11,"no negative gate clamp");
check(at(9,10)===at(7,7)&&at(9,-10)===at(7,-7),"asymmetric/double clips");
check(eq(at(1,1),2/(1+Math.exp(-1.702)))&&!eq(at(1,1),2/(1+Math.exp(-1))),"alpha");
const v=gptOssSwiglu(new Float32Array([1,0,2,-1,-3,4]));
check(v.length===3&&v[0]===at(1,0)&&v[1]===0&&v[2]===at(-3,4),"interleaving");
for(const x of [[1],[NaN,0],[1,Infinity],new Array(2)]){
 let bad=false;try{gptOssSwiglu(x);}catch(e){bad=e instanceof RangeError;}check(bad,"invalid fixture");
}
let count=0;
for(let i=-32;i<=32;i++)for(let j=-32;j<=32;j++){
 const a=i/2,b=j/2,g=a>7?7:a,u=b<-7?-7:b>7?7:b;
 const expected=g/(1+Math.exp(-1.702*g))*(1+u);
 check(eq(expected,at(a,b)),"scalar mismatch");
 count++;
}
check(count===4225,"case count");

// SPDX-License-Identifier: MIT
import assert from 'node:assert/strict';
import { analyze } from './join_tail.mjs';
const x={clock_verified:true,local:100,consumer:120,expected:['a','b','c'],arrivals:{a:95,b:104,c:115}};
for(const [row,want] of [
 [x,['ok',15,5,11]],
 [{...x,arrivals:{a:115,b:115,c:95}},['ok',15,5,0]],
 [{...x,local:117},['ok',0,3,0]],
 [{...x,expected:[],arrivals:{}},['ok',0,20,0]],
 [{...x,consumer:112},['inconsistent']],
 [{...x,arrivals:{a:95,b:104}},['unresolved']],
 [{...x,clock_verified:false},['unresolved']],
]) {
 const q=analyze(row);
 assert.deepEqual([q.state,...(q.state==='ok'?[q.tail,q.residual,q.singleBranchCeiling]:[])],want);
}
console.log('PASS: seven synthetic join cases');

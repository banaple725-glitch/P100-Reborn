// SPDX-License-Identifier: MIT
// CPU oracle: decode one original MXFP4 block to IEEE binary16 bits.
const mag2=[0,1,2,3,4,6,8,12];
export function decodeMxfp4Block(bytes,scale){
  if(!(bytes instanceof Uint8Array)||bytes.length!==16||
     !Number.isInteger(scale)||scale<0||scale>255)throw new RangeError("Expected 16 bytes and uint8 scale");
  const bits=new Uint16Array(32);
  const counts={exact:0,rounded:0,underflow:0,overflow:0,invalidScale:0};
  for(let i=0;i<32;i++){
    if(scale===255){bits[i]=0x7e00;counts.invalidScale++;continue;}
    const code=(bytes[i>>1]>>((i&1)*4))&15, sign=(code&8)<<12, n=mag2[code&7];
    let v=0, kind="exact";
    if(n){
      const power=scale-128, e=power+Math.floor(Math.log2(n));
      if(e>=16){v=0x7c00;kind="overflow";}
      else if(e>=-14){v=((e+15)<<10)|(n*2**(power-e+10)-1024);}
      else{
        const units=n*2**(power+24), f=Math.floor(units), d=units-f;
        v=f+(d>0.5||(d===0.5&&(f&1))?1:0);
        if(v===0)kind="underflow";
        else if(v!==units)kind="rounded";
      }
    }
    bits[i]=sign|v;counts[kind]++;
  }
  return {bits,counts};
}

// Smooth noisy range measurements with a scalar Kalman filter using process variance 1 and measurement variance 9.
const sum = a => a.reduce((s,x)=>s+x,0)
const mean = a => sum(a)/a.length
const min = a => Math.min(...a)
const max = a => Math.max(...a)
const sorted = a => [...a].sort((x,y)=>x-y)
const median = a => {const b=sorted(a),i=b.length>>1;return b.length%2?b[i]:(b[i]+b[i-1])/2}
const sd = a => Math.sqrt(mean(a.map(x=>(x-mean(a))**2)))
const clamp = x => Math.max(.001,Math.min(99.999,x))
const slope = a => {const m=(a.length-1)/2;return a.reduce((s,x,i)=>s+x*(i-m),0)/a.reduce((s,x,i)=>s+(i-m)**2,0)}

function metric(a) {
  if (!Array.isArray(a) || a.length<4 || a.length>60 ||
      a.some(x=>!Number.isFinite(x)||x<0||x>1000000||!Number.isInteger(x)))
    throw new RangeError('Invalid observation window')
  const last=a[a.length-1],prev=a.slice(0,-1)
  return a.reduce(([m,p],x)=>{let k=(p+1)/(p+10);return [m+k*(x-m),(1-k)*(p+1)]},[a[0],1])[0]
}
if(typeof module!=='undefined') module.exports=metric

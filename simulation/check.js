const {rest,pose,mass,step}=require('./arm.js')
const assert=require('node:assert/strict')
const {hypot,cos,sin,PI}=Math
function energy([a,b,u,v]){
  const [A,C,D]=mass(b)
  return (A*u*u+2*C*u*v+D*v*v)/2
}
assert.deepEqual(step(rest,[0,0]),rest)
let free=[.7,1.4,2,-3], initial=energy(free)
for(let i=0;i<10000;i++)free=step(free,[0,0],.001,false)
assert(Math.abs(energy(free)-initial)<1e-8)
const start=pose(rest)
for(let j=0;j<8;j++){
  const f=[3*cos(j*PI/4),3*sin(j*PI/4)]
  let s=rest,peak=0
  for(let i=0;i<2000;i++){
    s=step(s,i<100?f:[0,0])
    const p=pose(s)
    if(i===0)assert(p.vx*f[0]+p.vy*f[1]>0)
    assert(Math.abs(hypot(p.x-p.ex,p.y-p.ey)-.28)<1e-10)
    const delta=hypot(p.x-start.x,p.y-start.y)
    peak=Math.max(peak,delta)
    if(i===1999)assert(delta<.0001)
  }
  console.log(j*45,Math.round(peak*1000),'mm')
}

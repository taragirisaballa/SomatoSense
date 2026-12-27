// Horizontal planar rigid rods. SI units, relative elbow angle.
const Arm = (() => {
  const L=.30, R=.28, m=1.5, n=1, B=n*L*R/2, D=n*R*R/3
  const rest=[Math.PI/6, Math.PI/2,0,0]
  const {sin,cos}=Math
  function pose([a,b,u,v]){
    const ex=L*cos(a), ey=L*sin(a), rx=R*cos(a+b), ry=R*sin(a+b)
    const x=ex+rx,y=ey+ry
    return {ex,ey,x,y,vx:-y*u-ry*v,vy:x*u+rx*v,rx,ry}
  }
  function mass(b){
    return [m*L*L/3+n*L*L+D+2*B*cos(b),D+B*cos(b),D]
  }
  function derivative(s,[fx,fy],hold=true){
    const [a,b,u,v]=s, {x,y,rx,ry}=pose(s)
    const [A,C,E]=mass(b), det=A*E-C*C
    const h=B*sin(b)
    const t1=x*fy-y*fx+h*(2*u*v+v*v)+(hold?18*(rest[0]-a)-3*u:0)
    const t2=rx*fy-ry*fx-h*u*u+(hold?9*(rest[1]-b)-1*v:0)
    return [u,v,(E*t1-C*t2)/det,(A*t2-C*t1)/det]
  }
  function step(s,f,dt=.001,hold=true){
    const slope=(k,t)=>derivative(s.map((x,i)=>x+t*dt*k[i]),f,hold)
    const a=derivative(s,f,hold),b=slope(a,.5),c=slope(b,.5),d=slope(c,1)
    return s.map((x,i)=>x+dt*(a[i]+2*b[i]+2*c[i]+d[i])/6)
  }
  return {rest,pose,mass,step}
})()
if(typeof module!=='undefined') module.exports=Arm

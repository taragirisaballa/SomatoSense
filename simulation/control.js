// Compare identical hand-space control gains. Input in mm, command in N.
function correction(xy){
  if(!xy)return [0,0]
  const gain=Math.min(.03,1.5/Math.max(1e-9,Math.hypot(...xy)))
  return xy.map(v=>-gain*v)
}
if(typeof module!=='undefined')module.exports=correction

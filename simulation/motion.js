// Velocity is expressed in mm per 40 ms bin. Never integrate the lead twice.
class Motion {
  constructor(mode,model){
    this.mode=mode
    this.model=model
  }
  velocity(counts){
    const {w,b}=this.model
    return b.map((x,i)=>counts.reduce((sum,c,j)=>sum+c*w[j][i],x))
  }
  observe(z,frames){
    const xy=this.update(z,z?this.velocity(frames.flat()):null)
    if(!['delayed','compensated'].includes(this.mode))return xy
    const prev=this.pending
    this.pending=xy
    return prev
  }
  update(z,v){
    if(!z){
      this.state=this.radius=this.v=null
      return
    }
    this.v=v
    this.state=!this.state||this.mode==='raw'?z.slice():
      z.map((x,i)=>.5*(x+this.state[i]+v[i]))
    this.radius=this.model.radii?.[this.mode]
    return ['lead','compensated'].includes(this.mode)?this.state.map((x,i)=>x+v[i]):this.state.slice()
  }
}
if(typeof module!=='undefined')module.exports=Motion

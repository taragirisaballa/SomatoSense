// Isotropic random walk in mm. One update per 40 ms observation.
class Estimator {
  constructor(mode,{q,r}){
    this.mode=mode
    this.q=q
    this.r=r
  }
  update(z){
    if(!z){
      this.xy=null
      this.radius=null
      return
    }
    if(!this.xy || this.mode==='raw'){
      this.xy=z.slice()
      this.p=this.r
    }else{
      const d=z.map((x,i)=>x-this.xy[i])
      let prior=this.p+this.q
      if(this.mode==='adaptive'){
        // Large innovations may signal abrupt motion. Limit variance inflation.
        const surprise=Math.hypot(...d)**2/(2*(prior+this.r))
        prior=this.p+this.q*Math.min(8,Math.max(.25,surprise))
      }
      const gain=prior/(prior+this.r)
      this.xy=this.xy.map((x,i)=>x+gain*d[i])
      this.p=(1-gain)*prior
    }
    this.radius=Math.sqrt(-2*Math.log(.1)*this.p)
    return this.xy
  }
}
if(typeof module!=='undefined')module.exports=Estimator

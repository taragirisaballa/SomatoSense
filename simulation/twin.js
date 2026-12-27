// Physical samples in metres and m/s. Predictions in mm from simulated rest.
class Twin {
  constructor(model, sampled=false) {
    this.model=model
    this.sampled=sampled
    this.sum=[0,0,0,0]
    this.frames=[]
    this.samples=0
    this.previous=null
    this.seed=42
  }
  poisson(rate) {
    let p=1,k=0
    do {
      this.seed=(1664525*this.seed+1013904223)>>>0
      p*=this.seed/4294967296
      k++
    } while(p>Math.exp(-rate))
    return k-1
  }
  encode(hand) {
    const {mean,std,w,b,centers,radius}=this.model
    const x=[...hand,Math.hypot(hand[4],hand[5]),Math.hypot(hand[6],hand[7]),
             Math.hypot(hand[6]-hand[4],hand[7]-hand[5])]
    const z=x.map((a,i)=>(a-mean[i])/std[i])
    let nearest=Infinity
    for(const ref of centers){
      let d=0
      for(let i=0;i<8;i++)d+=(z[i]-ref[i])**2
      nearest=Math.min(nearest,d)
    }
    const ratio=Math.sqrt(nearest)/radius
    if(!Number.isFinite(ratio)||ratio>1)return {ratio}
    const rates=b.slice()
    z.forEach((v,i)=>w[i].forEach((a,j)=>rates[j]+=a*Math.tanh(v/2)))
    return {ratio,rates:rates.map(Math.exp)}
  }
  decode(counts) {
    const {B,W,home}=this.model
    const xy=B.map((v,i)=>v-1000*home[i])
    counts.flat().forEach((a,j)=>{xy[0]+=W[j][0]*a;xy[1]+=W[j][1]*a})
    return xy
  }
  tick(p,rest) {
    const {home}=this.model
    const sample=[home[0]+p.x-rest.x,home[1]+p.y-rest.y,p.vx,p.vy]
    sample.forEach((v,i)=>this.sum[i]+=v)
    if(++this.samples%40)return
    const current=this.sum.map(v=>v/40)
    this.sum.fill(0)
    // Deliver the prediction only when its 40 ms response interval has ended.
    const result=this.pending
    if(this.previous){
      const a=this.previous
      this.pending=this.encode([a[0],a[1],current[0],current[1],a[2],a[3],current[2],current[3]])
    }
    this.previous=current
    if(!result)return
    if(!result.rates){this.frames=[];return result}
    result.counts=this.sampled?result.rates.map(r=>this.poisson(r)):result.rates
    this.frames.push(result.counts)
    if(this.frames.length>3)this.frames.shift()
    if(this.frames.length===3)result.xy=this.decode(this.frames)
    return result
  }
}
if(typeof module!=='undefined')module.exports=Twin

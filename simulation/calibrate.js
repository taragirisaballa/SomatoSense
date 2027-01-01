const fs=require('node:fs'),assert=require('node:assert/strict'),Motion=require('./motion')
const {runs,model,check}=JSON.parse(fs.readFileSync('work/motion.json'))
const Estimator=require('./estimate')
const recordings=JSON.parse(fs.readFileSync('work/observations.json'))
const modes=['raw','pv','lead','delayed','compensated','smooth','kalman','adaptive']
function errors(trial,mode,params){
  const delayed=['delayed','compensated'].includes(mode)
  const legacy=mode==='kalman'||mode==='adaptive'
  const filter=legacy?new Estimator(mode,params):new Motion(delayed?(mode==='delayed'?'pv':'lead'):mode,{})
  const errors=[]
  trial.obs.forEach((z,i)=>{
    const xy=filter.update(z.slice(0,2),mode==='smooth'?[0,0]:z.slice(2))
    const truth=trial.truth[i+Number(delayed)]
    if(truth)errors.push({e:Math.hypot(...xy.map((x,j)=>x-truth[j])),scale:legacy?filter.radius:1})
  })
  return errors
}
function radius(trials,mode,params){
  const e=trials.flatMap(t=>errors(t,mode,params)).map(s=>s.e/s.scale).sort((a,b)=>a-b)
  return e[Math.ceil(.9*e.length)-1]
}
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length
const rows=['mode,block,group,frames,rmse_mm,coverage90,radius_mm']
for(const mode of modes){
  const scores=runs.flatMap(({inner,test},block)=>{
    const params=recordings.find(t=>t.block===block).params
    const factor=radius(inner,mode,params)
    return test.flatMap(t=>errors(t,mode,params).map(({e,scale})=>({block,r:factor*scale,e,group:t.bump?'bump':'reach'})))
  })
  for(const k of ['all',0,1,2,3])for(const group of ['all','bump','reach']){
    const a=scores.filter(s=>(k==='all'||s.block===k)&&(group==='all'||s.group===group))
    const rmse=Math.sqrt(mean(a.map(s=>s.e**2)))
    assert(Number.isFinite(rmse))
    rows.push([mode,k,group,a.length,rmse,mean(a.map(s=>+(s.e<=s.r))),mean(a.map(s=>s.r))].join(','))
  }
}
const trials=runs.flatMap(x=>x.test)
model.radii=Object.fromEntries(modes.slice(0,3).map(m=>[m,radius(trials,m)]))
model.factors={}
for(const m of ['kalman','adaptive']){
  const ratios=runs.flatMap(({test},block)=>{
    const params=recordings.find(t=>t.block===block).params
    return test.flatMap(t=>errors(t,m,params).map(s=>s.e/s.scale))
  }).sort((a,b)=>a-b)
  model.factors[m]=ratios[Math.ceil(.9*ratios.length)-1]
}
const f=new Motion('lead',model)
f.velocity(check[0]).forEach((v,i)=>assert(Math.abs(v-check[1][i])<1e-8))
assert.deepEqual(f.update([0,0],[1,2]),[1,2])
assert.deepEqual(f.update([1,2],[1,2]),[2,4])
f.update(null)
assert.deepEqual(f.update([0,0],[1,2]),[1,2])
for(const group of [true,false]){
  const pairs=trials.filter(t=>t.bump===group).flatMap(t=>t.obs.map((z,i)=>[z.slice(2),t.truth[i].slice(2)]))
  for(const scale of [0,1])console.log(group?'bump':'reach',scale?'decoded':'zero','velocity RMSE mm/s',
    25*Math.sqrt(mean(pairs.map(([v,u])=>Math.hypot(...v.map((x,j)=>scale*x-u[j]))**2))))
}
fs.writeFileSync('outputs/motion.csv',rows.join('\n')+'\n')
fs.writeFileSync('simulation/velocity.js','const VELOCITY='+JSON.stringify(model)+'\n' +
  "if(typeof module!=='undefined')module.exports=VELOCITY\n")

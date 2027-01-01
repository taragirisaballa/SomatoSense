const fs=require('node:fs'),assert=require('node:assert/strict')
const Twin=require('./twin'),Arm=require('./arm'),correct=require('./control')
const Estimator=require('./estimate'),scales=require('./scales')
const Motion=require('./motion'),velocity=require('./velocity')
const motion=process.argv.includes('--motion')
const model=JSON.parse(fs.readFileSync(__dirname+'/model.js','utf8').slice(12,-2))
const home=Arm.pose(Arm.rest)
function run(mode,seed,axis,n){
  const twin=new Twin(model,true),filter=motion?new Motion(mode,velocity):new Estimator(mode,scales)
  twin.seed=seed
  let state=Arm.rest,u=[0,0],loss=0,late=0,gaps=0
  const commands=[]
  for(let t=-400;t<1000;t++){
    const p=Arm.pose(state)
    if(t>=100){
      const d=1000*Math.hypot(p.x-home.x,p.y-home.y)
      loss+=d*d
      if(t>=800)late+=d*d
    }
    state=Arm.step(state,u.map((x,i)=>x+(t>=0&&t<100?n*axis[i]:0)))
    const r=twin.tick(p,home)
    if(!r)continue
    const xy=motion?filter.observe(r.xy,twin.frames):filter.update(r.xy)
    u=correct(mode==='passive'?null:xy)
    if(t>=0){
      commands.push(u)
      if(!xy)gaps++
    }
  }
  assert.equal(commands.length,25)
  assert(Number.isFinite(loss))
  return {commands,metrics:[Math.sqrt(loss/900),Math.sqrt(late/200),gaps]}
}
const rows=['mode,seed,degrees,N,recovery_mm,late_mm,gaps,first_0.1N_ms,net120_N,net160_N,net200_N']
const modes=motion?['passive','raw','pv','lead','delayed','compensated']:['passive','raw','kalman','adaptive']
const start=motion?200:100
for(const mode of modes){
  for(let seed=start;seed<start+(mode==='passive'?1:10);seed++){
    const sham=run(mode,seed,[0,0],0)
    rows.push([mode,seed,'',0,...sham.metrics,'','','',''].join(','))
    for(let deg=motion?11.25:22.5;deg<360;deg+=45)for(const n of [1,3,5]){
      const a=deg*Math.PI/180,axis=[Math.cos(a),Math.sin(a)]
      const {commands,metrics}=run(mode,seed,axis,n)
      // Opposing force relative to a matched no-pulse run.
      const net=commands.map((u,t)=>axis.reduce((s,x,i)=>s+x*(sham.commands[t][i]-u[i]),0))
      assert(Math.abs(net[0])<1e-10)
      const first=net.slice(0,5).findIndex(x=>x>=.1)
      rows.push([mode,seed,deg,n,...metrics,first<0?'':40*(first+1),...net.slice(2,5)].join(','))
    }
  }
}
fs.writeFileSync(motion?'outputs/motion_recovery.csv':'outputs/recovery.csv',rows.join('\n')+'\n')

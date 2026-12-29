const fs=require('node:fs'),assert=require('node:assert/strict')
const Twin=require('./twin'),Arm=require('./arm'),correct=require('./control')
const model=JSON.parse(fs.readFileSync(__dirname+'/model.js','utf8').slice(12,-2))
const rest=Arm.pose(Arm.rest)
function run(mode,recurrent,sampled,seed,deg,n){
  const twin=new Twin(model,sampled,recurrent)
  twin.seed=seed
  let state=Arm.rest, command=[0,0], loss=0, effort=0, gaps=0, late=0
  const a=deg*Math.PI/180,pulse=[n*Math.cos(a),n*Math.sin(a)]
  for(let t=-400;t<1000;t++){
    const p=Arm.pose(state),xy=[1000*(p.x-rest.x),1000*(p.y-rest.y)]
    if(t>=100){
      loss+=Math.hypot(...xy)**2
      effort+=Math.hypot(...command)**2
      if(t>=800)late+=Math.hypot(...xy)**2
    }
    const f=t>=0&&t<100?pulse:[0,0]
    state=Arm.step(state,f.map((x,i)=>x+command[i]))
    const r=twin.tick(p,rest)
    if(r){
      if(t>=0&&!r.xy)gaps++
      command=correct(mode==='truth'?xy:mode==='decoded'?r.xy:null)
    }
    assert(Math.hypot(...command)<=1.500001)
  }
  return [Math.sqrt(loss/900),Math.sqrt(late/200),Math.sqrt(effort/900),gaps]
}
const rows=['mode,recurrent,sampled,seed,degrees,newtons,recovery_rms_mm,last200_rms_mm,command_rms_N,missing_of_25']
for(const mode of ['passive','truth','decoded']){
  for(const recurrent of mode==='decoded'?[false,true]:[false]){
    for(const sampled of mode==='decoded'?[false,true]:[false]){
      const results=[]
      for(let seed=42;seed<(sampled?52:43);seed++)for(let deg=0;deg<360;deg+=45)for(const n of [0,1,3,5]){
        if(!n&&deg)continue
        const metrics=run(mode,recurrent,sampled,seed,deg,n)
        rows.push([mode,recurrent,sampled,seed,deg,n,...metrics].join(','))
        if(n)results.push(metrics)
      }
      console.log(mode,recurrent,sampled,results[0].map((_,i)=>results.reduce((v,r)=>v+r[i],0)/results.length))
    }
  }
}
fs.writeFileSync('outputs/control.csv',rows.join('\n')+'\n')

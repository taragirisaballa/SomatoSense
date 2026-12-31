const Estimator=require('./estimate'),fs=require('node:fs'),assert=require('node:assert/strict')
const trials=JSON.parse(fs.readFileSync('work/observations.json'))
const rows=['mode,block,group,trials,rmse_mm,last_frame_rmse_mm,coverage90,mean_radius_mm']
for(const mode of ['raw','kalman','adaptive']){
  for(const block of ['all',0,1,2,3])for(const group of ['all','bump','reach']){
    const subset=trials.filter(t=>(block==='all'||block===t.block)&&(group==='all'||t.bump===(group==='bump')))
    let count=0,sum=0,last=0,hits=0,radius=0
    for(const {params,z,truth} of subset){
      const filter=new Estimator(mode,params)
      z.forEach((v,i)=>{
        const xy=filter.update(v)
        const error=Math.hypot(...xy.map((x,j)=>x-truth[i][j]))
        sum+=error**2
        if(i===z.length-1)last+=error**2
        hits+=error<=filter.radius
        radius+=filter.radius
        count++
      })
      assert.equal(filter.update(null),undefined)
      assert.deepEqual(filter.update(z[0]),z[0])
    }
    assert(Number.isFinite(sum)&&count>0)
    rows.push([mode,block,group,subset.length,Math.sqrt(sum/count),Math.sqrt(last/subset.length),hits/count,radius/count].join(','))
  }
}
fs.writeFileSync('outputs/estimation.csv',rows.join('\n')+'\n')

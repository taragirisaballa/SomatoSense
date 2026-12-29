const fs=require('node:fs'),assert=require('node:assert/strict')
const Arm=require('./arm'),Twin=require('./twin')
const model=JSON.parse(fs.readFileSync(__dirname+'/model.js','utf8').slice(12,-2))
const [hand,expected,positions]=JSON.parse(fs.readFileSync('work/parity.json'))
const twin=new Twin(model)
const rates=hand.map(x=>twin.encode(x).rates)
function close(a,b){a.forEach((v,i)=>assert(Math.abs(v-b[i])<1e-8))}
rates.forEach((r,i)=>close(r,expected[i]))
positions.forEach((p,i)=>close(twin.decode(rates.slice(i,i+3)),p.map((v,j)=>v-model.home[j]*1000)))
assert(!twin.encode(Array(8).fill(100)).rates)
const rows=['degrees,force_N,screened_bins,outside,available_predictions,peak_mm']
for(let deg=0;deg<360;deg+=45)for(let n=1;n<=8;n++){
  const gen=new Twin(model),home=Arm.pose(Arm.rest),a=deg*Math.PI/180
  let s=Arm.rest.slice(),outside=0,total=0,available=0,peak=0
  for(let t=-200;t<600;t++){
    const p=Arm.pose(s),result=gen.tick(p,home)
    if(t>=0&&result){
      total++;outside+=Number(!result.rates);available+=Number(!!result.xy)
    }
    peak=Math.max(peak,1000*Math.hypot(p.x-home.x,p.y-home.y))
    s=Arm.step(s,t>=0&&t<100?[n*Math.cos(a),n*Math.sin(a)]:[0,0])
  }
  rows.push([deg,n,total,outside,available,peak].join(','))
}
fs.writeFileSync('outputs/arm_sweep.csv',rows.join('\n')+'\n')
const home=Arm.pose(Arm.rest)
const noisy=new Twin(model,true)
function feed(p){
  let r
  for(let i=0;i<240;i++)r=noisy.tick(p,home)
  return r
}
assert(feed(home).counts.every(Number.isInteger))
assert(!feed({...home,x:home.x+1}).xy)
assert(feed(home).xy.every(Number.isFinite))
assert.equal(rows.length,65)
const recurrent=new Twin(model,false,true)
const ref=JSON.parse(fs.readFileSync('work/recurrent_check.json'))
hand.forEach((x,i)=>close(recurrent.respond(recurrent.encode(x)).rates,ref[i]))
recurrent.respond({ratio:2})
assert.equal(Math.hypot(...recurrent.state),0)

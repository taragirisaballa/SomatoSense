"""Run from project root with the labeled NWB file as argument."""
import sys, h5py, numpy as np
from pathlib import Path
out=Path('outputs')
out.mkdir(exist_ok=True)
f=h5py.File(sys.argv[1],'r')
t=f['intervals/trials']
u=f['units']
g=f['processing/behavior']
ix=np.flatnonzero(np.isin(t['split'][:],[b'train',b'val']))
tr=t['split'][:][ix]==b'train'
va=~tr
on=np.rint(t['move_onset_time'][:][ix]*1000).astype(int)
bump=1000*t['bump_time'][:][ix]-on
hit=np.isfinite(bump)
ms=np.arange(-100,241,20)
times=on[:,None]+ms
assert np.all(on-300>=1000*t['start_time'][:][ix])
assert np.all(on+240<=1000*t['stop_time'][:][ix])
obs=u['obs_intervals'][:].reshape(len(u['id']),-1,2)*1000
assert all((((a-300)>=obs[:,:,0])&((a+240)<obs[:,:,1])).any(1).all() for a in on)
# All recorded units, including NLB challenge held-out units. No future spikes.
units=np.split(u['spike_times'][:]*1000,u['spike_times_index'][:-1])
assert all(np.all(np.diff(s)>=0) for s in units)
def counts(lag):
 return np.stack([np.searchsorted(s,times-lag-1e-7) for s in units],axis=-1)
edges=[counts(i) for i in (0,50,100,200)]
X=np.concatenate([a-b for a,b in zip(edges,edges[1:])],axis=2)
def read(name):
 v=g[name]
 assert v['starting_time'][()]==0 and v['starting_time'].attrs['rate']==1000
 d=v['data']
 print(name,d.shape,d.attrs['unit'],d.attrs.get('conversion'))
 return d.attrs["conversion"]*np.stack([d[a-100:a+241:20,:2] for a in on])
Y=np.concatenate([read('hand_pos')*1000,read('hand_vel')*1000,read('force')],axis=2)
assert np.isfinite(Y).all() and (Y.std(1)>0).all()
print('active units',sum(X[tr,:,:65].sum((0,1))>0),'train/val',tr.sum(),va.sum())
def ridge(train, explain=False):
 x=X[train].reshape(-1,X.shape[-1])
 y=Y[train].reshape(-1,6)
 mu=x.mean(0)
 sd=x.std(0)
 sd[sd==0]=1
 z=(x-mu)/sd
 w=np.linalg.solve(z.T@z+len(x)*.1*np.eye(z.shape[1]),z.T@(y-y.mean(0)))
 pred=(X-mu)/sd@w+y.mean(0)
 if explain:
  return pred, (mu,sd,w,y.mean(0))
 return pred
P,decoder=ridge(tr,explain=True)
avg=Y[tr].mean((0,1))
clock=Y[tr].mean(0)
rng=np.random.default_rng(42)
shuffled=P.copy()
for group in (va&hit,va&~hit):
 shuffled[group]=P[rng.permutation(np.flatnonzero(group))]
def sq(a):
 return (a.reshape(*a.shape[:-1],3,2)**2).sum(-1)
for name,mask in [('all',va),('bump',va&hit),('reach',va&~hit)]:
 print(name,mask.sum())
 for label,pred in [('mean',avg),('clock',clock),('shuffle',shuffled),('ridge',P)]:
  e=sq((pred-Y)[mask]).mean((0,1))
  print(label,'RMSE',np.sqrt(e).round(3),'R2',(1-e/sq(Y[mask]-Y[mask].mean((0,1))).mean((0,1))).round(3))
err=np.sqrt(sq(P-Y).mean(1))
ids=np.flatnonzero(va&hit)
i=ids[np.argsort(err[ids,0])[len(ids)//2]]
print('example',ix[i],t['bump_dir'][ix[i]],bump[i],err[i])
print('peak force',np.linalg.norm(Y[i,:,4:],axis=1))

# Training-only out-of-fold errors give empirical, time-specific reference bands.
res=np.zeros_like(Y)
for fold in np.array_split(rng.permutation(np.flatnonzero(tr)),5):
 fit=tr.copy()
 fit[fold]=False
 res[fold]=Y[fold]-ridge(fit)[fold]
band=np.quantile(abs(res[tr]),.9,axis=0)
for mask in (va,va&hit):
 print('pointwise coverage', (abs(P-Y)[mask]<=band).mean((0,1)).round(3))
np.savetxt(out/'errors.csv',np.column_stack([ix[va],hit[va],err[va]]),delimiter=',',header='trial,bump,position_mm,velocity_mm_s,force_N',comments='')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(3,2,figsize=(10,7.5),sharex=True)
x=ms-bump[i]
for j,ax in enumerate(axes.flat):
 y=P[i,:,j]
 ax.fill_between(x,y-band[:,j],y+band[:,j],color='#d4eeee',label='90% training error band')
 ax.axvline(0,color='#ba5626',ls=':',lw=1.6)
 ax.plot(x,y,color='#007d78',lw=2,label='Neural estimate')
 ax.plot(x,Y[i,:,j],color='#172944',lw=2,label='Recorded')
 ax.set_ylabel(['Position (mm)','Velocity (mm/s)','Force (N)'][j//2])
 ax.spines[['top','right']].set_visible(False)
 ax.grid(axis='y',alpha=.15)
 if j<2:ax.set_title('XY'[j]+' axis',loc='left')
 if j>=4:ax.set_xlabel('Time from recorded bump (ms)')
fig.subplots_adjust(left=.11,right=.97,top=.79,bottom=.1,hspace=.3,wspace=.31)
fig.text(.06,.94,f'SomatoSense    /    Validation trial {ix[i]}    /    {t["bump_dir"][ix[i]]:.0f}° bump',fontsize=17,weight='bold')
fig.text(.06,.895,'Orange line marks the bump. Trial chosen by median position error among held-out bumps.',fontsize=10)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.05,.89),ncol=3,frameon=False)
fig.savefig(out/'bump.png',dpi=160)

# Paired trial bootstrap, conditional on the fitted readout.
boot=np.random.default_rng(100)
for label,mask in [('all',va),('bump',va&hit),('reach',va&~hit)]:
 idx=boot.choice(np.flatnonzero(mask),(2000,mask.sum()))
 def rmse(pred):
  return np.sqrt(sq(pred-Y).mean(1)[idx].mean(1))
 gain=rmse(clock)-rmse(P)
 print(label,'clock minus ridge RMSE 95% CI',np.percentile(gain,[2.5,97.5],axis=0).round(3))
print('position difference vs velocity correlation',np.corrcoef(
 (np.diff(Y[:,:,:2],axis=1)/.02).ravel(),
 ((Y[:,1:,2:4]+Y[:,:-1,2:4])/2).ravel())[0,1])
print('validation bump times relative to movement (ms)',np.percentile(bump[va&hit],[0,50,100]))

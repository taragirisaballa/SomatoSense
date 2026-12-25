"""Stochastic latent-state feedback, downstream recovery and drift checks."""
import csv
import numpy as np
import matplotlib.pyplot as plt
from recurrent import rollout, blocks, OUT
from noise_audit import readout, history, vector_loss

REPS = 50


def main():
    d = np.load('work/recurrent.npz')
    rt = np.load('work/roundtrip.npz')
    assert np.array_equal(d['ids'],rt['ids'])
    y,bump,truth = d['y'],d['bump'],rt['truth']
    rng = np.random.default_rng(42)
    names = ['Recorded','Physical','Recursive','Unforced','Half feedback']
    totals = np.zeros((5,3))
    curves = np.zeros((5,8))
    lag = np.zeros((5,2))
    drift = []
    maxima = np.zeros(5)
    generated = np.zeros_like(y)
    latent = np.zeros((*y.shape[:2],10))
    for k in range(4):
        s = np.load(f'work/state{k}.npz')
        mask = blocks(len(y))==k
        w,b = readout(y,truth,~mask)
        projection = s['mu'],s['axes']
        def model(name):
            return tuple(s[name+str(j)] for j in range(4))
        def accumulate(j,z,reps):
            err = history(z)@w+b-truth[mask]
            totals[j] += vector_loss(err**2).sum(0)/reps
            curves[j] += z[bump[mask]].sum((0,2))/reps
            residual = z-d['Physical'][mask]
            lag[j] += np.array([(residual[:,1:]*residual[:,:-1]).sum(),
                                (residual[:,:-1]**2).sum()])/reps
        accumulate(0,y[mask],1)
        for rep in range(REPS):
            accumulate(1,rng.poisson(d['Physical'][mask]),REPS)
            p,z,h = rollout(model('Hybrid'),projection,s['physical'],8,rng)
            maxima[2] = max(maxima[2],p.max())
            if rep==0:
                generated[mask],latent[mask] = z,h
            accumulate(2,z,REPS)
            accumulate(3,rollout(model('History'),projection,None,8,rng,mask.sum())[1],REPS)
        damp_rng = np.random.default_rng(100+k)
        for _ in range(REPS):
            p,z,h = rollout(model('Hybrid'),projection,s['physical'],8,damp_rng,gain=.5)
            maxima[4] = max(maxima[4],p.max())
            accumulate(4,z,REPS)
        # No physical inputs or test spikes. Extrapolation beyond the trained horizon.
        for gain in (1.,.5):
            p,z,h = rollout(model('History'),projection,None,250,np.random.default_rng(800+k),128,gain)
            assert np.isfinite(p).all()
            drift.append([k,gain,z[:,:8].mean()/.04,z[:,-25:].mean()/.04,p.max(),
                          np.linalg.norm(h,axis=2).max()])
    print('Driven maxima, full and half',maxima[2],maxima[4])
    np.savez('work/free_run.npz',ids=d['ids'],generated=generated,latent=latent)
    curves /= bump.sum()*65*.04
    rmse = np.sqrt(totals/len(y))
    with (OUT/'free_run.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('source,pos_mm,velocity_mm_s,force_N,peak_bump_Hz,peak_center_ms,residual_slope'.split(','))
        for j,name in enumerate(names):
            writer.writerow([name,*rmse[j],curves[j].max(),40*curves[j].argmax()-60,lag[j,0]/lag[j,1]])
    with (OUT/'drift.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('block,gain,first320ms_Hz,last1s_Hz,max_expected_count,max_state_norm'.split(','))
        writer.writerows(drift)
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    colors = ['#1b344c','#c05621','#007664','#826093','#ad8520']
    for j,name in enumerate(names):
        axes[0].plot(np.arange(-60,221,40),curves[j],'.-',color=colors[j],label=name)
    axes[0].set(xlabel='Time from movement marker (ms)',ylabel='Mean firing rate (Hz)',title='Bump trials')
    axes[0].legend(frameon=False,fontsize=7)
    axes[1].barh(names,rmse[:,0],color=colors)
    axes[1].set(xlabel='Position RMSE (mm)',title='Same decoder across all trials')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'free_run.png',dpi=150)


if __name__=='__main__':
    main()

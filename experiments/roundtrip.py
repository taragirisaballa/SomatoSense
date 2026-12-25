"""Use the same real-spike decoder for every source on each held-out block."""
import h5py
import csv
import numpy as np
import matplotlib.pyplot as plt
from encoding import START, OUT, blocks


def history(a):
    return np.concatenate([a[:,:-2],a[:,1:-1],a[:,2:]],axis=2)


def main():
    d = np.load('work/dynamic.npz')
    ids,y,bump = d['ids'],d['y'],d['bump']
    with h5py.File('work/full.nwb') as f:
        t = f['intervals/trials']
        keep = np.isin(t['split'][:],[b'train',b'val'])
        assert np.array_equal(ids,t['id'][:][keep])
        on = np.rint(t['move_onset_time'][:][keep]*1000).astype(int)
        def target(name):
            v = f['processing/behavior/'+name+'/data']
            scale = 1 if name=='force' else 1000
            return np.stack([v[a+START[2:]+39,:2] for a in on])*v.attrs['conversion']*scale
        truth = np.dstack([target(k) for k in ('hand_pos','hand_vel','force')])
    rng = np.random.default_rng(42)
    fold = blocks(len(ids))
    inputs = history(y)
    names = ['Mean','Recorded','Original mean','Dynamic mean','Shuffled','Original sampled','Dynamic sampled']
    errors = {name:np.zeros((len(ids),3)) for name in names}
    paths = {name:np.zeros_like(truth) for name in names}
    for k in range(4):
        test = fold==k
        a = inputs[~test].reshape(-1,inputs.shape[2])
        b = truth[~test].reshape(-1,6)
        mu,sd,base = a.mean(0),a.std(0),b.mean(0)
        sd[sd==0] = 1
        z = (a-mu)/sd
        w = np.linalg.solve(z.T@z+.1*len(z)*np.eye(z.shape[1]),z.T@(b-base))

        def evaluate(name,counts=None,reps=1):
            pred = base if counts is None else (history(counts)-mu)/sd@w+base
            paths[name][test] += pred/reps
            diff = (pred-truth[test]).reshape(test.sum(),-1,3,2)
            errors[name][test] += (diff**2).sum(-1).mean(1)/reps

        evaluate('Mean')
        evaluate('Recorded',y[test])
        evaluate('Original mean',d['All'][test])
        evaluate('Dynamic mean',d['Dynamic'][test])
        pick = np.flatnonzero(test)
        for _ in range(50):
            for flag in (True,False):
                idx = test & (bump==flag)
                pick[bump[test]==flag] = rng.permutation(np.flatnonzero(idx))
            evaluate('Shuffled',d['Dynamic'][pick],50)
            evaluate('Original sampled',rng.poisson(d['All'][test]),50)
            evaluate('Dynamic sampled',rng.poisson(d['Dynamic'][test]),50)
    np.savez('work/roundtrip.npz',ids=ids,truth=truth,**paths)
    with (OUT/'roundtrip.csv').open('w') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(['group','source','position_mm','velocity_mm_s','force_N'])
        for group,mask in [('All',ids>=0),('Reach',~bump),('Bump',bump)]:
            for name,e in errors.items():
                writer.writerow([group,name,*np.sqrt(e[mask].mean(0))])
    fig,axes = plt.subplots(1,3,figsize=(12,4),layout='constrained')
    i = list(ids).index(800)
    for ax,j,label in zip(axes,[0,2,5],['Hand X (mm)','Velocity X (mm/s)','Force Y (N)']):
        for name,v,color in [('Measured',truth,'#16273b'),('Recorded spikes',paths['Recorded'],'#bc5522'),
                             ('Dynamic mean',paths['Dynamic mean'],'#007b75')]:
            ax.plot(START[2:]+39,v[i,:,j],'.-',label=name,color=color)
        ax.set(title=label,xlabel='ms after movement onset')
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle('Trial 800   /   Same decoder, different neural inputs')
    fig.savefig(OUT/'roundtrip.png',dpi=150)


if __name__=='__main__':
    main()

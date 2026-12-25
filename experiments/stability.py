"""Stability interventions for the history-only generator that exhibited drift."""
import csv
import h5py
import numpy as np
from recurrent import rates, advance, blocks, poisson, OUT

NAMES = ['Original','Half gain','Generated history','State bound','Long history']


def longer(ids):
    with h5py.File('work/full.nwb') as f:
        u,t = f['units'],f['intervals/trials']
        keep = np.isin(t['split'][:],[b'train',b'val'])
        assert np.array_equal(ids,t['id'][:][keep])
        on = np.rint(t['move_onset_time'][:][keep]*1000)
        edges = on[:,None]+np.arange(-680,241,40)
        assert np.all(edges[:,0]>=t['start_time'][:][keep]*1000)
        assert np.all(edges[:,-1]<=t['stop_time'][:][keep]*1000)
        obs = u['obs_intervals'][:].reshape(len(u['id']),-1,2)*1000
        assert all(((obs[:,:,0]<=a)&(obs[:,:,1]>b)).any(1).all() for a,b in edges[:,[0,-1]])
        units = np.split(u['spike_times'][:]*1000,u['spike_times_index'][:-1])
        return np.stack([np.diff(np.searchsorted(s,edges-1e-7),axis=1) for s in units],-1)


def simulate(model,proj,n,steps,seed,gain=1.,limit=np.inf,teacher=None):
    rng = np.random.default_rng(seed)
    state = np.zeros((n,10))
    states,means,draws = [],[],[]
    for t in range(steps):
        states.append(state)
        p = rates(model,np.tanh(gain*state/2))
        z = rng.poisson(p)
        means.append(p)
        draws.append(z)
        if teacher is not None:
            z = np.where(rng.random((n,1))<.5,z,teacher[:,t])
        state = advance(state,z,proj)
        state *= np.minimum(1.,limit/np.maximum(np.linalg.norm(state,axis=1,keepdims=True),1e-12))
    return tuple(np.stack(seq,1) for seq in (states,means,draws))


def latent(y,proj):
    state = np.zeros((len(y),10))
    result = []
    for z in y.transpose(1,0,2):
        result.append(state)
        state = advance(state,z,proj)
    return np.stack(result,1)


def models(k,y,fit):
    s = np.load(f'work/state{k}.npz')
    proj = s['mu'],s['axes']
    original = tuple(s['History'+str(j)] for j in range(4))
    short = y[:,-8:]
    obs = latent(short,proj)
    bound = np.quantile(np.linalg.norm(obs[fit],axis=2),.99)
    mix = obs.copy()
    mix[fit] = simulate(original,proj,fit.sum(),8,70+k,teacher=short[fit])[0]
    trained = poisson(np.tanh(mix/2),short,fit,return_model=True)
    extended = poisson(np.tanh(latent(y,proj)/2),y,fit,return_model=True)
    return proj,[(original,{}),(original,dict(gain=.5)),(trained,{}),
                 (original,dict(limit=bound)),(extended,{})]


def main():
    d = np.load('work/recurrent.npz')
    y = longer(d['ids'])
    np.testing.assert_array_equal(d['y'],y[:,-8:])
    rows = []
    for k in range(4):
        fit = blocks(len(y))!=k
        proj,variants = models(k,y,fit)
        for name,(model,options) in zip(NAMES,variants):
            h,p,z = simulate(model,proj,128,250,800+k,**options)
            assert np.isfinite(p).all()
            rows.append([name,k,z[:,:8].mean()/.04,z[:,-25:].mean()/.04,p.max(),
                         np.mean(p.max((1,2))>8),np.linalg.norm(h,axis=2).max()])
            np.savez(f'work/stability{k}_{name}.npz',**{f'p{i}':v for i,v in enumerate(model)},**options)
    with (OUT/'stability.csv').open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('model,fold,start_hz,end_hz,max_expected,run_fraction_above8,max_norm'.split(','))
        w.writerows(rows)
    for name in NAMES:
        a = np.array([r[2:] for r in rows if r[0]==name])
        print(name,a.mean(0).round(3),a[:,2].max())


if __name__=='__main__':
    main()

"""Causal filtering of planar position and velocity in the Stage 01 windows."""
import csv
import h5py
import numpy as np
import matplotlib.pyplot as plt
from manifold import OUT, TIME, recording
from transfer import predict


def load():
    _, train, bump, _ = recording()
    with h5py.File('work/full.nwb') as f:
        t, u = f['intervals/trials'], f['units']
        keep = np.isin(t['split'][:], [b'train', b'val'])
        ids = t['id'][:][keep]
        onset = np.rint(t['move_onset_time'][:][keep]*1000).astype(int)
        event = t['bump_time'][:][keep]*1000-onset
        assert np.all(onset-300 >= t['start_time'][:][keep]*1000)
        obs = u['obs_intervals'][:].reshape(len(u['id']),-1,2)*1000
        assert all(((obs[:,:,0]<=a-300)&(obs[:,:,1]>a+240)).any(1).all() for a in onset)
        units = np.split(u['spike_times'][:]*1000,u['spike_times_index'][:-1])
        def counts(lag):
            return np.stack([np.searchsorted(s,onset[:,None]+TIME-lag-1e-7) for s in units],-1)
        edges = [counts(i) for i in (0,50,100,200)]
        ridge = np.concatenate([a-b for a,b in zip(edges,edges[1:])],-1)
        spikes = edges[0]-counts(20)
        def series(key):
            d = f['processing/behavior/'+key+'/data']
            return np.stack([d[a+TIME,:2] for a in onset])*d.attrs['conversion']*1000
        state = np.concatenate([series('hand_pos'),series('hand_vel')],-1)
    return ids, train, bump, event, state, spikes, ridge


def linear(x,y):
    x = x.reshape(-1,x.shape[-1])
    y = y.reshape(-1,y.shape[-1])
    w = np.linalg.lstsq(x-x.mean(0),y-y.mean(0),rcond=None)[0].T
    bias = y.mean(0)-w@x.mean(0)
    cov = np.cov((y-x@w.T-bias).T)
    return w,bias,cov


def filtering(states, spikes, query):
    A,b,Q = linear(states[:,:-1], states[:,1:])
    H,c,R = linear(states, spikes)
    R = .9*R + .1*np.eye(len(R))*np.trace(R)/len(R)
    mean = states[:,0].mean(0)
    cov = np.cov(states[:,0].T)
    prior = mean.copy()
    trajectory, baseline, uncertainty, surprise = [], [], [], []
    for i,z in enumerate(query.transpose(1,0,2)):
        if i:
            mean = mean@A.T+b
            prior = A@prior+b
            cov = A@cov@A.T+Q
        baseline.append(prior)
        residual = z-mean@H.T-c
        S = H@cov@H.T+R
        K = np.linalg.solve(S,H@cov).T
        surprise.append((residual*np.linalg.solve(S,residual.T).T).sum(1))
        mean = mean+residual@K.T
        D = np.eye(4)-K@H
        cov = D@cov@D.T+K@R@K.T
        trajectory.append(mean)
        uncertainty.append(cov)
    return np.stack(trajectory,1),np.array(baseline),np.array(uncertainty),np.stack(surprise,1)


def main():
    ids,tr,bump,event,y,z,x = load()
    fit = tr.repeat(len(TIME))
    ridge = predict(x.reshape(len(fit),-1),y.reshape(-1,4),fit).reshape(y.shape)[~tr]
    # Same observed bins as the filter, with a separate ridge fit at each frame.
    history = np.stack([predict(z[:,:j+1].reshape(len(tr),-1),y[:,j],tr)[~tr]
                        for j in range(len(TIME))],axis=1)
    k,prior,cov,nis = filtering(y[tr],z[tr],z[~tr])
    assert np.linalg.eigvalsh(cov).min()>0
    # Replacing future observations cannot change earlier estimates.
    altered = z[~tr].copy()
    altered[:,8:] = 0
    np.testing.assert_allclose(k[:,:8],filtering(y[tr],z[tr],altered)[0][:,:8])
    ids,bump,event,y = [v[~tr] for v in (ids,bump,event,y)]
    def loss(p):
        return ((p-y)**2).reshape(len(y),len(TIME),2,2).sum(-1)
    err = np.stack([loss(p) for p in (prior,ridge,k,history)],axis=2)
    np.testing.assert_allclose(np.sqrt(err[:,:,1].mean((0,1))),[16.774,131.070],atol=.001)
    delta = (y-k)[:,:,:2]
    inside = np.einsum('nti,tij,ntj->nt',delta,np.linalg.inv(cov[:,:2,:2]),delta)<=-2*np.log(.1)
    rng = np.random.default_rng(42)
    summary = []
    for name,m in [('all',ids>=0),('reach',~bump),('bump',bump)]:
        trial = err[m].mean(1)
        rmse = np.sqrt(trial.mean(0))
        samples = np.sqrt(trial[rng.integers(len(trial),size=(5000,len(trial)))].mean(1))
        bounds = np.percentile(samples[:,1]-samples[:,2],[2.5,97.5],axis=0)
        matched = np.percentile(samples[:,3]-samples[:,2],[2.5,97.5],axis=0)
        print(name,rmse.round(2),matched.round(2))
        summary.append([name,*rmse.flatten(),inside[m].mean(),*bounds.flatten(),*matched.flatten()])
    with (OUT/'kalman.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('group,prior_mm,prior_mm_s,ridge_mm,ridge_mm_s,filter_mm,filter_mm_s,history_mm,history_mm_s,coverage,pos_low,vel_low,pos_high,vel_high,hpos_low,hvel_low,hpos_high,hvel_high'.split(','))
        writer.writerows(summary)
    with (OUT/'kalman_frames.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('trial,ms,bump_ms,actual_x,actual_y,ridge_x,ridge_y,filter_x,filter_y,inside90,innovation_sq'.split(','))
        for i in range(len(ids)):
            for j,ms in enumerate(TIME):
                writer.writerow([ids[i],ms,event[i],*y[i,j,:2],*ridge[i,j,:2],*k[i,j,:2],int(inside[i,j]),nis[i,j]])
    fig,axes = plt.subplots(1,3,figsize=(13,4),layout='constrained')
    i = list(ids).index(800)
    for a,label,color in [(y,'Recorded','#172944'),(ridge,'Ridge','#bd5527'),(k,'Kalman','#007875')]:
        axes[0].plot(TIME-event[i],a[i,:,0],label=label,color=color)
    axes[0].axvline(0,color='gray',ls=':')
    axes[0].set(title='Trial 800 · hand X (mm)',xlabel='Time from bump (ms)')
    for mask,label,color in [(bump,'Bump','#bd5527'),(~bump,'Reach','#007875')]:
        axes[1].plot(TIME,inside[mask].mean(0)*100,label=label,color=color)
        axes[2].plot(TIME,np.median(nis[mask],axis=0),label=label,color=color)
    axes[1].axhline(90,color='gray',ls=':')
    axes[1].set(title='90% position ellipse · coverage (%)',ylim=(0,105))
    axes[2].set(title='Median normalized innovation squared')
    for ax in axes[1:]:
        ax.set_xlabel('Time from movement onset (ms)')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.legend(frameon=False,fontsize=8)
    fig.savefig(OUT/'kalman.png',dpi=150)


if __name__=='__main__':
    main()

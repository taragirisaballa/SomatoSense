"""Scan trials for bumps, then test a spike-driven mixture of direction decoders."""
import csv
import h5py
import numpy as np
import matplotlib.pyplot as plt
from transfer import motion, predict, recording, TIME, OUT


def windows():
    with h5py.File('work/full.nwb') as f:
        t, u = f['intervals/trials'], f['units']
        keep = np.isin(t['split'][:], [b'train', b'val'])
        start, stop, event, onset = [np.rint(t[k][:][keep]*1000)
            for k in ['start_time','stop_time','bump_time','move_onset_time']]
        obs = u['obs_intervals'][:].reshape(len(u['id']), -1, 2)*1000
        spikes = np.split(u['spike_times'][:]*1000, u['spike_times_index'][:-1])
    rows, times = [], []
    for i,(a,b) in enumerate(zip(start,stop)):
        grid = np.arange(a+100,b+1,20)
        valid = np.ones(len(grid),bool)
        for intervals in obs:
            valid &= np.any([(grid-100>=lo)&(grid<hi) for lo,hi in intervals],axis=0)
        times.extend(grid[valid])
        rows.extend([i]*valid.sum())
    time = np.array(times)
    edges = [np.stack([np.searchsorted(s,time-lag-1e-7) for s in spikes],1)
             for lag in (0,50,100)]
    return np.array(rows), time, np.hstack([edges[0]-edges[1],edges[1]-edges[2]]), event, onset


def gate(x, target, fit):
    """Regularized logistic regression. Natural frame prevalence, fixed penalty."""
    a = x[fit]
    sd = a.std(0)
    sd[sd==0] = 1
    z = np.column_stack([np.ones(len(x)),(x-a.mean(0))/sd])
    design = z[fit]
    w = np.zeros(z.shape[1])
    penalty = np.diag(np.r_[0,np.full(x.shape[1],.002)])*len(a)
    for _ in range(40):
        p = 1/(1+np.exp(-np.clip(design@w,-60,60)))
        h = design.T@(design*(p*(1-p))[:,None])+penalty
        step = np.linalg.solve(h, design.T@(p-target[fit])+penalty@w)
        w -= step
        if np.linalg.norm(step)<1e-7:
            break
    assert np.linalg.norm(step)<1e-7
    return 1/(1+np.exp(-np.clip(z@w,-60,60)))


def main():
    counts,train,bump,_ = recording()
    ids,path = motion()
    row,time,x,event,onset = windows()
    dt = time-event[row]
    score = gate(x, (dt>=20)&(dt<=200), train[row])
    assert np.array_equal(np.isfinite(event),bump)
    val = np.flatnonzero(~train)
    weights, peaks, records = [], [], []
    for i in val:
        m = row==i
        t,p = time[m],score[m]
        assert np.max(np.diff(t))==20
        # Require two consecutive high scores. Count rising edges only.
        active = (p>=.5) & np.r_[False,p[:-1]>=.5]
        alarms = t[active & ~np.r_[False,active[:-1]]]
        latency = alarms-event[i]
        hits = latency[(latency>=0)&(latency<=200)]
        last = np.searchsorted(t,onset[i]+160,side='right')-1
        assert last>=0 and 0<=onset[i]+160-t[last]<20
        weights.append(p[last])
        peaks.append(p[max(0,last-6):last+1].max())
        records.append([ids[i],int(bump[i]),hits[0] if len(hits) else np.nan,
                        len(alarms)-len(hits),len(t)*.02,p[last]])
    rec = np.array(records)
    print('hits, median ms',np.isfinite(rec[:,2]).sum(),np.nanmedian(rec[:,2]))
    for flag in [0,1]:
        r = rec[rec[:,1]==flag]
        print('condition, false alerts, affected trials, monitored seconds',
              flag,r[:,3].sum(),sum(r[:,3]>0),r[:,4].sum())
    feat = counts[:,TIME==160].squeeze(1)
    y = path[:,-1]/np.linalg.norm(path[:,-1],axis=1,keepdims=True)
    pooled,reach,push = [predict(feat,y,m)[val] for m in (train,train&~bump,train&bump)]
    mix = reach + np.array(weights)[:,None]*(push-reach)
    oracle = np.where(bump[val,None],push,reach)
    errors = []
    for v in [pooled,mix,oracle,reach+np.array(peaks)[:,None]*(push-reach)]:
        cos = np.sum(v*y[val],1)/np.linalg.norm(v,axis=1)
        errors.append(np.degrees(np.arccos(np.clip(cos,-1,1))))
    rng = np.random.default_rng(42)
    for m in [~bump[val],bump[val],np.ones(len(val),bool)]:
        gap = (errors[0]-errors[3])[m]
        ci = np.percentile(rng.choice(gap,(5000,len(gap))).mean(1),[2.5,97.5])
        print('n, pooled, mixture, known label, peak, pooled minus peak CI',m.sum(),np.array(errors)[:,m].mean(1),ci)
    with (OUT/'context.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('id,bump,first_hit_ms,false_alerts,seconds,gate,pooled_deg,mix_deg,known_deg,peak_deg,peak_score'.split(','))
        writer.writerows(np.column_stack([rec,*errors,peaks]))
    fig,ax = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for flag,label,color in [(0,'Reach','#077875'),(1,'Bump','#bb5422')]:
        m = bump[val]==flag
        ax[1].scatter(errors[0][m],errors[1][m],label=label,color=color,alpha=.75)
        aligned = []
        for i in val[m]:
            idx = row==i
            origin = event[i] if flag else onset[i]
            grid = np.arange(-200,221,20)
            aligned.append(score[idx][np.searchsorted(time[idx],origin+grid,side='right')-1])
        ax[0].plot(grid,np.mean(aligned,0),label=label,color=color)
    ax[0].set(xlabel='ms from bump or voluntary movement onset',ylabel='Mean detector score',ylim=(0,1))
    ax[0].axvline(0,ls=':',color='gray')
    ax[1].plot([0,180],[0,180],ls=':',color='gray')
    ax[1].set(xlabel='Pooled error (degrees)',ylabel='Mixture error (degrees)')
    for a in ax:
        a.legend(frameon=False)
        a.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'context.png',dpi=150)


if __name__=='__main__':
    main()

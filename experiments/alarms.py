"""Compare spike, innovation and hybrid alarms on the same trial scans."""
import csv
import h5py
import numpy as np
import matplotlib.pyplot as plt
from context import windows, gate
from kalman import load, filtering, OUT

NAMES = ('Spikes', 'Innovation', 'Hybrid')
BUDGET = 1.5  # false alerts per monitored minute on out-of-fold training trials


def scan_counts(row, time, n):
    lengths = np.bincount(row, minlength=n)
    assert lengths.min() > 0
    assert np.all(np.diff(time)[np.diff(row)==0] == 20)
    offsets = np.arange(len(row)) - (lengths.cumsum()-lengths)[row]
    # Four extra bins before the first scored frame complete its 100 ms history.
    start = time[np.r_[True, np.diff(row)!=0]]-100
    edges = start[:,None]+20*np.arange(lengths.max()+5)
    with h5py.File('work/full.nwb') as f:
        u = f['units']
        units = np.split(u['spike_times'][:]*1000,u['spike_times_index'][:-1])
    valid = np.arange(edges.shape[1]-1) < lengths[:,None]+4
    bins = np.zeros((*valid.shape,len(units)),dtype=np.int16)
    for j,s in enumerate(units):
        bins[:,:,j] = np.where(valid,np.diff(np.searchsorted(s,edges-1e-7)),0)
    assert np.array_equal(edges[row,offsets+5],time)
    return bins, offsets


def alarms(p, threshold, row):
    consecutive = np.r_[False,row[1:]==row[:-1]]
    high = p >= threshold
    active = high & consecutive & np.roll(high,1)
    return active & ~(consecutive & np.roll(active,1))


def metrics(p, threshold, row, dt, n):
    alarm = alarms(p,threshold,row)
    hit = alarm & (dt>=0) & (dt<=200)
    latency = np.full(n,np.inf)
    np.minimum.at(latency,row[hit],dt[hit])
    false = np.bincount(row[alarm & ~hit],minlength=n)
    return latency,false


def main():
    ids,train,bump,_,states,spikes,_ = load()
    row,time,x,event,_ = windows()
    dt = time-event[row]
    target = (dt>=20)&(dt<=200)
    bins,offsets = scan_counts(row,time,len(ids))
    assert np.array_equal(bins[row[:,None],offsets[:,None]+np.arange(5)].sum(1),x[:,:65]+x[:,65:])
    scores = np.full((len(row),3),np.nan)
    rng = np.random.default_rng(42)
    fold = np.full(len(ids),-1)
    for flag in (False,True):
        subset = rng.permutation(np.flatnonzero(train & (bump==flag)))
        fold[subset] = np.arange(len(subset))%5
    for held in [0,1,2,3,4,-1]:
        fit = train & (fold!=held)
        test = fold[row]==held
        nis = filtering(states[fit],spikes[fit],bins)[-1]
        history = np.lib.stride_tricks.sliding_window_view(nis,5,axis=1)[row,offsets]
        scores[test,0] = gate(x,target,fit[row])[test]
        scores[test,1] = history[test].mean(1)
        scores[test,2] = gate(np.column_stack([x,history]),target,fit[row])[test]
    assert np.isfinite(scores).all()
    details,summary = [],[]
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for name,p,color in zip(NAMES,scores.T,['#156e88','#c6592b','#6554a5']):
        cal = train[row]
        # Fixed quantile grid plus a silent fallback. Optimize training recall only.
        candidates = np.r_[np.quantile(p[cal],np.linspace(.90,1,201)),np.inf]
        choices = []
        for threshold in candidates:
            lag,fa = metrics(p[cal],threshold,row[cal],dt[cal],len(ids))
            if fa.sum() <= BUDGET*cal.sum()/3000:
                choices.append((np.isfinite(lag).sum(),-fa.sum(),threshold))
        _,_,threshold = max(choices)
        val = ~cal
        lag,fa = metrics(p[val],threshold,row[val],dt[val],len(ids))
        hits = lag[np.isfinite(lag)]
        rate = fa.sum()*3000/val.sum()
        summary.append([name,threshold,len(hits),sum(~train & bump)-len(hits),
                        np.median(hits) if len(hits) else '',fa.sum(),rate,sum(fa[~bump]>0)])
        print(summary[-1],flush=True)
        for i in np.flatnonzero(~train):
            details.append([name,ids[i],int(bump[i]),lag[i] if np.isfinite(lag[i]) else '',fa[i]])
        grid = np.arange(201)
        axes[0].step(grid,[(hits<=t).sum() for t in grid],color=color,label=name)
        axes[1].bar(name,rate,color=color)
    axes[0].set(xlabel='Milliseconds after bump',ylabel='Bumps detected out of 40',ylim=(0,41))
    axes[0].legend(frameon=False)
    axes[1].set(ylabel='False alarms per monitored minute')
    axes[1].axhline(BUDGET,color='gray',ls=':',label='Training budget')
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'alarms.png',dpi=150)
    for file,columns,records in [
        ('alarms','method,threshold,hits,misses,median_hit_ms,false_alarms,false_per_min,reach_trials_with_false',summary),
        ('alarm_trials','method,id,bump,latency_ms,false_alarms',details)]:
        with (OUT/(file+'.csv')).open('w') as f:
            writer = csv.writer(f,lineterminator='\n')
            writer.writerow(columns.split(','))
            writer.writerows(records)


if __name__ == '__main__':
    main()

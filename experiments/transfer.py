"""Cross-condition direction decoding. Run from the repository root."""
import csv
import h5py
import numpy as np
import matplotlib.pyplot as plt
from manifold import recording, TIME, OUT


def motion():
    with h5py.File('work/full.nwb') as f:
        t = f['intervals/trials']
        keep = np.isin(t['split'][:], [b'train', b'val'])
        on = np.rint(1000*t['move_onset_time'][:][keep]).astype(int)
        d = f['processing/behavior/hand_pos/data']
        path = np.stack([d[i:i+151:10] for i in on])*d.attrs['conversion']*1000
        return t['id'][:][keep], path-path[:, :1]


def match(path, train, bump, degrees):
    # Pair held-out trials without replacement, using measured motion only.
    pairs = []
    used = set()
    delta = path[:, -1]
    length = np.linalg.norm(delta, axis=1)
    heading = delta / length[:, None]
    candidates = []
    for i in np.flatnonzero(~train & ~bump):
        for j in np.flatnonzero(~train & bump & (degrees == degrees[i])):
            ratio = max(length[i], length[j])/min(length[i], length[j])
            angle = np.degrees(np.arccos(np.clip(heading[i]@heading[j], -1, 1)))
            if ratio <= 1.5 and angle <= 20:
                candidates.append((np.mean((path[i]-path[j])**2), i, j))
    for _, i, j in sorted(candidates):
        if i not in used and j not in used:
            pairs.append((i, j))
            used.update([i, j])
    return np.array(pairs, dtype=int).reshape(-1, 2)


def predict(x, y, fit):
    # Every fitted statistic uses only the source training condition.
    a = x[fit]
    sd = a.std(0)
    sd[sd == 0] = 1
    z = (x-a.mean(0))/sd
    mean = y[fit].mean(0)
    w = np.linalg.solve(z[fit].T@z[fit] + fit.sum()*.1*np.eye(x.shape[1]),
                        z[fit].T@(y[fit]-mean))
    return z@w + mean


def main():
    counts, train, bump, degrees = recording()
    ids, path = motion()
    pairs = match(path, train, bump, degrees)
    print('Matched pairs', len(pairs), 'directions', np.unique(degrees[pairs[:,0]]))
    assert len(np.unique(pairs)) == pairs.size
    y = np.column_stack([np.cos(np.radians(degrees)), np.sin(np.radians(degrees))])
    rng = np.random.default_rng(42)
    names = ['Reach', 'Bump']
    rows, trials, summary = [], [], []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout='constrained', sharey=True)
    for target, ax in enumerate(axes):
        test = np.flatnonzero(~train & (bump == target))
        boot = rng.integers(len(test), size=(5000,len(test)))
        scores = []
        for frame, ms in enumerate(TIME):
            pred = np.stack([predict(counts[:,frame], y, train & (bump==source))
                             for source in (target, 1-target)])
            # Zero vector baseline has unit squared loss for every direction.
            gains = 1-np.sum((pred-y)**2, axis=-1)
            values = gains[:,test]
            scores.append(values.mean(1))
            gap = values[0]-values[1]
            ci = np.percentile(gap[boot].mean(1), [2.5,97.5])
            subset = gains[:,pairs[:,target]].mean(1) if len(pairs) else [None,None]
            rows.append([names[target],ms,len(test),*scores[-1],gap.mean(),*ci,len(pairs),*subset])
            if ms == 160:
                measured = path[:, -1].copy()
                measured /= np.linalg.norm(measured, axis=1)[:, None]
                for label, fit in [('within', train & (bump==target)),
                                   ('cross', train & (bump!=target)), ('pooled',train)]:
                    for outcome, truth in [('task',y), ('hand',measured)]:
                        est = predict(counts[:,frame],truth,fit)[test]
                        dot = (est*truth[test]).sum(1)
                        angle = np.degrees(np.arccos(np.clip(dot/np.linalg.norm(est,axis=1),-1,1)))
                        gain = 1-((est-truth[test])**2).sum(1).mean()
                        bounds = np.percentile(angle[boot].mean(1),[2.5,97.5])
                        summary.append([names[target],label,outcome,gain,angle.mean(),*bounds,
                                        angle[np.isin(test,pairs)].mean()])
                for i in test:
                    trials.append([ids[i],names[target],degrees[i],i in pairs,
                                   *pred[:,i].flatten(),*gains[:,i]])
        for index, color in enumerate(['#05756e','#bc501b']):
            ax.plot(TIME,np.array(scores)[:,index],lw=2.4,color=color,
                    label='Trained on '+names[target ^ index].lower()+' trials')
        ax.axhline(0,color='#829196',lw=.9)
        ax.axvline(160,color='#829196',ls=':')
        ax.set(title=f'{names[target]} validation · {len(test)} trials',
               xlabel='Time from movement onset (ms)')
        ax.legend(frameon=False, fontsize=9,loc='lower center',bbox_to_anchor=(.5,1.1),ncol=2)
        ax.spines[['top','right']].set_visible(False)
        ax.set_ylim(top=1.05)
    axes[0].set_ylabel('Squared error reduction vs zero vector')
    fig.savefig(OUT/'transfer.png',dpi=155)
    for name, header, data in [
        ('transfer_summary','target,training,outcome,gain,mean_deg,low95,high95,matched_deg',summary),
        ('transfer','target,ms,n,within,cross,gap,low95,high95,pairs,matched_within,matched_cross',rows),
        ('transfer_trials','id,target,degrees,matched,within_x,within_y,cross_x,cross_y,within_gain,cross_gain',trials)]:
        with (OUT/(name+'.csv')).open('w') as f:
            writer = csv.writer(f,lineterminator='\n')
            writer.writerow(header.split(','))
            writer.writerows(data)


if __name__ == '__main__':
    main()

"""Audit frozen Stage 03C spike alarms. All post-hoc analyses are descriptive."""
import csv
import h5py
import numpy as np
import matplotlib.pyplot as plt
from alarms import OUT, gate, windows, metrics
from manifold import recording, basis


def read(name):
    with (OUT/name).open() as f:
        return [r for r in csv.DictReader(f) if r['method']=='Spikes']


def main():
    threshold = float(read('alarms.csv')[0]['threshold'])
    old = {int(r['id']):r for r in read('alarm_trials.csv')}
    _, train, bump, degrees = recording()
    row,time,x,event,on = windows()
    dt = time-event[row]
    p = gate(x,(dt>=20)&(dt<=200),train[row])
    lag,fa = metrics(p,threshold,row,dt,len(train))
    val = np.flatnonzero(~train)
    with h5py.File('work/full.nwb') as f:
        t,u = f['intervals/trials'],f['units']
        keep = np.isin(t['split'][:],[b'train',b'val'])
        ids = t['id'][:][keep]
        for i in val:
            r = old[ids[i]]
            assert float(r['latency_ms'] or 'inf')==lag[i] and int(r['false_alarms'])==fa[i]
        units = np.split(u['spike_times'][:]*1000,u['spike_times_index'][:-1])
        origin = np.where(bump,event,on).astype(int)
        def trace(name):
            d = f['processing/behavior/'+name+'/data']
            return np.stack([d[a-50:a+151,:2] for a in origin])*d.attrs['conversion']
        force = trace('force')
        pos = trace('hand_pos')*1000
    def activity(start,end):
        return np.stack([np.searchsorted(s,origin+end-1e-7)-
                         np.searchsorted(s,origin+start-1e-7) for s in units],1)
    counts = activity(30,150)
    rate = (counts-activity(-120,0)).mean(1)/.12
    z = (counts-counts[train].mean(0))/counts[train].std(0)
    pc = z@basis(z[train])[:,:10]
    distance = []
    for flag in [False,True]:
        centers = np.stack([pc[train & (bump==flag) & (degrees==d)].mean(0) for d in degrees])
        distance.append(np.linalg.norm(pc-centers,axis=1))
    margin = distance[0]-distance[1]
    peak = np.linalg.norm(force[:,50:]-force[:,:50].mean(1,keepdims=True),axis=2).max(1)
    displacement = np.linalg.norm(pos[:,-1]-pos[:,50],axis=1)
    assert np.isfinite([peak,displacement,margin,rate]).all()
    rows = []
    fig,axes = plt.subplots(2,5,figsize=(13,5),sharex=True,sharey=True,layout='constrained')
    panels = iter(axes.flat)
    for i in val[bump[val]]:
        m = row==i
        a,s = dt[m],p[m]
        w = (a>=0)&(a<=200)
        top = s[w].max()
        pair = np.minimum(s[1:],s[:-1])[w[1:]].max()
        reason = 'hit' if np.isfinite(lag[i]) else ('brief' if top>=threshold else 'below')
        rows.append([ids[i],int(degrees[i]),reason,top,pair,a[w][s[w].argmax()],
                     peak[i],displacement[i],rate[i],margin[i]])
        if reason!='hit':
            ax = next(panels)
            ax.plot(a[w],s[w],'.-',color='#ab4921' if reason=='below' else '#007473')
            ax.axhline(threshold,ls='--',color='gray')
            ax.set(title=f'#{ids[i]} · {degrees[i]:.0f}° · {reason}',ylim=(0,1),xlim=(0,200))
            ax.spines[['top','right']].set_visible(False)
    fig.supxlabel('Time after recorded bump (ms)')
    fig.supylabel('Classifier score')
    fig.savefig(OUT/'misses.png',dpi=145)
    with (OUT/'misses.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('id,angle,result,max_score,best_pair,peak_ms,peak_delta_N,travel_mm,rate_change_Hz,pc_margin'.split(','))
        writer.writerows(rows)
    for r in rows:
        if r[2]!='hit':
            print(*r[:3],np.round(r[3:],2))
    for m in [~train & bump & np.isfinite(lag),~train & bump & ~np.isfinite(lag)]:
        print('medians',np.median(np.stack([peak,displacement,rate,margin])[:,m],axis=1))
    # Relax persistence without changing the score threshold.
    single = (p>=threshold) & ((np.roll(p,1)<threshold)|(row!=np.roll(row,1))) & ~train[row]
    good = single & (dt>=0)&(dt<=200)
    print('one frame hits, false',len(np.unique(row[good])),sum(single & ~good))
    # Replicate the Stage 03C training folds and keep the selected threshold fixed.
    fold = np.full(len(train),-1)
    rng = np.random.default_rng(42)
    for flag in (False,True):
        subset = rng.permutation(np.flatnonzero(train & (bump==flag)))
        fold[subset] = np.arange(len(subset))%5
    oof = p.copy()
    for held in range(5):
        test = fold[row]==held
        oof[test] = gate(x,(dt>=20)&(dt<=200),train[row]&~test)[test]
    cross,_ = metrics(oof,threshold,row,dt,len(train))
    with (OUT/'miss_directions.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('angle,split,n,hits,median_force_delta_N,median_displacement_mm,median_rate_change_Hz'.split(','))
        for d in range(0,360,45):
            for flag in [True,False]:
                m = (train==flag)&bump&(degrees==d)
                writer.writerow([d,'train_oof' if flag else 'val',m.sum(),
                                 np.isfinite(cross[m]).sum(),np.median(peak[m]),
                                 np.median(displacement[m]),np.median(rate[m])])
    for subset in [train,~train]:
        for direction in [degrees==135,degrees!=135]:
            m = subset & direction & bump
            print(m.sum(),np.isfinite(cross[m]).sum(),np.median(peak[m]),np.median(displacement[m]))
    for m in [~train & bump & (degrees!=135) & flag for flag in (np.isfinite(lag),~np.isfinite(lag))]:
        print('excluding 135',np.median(np.stack([peak,displacement,rate,margin])[:,m],axis=1))
    # Vary only the sampling clock. Keep the fitted classifier and threshold fixed.
    np.testing.assert_array_equal(fa[val],0+np.array([int(old[ids[i]]['false_alarms']) for i in val]))
    phase_rows = []
    for i in val[bump[val]]:
        m = row==i
        local = np.arange(int(event[i])-60,int(event[i])+401)
        assert local[0]>=time[m][0] and local[-1]<=time[m][-1]
        edges = [np.stack([np.searchsorted(s,local-lag_ms-1e-7) for s in units],1)
                 for lag_ms in [0,50,100]]
        phase_rows.append(np.column_stack([edges[0]-edges[1],edges[1]-edges[2]]))
    extra = np.vstack(phase_rows)
    inputs = np.vstack([x,extra])
    probs = gate(inputs,np.r_[((dt>=20)&(dt<=200)),np.zeros(len(extra))],
                 np.r_[train[row],np.zeros(len(extra),bool)])[-len(extra):].reshape(len(phase_rows),-1)
    with (OUT/'miss_phase.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['trial','original_hit','hit_phases_of_20','max_score_201_400ms'])
        for i,scores in zip(val[bump[val]],probs):
            found = []
            for shift in range(20):
                times = np.arange(-60,401)[shift::20]
                detected,_ = metrics(scores[shift::20],threshold,np.zeros(len(times),int),times,1)
                found.append(int(np.isfinite(detected[0])))
            original = int((time[row==i][0]-event[i])%20)
            assert found[original]==np.isfinite(lag[i])
            writer.writerow([ids[i],found[original],sum(found),scores[261:].max()])


if __name__=='__main__':
    main()

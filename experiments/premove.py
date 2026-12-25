"""Timing audit for voluntary movement. All times in milliseconds."""
import csv
import h5py
import numpy as np
import matplotlib.pyplot as plt
from blocked import blocks, OUT


def load():
    with h5py.File('work/full.nwb') as f:
        t,u = f['intervals/trials'],f['units']
        keep = np.isin(t['split'][:],[b'train',b'val']) & np.isnan(t['bump_time'][:])
        def ms(key):
            return np.rint(t[key][:][keep]*1000).astype(int)
        on,go = ms('move_onset_time'),ms('go_cue_time')
        assert np.all(go-300>=ms('start_time')) and np.all(on+160<=ms('stop_time'))
        assert np.all(on-go>=220)
        obs = u['obs_intervals'][:].reshape(len(u['id']),-1,2)*1000
        assert all(((obs[:,:,0]<=a-300)&(obs[:,:,1]>b+160)).any(1).all() for a,b in zip(go,on))
        units = np.split(u['spike_times'][:]*1000,u['spike_times_index'][:-1])
        v = f['processing/behavior/hand_vel/data']
        vel = np.stack([v[a-200:a+161] for a in on])*v.attrs['conversion']*1000
        return on,go,vel,units,u['id'][:],t['target_dir'][:][keep]


def count(units,edges):
    return np.stack([np.searchsorted(s,edges-1e-7) for s in units],-1)


def rate(units,anchor,a,b):
    return (count(units,anchor+b)-count(units,anchor+a))*1000/(b-a)


def crossing(speed,threshold):
    # Last sustained run leading to the onset marker, allowing no gaps.
    below = speed[:,:201]<threshold
    return np.max(np.where(below,np.arange(-200,1),-201),axis=1)+1


def main():
    on,go,vel,units,ids,angle = load()
    speed = np.linalg.norm(vel,axis=2)
    j = list(ids).index(1001)
    fig,axes = plt.subplots(1,3,figsize=(12,4),layout='constrained')
    rows = []
    for anchor,name in [(on,'Movement marker'),(go,'Go cue')]:
        edges = np.arange(-200,161,20) if anchor is on else np.arange(-200,381,20)
        rates = np.diff(count(units,anchor[:,None]+edges),axis=1)*50
        ax = axes[0 if anchor is on else 1]
        for flag,color,label in [(True,'#007970','Shorter'),(False,'#ba5824','Longer')]:
            m = ((on-go)<=np.median(on-go))==flag
            curve = rates[m,:,j].mean(0)
            ax.plot(edges[:-1]+10,curve,color=color,label=label)
            print(name,label,m.sum(),np.median((on-go)[m]),edges[curve.argmax()]+10,curve.max())
        ax.set(title=name,xlabel='Time from event (ms)',ylabel='Unit 1001 (Hz)')
        ax.legend(frameon=False,title='Cue-to-marker delay')
    axes[2].plot(np.arange(-200,161),np.median(speed,0),color='#19334e')
    axes[2].set(xlim=(-150,60),ylim=(0,170),title='Median hand speed',ylabel='mm/s',xlabel='Time from movement marker (ms)')
    for ax in axes:
        ax.axvline(0,ls=':',color='gray')
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'premove.png',dpi=150)
    for threshold in [10,20,30]:
        offset = crossing(speed,threshold)
        print(threshold,np.percentile(offset,[10,50,90]),rate(units,on+offset,-40,0)[:,j].mean())
    print('baseline',rate(units,go,-200,-40)[:,j].mean())
    for a in range(-200,140,20):
        rows.append([a,a+20,rate(units,on,a,a+20)[:,j].mean(),np.median(speed[:,200+a:220+a].mean(1))])
    with (OUT/'premove.csv').open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['start_ms','stop_ms','unit1001_hz','median_speed_mm_s'])
        w.writerows(rows)


if __name__=='__main__':
    main()

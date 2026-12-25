"""Paired population screen and blocked target readout on voluntary reaches."""
import csv
import h5py
import numpy as np
from premove import load, crossing, rate, blocks, OUT
from transfer import predict


def main():
    on,go,vel,units,ids,angle = load()
    early = on+crossing(np.linalg.norm(vel,axis=2),10)
    assert np.min(early-go)>=60
    ref = rate(units,go,-120,-60)
    windows = [('cue',go+120),('early',on-100),('rising',on-40),
               ('marker',on),('speed10',early),('after',on+100)]
    activity = np.stack([rate(units,t,-60,0) for _,t in windows],axis=1)
    diff = activity-ref[:,None,:]
    rng = np.random.default_rng(42)
    scale = np.sqrt((diff**2).sum(0))
    scale[scale==0] = 1
    z = diff/scale
    signs = rng.choice([-1.,1.],size=(9999,len(on)))
    null = np.abs(signs @ z.reshape(len(on),-1)).max(1)
    p = (1+(null[:,None,None]>=np.abs(z.sum(0))).sum(0))/10000
    fold = blocks(len(on))
    mean = diff.mean(0)
    byblock = np.stack([diff[fold==i].mean(0) for i in range(4)])
    stable = (np.sign(byblock)==np.sign(mean)).all(0)
    j = list(ids).index(1001)
    rows = []
    for i,(name,_) in enumerate(windows):
        sig = p[i]<=.05
        print(name,'up/down',sum(sig&(mean[i]>0)),sum(sig&(mean[i]<0)),
              'stable up',sum(sig&stable[i]&(mean[i]>0)),'1001',mean[i,j],p[i,j],byblock[:,i,j])
        for u,unit in enumerate(ids):
            rows.append([name,unit,ref[:,u].mean(),mean[i,u],p[i,u],*byblock[:,i,u]])
    with (OUT/'early_units.csv').open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('window,unit,baseline_hz,change_hz,adjusted_p,b0,b1,b2,b3'.split(','))
        w.writerows(rows)
    y = np.column_stack([np.cos(np.radians(angle)),np.sin(np.radians(angle))])
    with (OUT/'early_direction.csv').open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('window,source,gain,b0,b1,b2,b3'.split(','))
        for name,t in [('baseline',go-60),*windows]:
            with h5py.File('work/full.nwb') as f:
                v = f['processing/behavior/hand_vel/data']
                samples = np.stack([v[a-60:a] for a in t])*v.attrs['conversion']*1000
            hand = samples.reshape(len(on),3,20,2).mean(2).reshape(len(on),6)
            spikes = rate(units,t,-60,0)
            for source,x in [('spikes',spikes),('velocity',hand),('both',np.column_stack([hand,spikes]))]:
                est = np.empty_like(y)
                for k in range(4):
                    est[fold==k] = predict(x,y,fold!=k)[fold==k]
                gain = 1-((est-y)**2).sum(1)
                w.writerow([name,source,gain.mean(),*[gain[fold==k].mean() for k in range(4)]])


if __name__=='__main__':
    main()

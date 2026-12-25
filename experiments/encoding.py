"""Estimate expected 40 ms Area 2 spike counts from preceding physical state."""
import csv
import h5py
import numpy as np
import matplotlib.pyplot as plt
from blocked import blocks, OUT

START = np.arange(-80,201,40)
MODELS = {'Hand':'h','Hand + force':'hf','Joints':'j','Muscles':'m',
          'Hand + joints':'hj','Hand + muscles':'hm','All':'hfjm'}


def load():
    with h5py.File('work/full.nwb') as f:
        t,u = f['intervals/trials'],f['units']
        keep = np.isin(t['split'][:],[b'train',b'val'])
        ids = t['id'][:][keep]
        bump = np.isfinite(t['bump_time'][:][keep])
        on = np.rint(t['move_onset_time'][:][keep]*1000).astype(int)
        assert np.all(np.diff(on)>400)
        assert np.all(on-160>=t['start_time'][:][keep]*1000)
        assert np.all(on+240<=t['stop_time'][:][keep]*1000)
        edges = on[:,None]+np.r_[START,240]
        obs = u['obs_intervals'][:].reshape(len(u['id']),-1,2)*1000
        assert all(((obs[:,:,0]<=a-80)&(obs[:,:,1]>a+240)).any(1).all() for a in on)
        units = np.split(u['spike_times'][:]*1000,u['spike_times_index'][:-1])
        counts = np.stack([np.diff(np.searchsorted(s,edges-1e-7),axis=1) for s in units],-1)
        def history(key):
            v = f['processing/behavior/'+key]
            assert v['starting_time'][()]==0 and v['starting_time'].attrs['rate']==1000
            d = v['data']
            a = np.stack([d[o-160:o+200] for o in on])*d.attrs['conversion']
            assert np.isfinite(a).all()
            avg = a.reshape(len(ids),9,40,-1).mean(2)
            return np.concatenate([avg[:,:-1],avg[:,1:]],axis=-1)
        force = history('force')
        features = dict(h=np.dstack([history('hand_pos'),history('hand_vel')]),
                        f=force[:,:,[0,1,6,7]],
                        j=np.dstack([history('joint_ang'),history('joint_vel')]),
                        m=np.dstack([history('muscle_len'),history('muscle_vel')]))
        return ids,u['id'][:],bump,features,counts


def poisson(x,y,fit,penalty=.1,return_train=False,return_model=False):
    # Profile out each intercept. Normalize loss by each unit's spike count.
    train = x[fit].reshape(-1,x.shape[-1])
    z = (x-train.mean(0))/np.maximum(train.std(0),1e-9)
    a = z[fit].reshape(train.shape)
    b = y[fit].reshape(len(a),-1)
    total = b.sum(0)
    assert total.min()>0
    target = a.T@b/total
    w = np.zeros_like(target)
    # Backtracking gradient descent with separate fixed L2 penalty per unit.
    def objective(w):
        eta = a@w
        scale = eta.max(0)
        mass = np.exp(eta-scale)
        norm = mass.sum(0)
        value = (scale+np.log(norm)).sum()-(target*w).sum()+penalty/2*(w*w).sum()
        return value, a.T@(mass/norm)-target+penalty*w, np.log(total/norm)-scale
    step = .1
    value,g,bias = objective(w)
    last = w.copy()
    for iteration in range(5000):
        if abs(g).max()<1e-4:
            break
        trial = w-step*g
        new,grad,offset = objective(trial)
        if new <= value-.1*step*(g*g).sum():
            w = trial + .97*(trial-last)
            if objective(w)[0] > new:
                w = trial
            last = trial
            value,g,bias = objective(w)
            step *= 1.3
        else:
            step *= .5
    print(abs(g).max(),flush=True)
    assert abs(g).max() < 1e-4
    if return_model:
        return train.mean(0),np.maximum(train.std(0),1e-9),w,bias
    return np.exp(z[fit if return_train else ~fit]@w+bias)


def main():
    ids,units,bump,features,y = load()
    fold = blocks(len(ids))
    predictions = {k:np.full(y.shape,np.nan) for k in ['Constant','Clock',*MODELS]}
    for k in range(4):
        fit = fold!=k
        predictions['Constant'][~fit] = y[fit].mean((0,1))
        predictions['Clock'][~fit] = (y[fit].sum(0)+10*y[fit].mean((0,1)))/(fit.sum()+10)
        for name,keys in MODELS.items():
            predictions[name][~fit] = poisson(np.dstack([features[key] for key in keys]),y,fit)
    np.savez('work/encoder.npz',ids=ids,units=units,bump=bump,y=y,**predictions)



def report():
    d = np.load('work/encoder.npz')
    y,bump = d['y'],d['bump']
    ref = d['Constant']
    rows,unit_rows = [],[]
    fig,ax = plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for name in ['Clock',*MODELS]:
        p = d[name]
        assert np.isfinite(p).all() and p.min()>0
        bits = (y*np.log(p/ref)-p+ref)/np.log(2)
        def score(mask):
            return bits[mask].sum()/y[mask].sum()
        rows.append([name,score(slice(None)),score(~bump),score(bump),p.max(),
                     *[score(blocks(len(y))==i) for i in range(4)]])
        for unit,n,g in zip(d['units'],y.sum((0,1)),bits.sum((0,1))):
            unit_rows.append([name,unit,n,g/n if n else ''])
    for path,header,data in [('encoding','model,overall,reach,bump,max_count,block0,block1,block2,block3',rows),
                             ('encoding_units','model,unit,spikes,bits_per_spike',unit_rows)]:
        with (OUT/(path+'.csv')).open('w') as f:
            writer = csv.writer(f,lineterminator='\n')
            writer.writerow(header.split(','))
            writer.writerows(data)
    ax[0].barh([r[0] for r in rows],[r[1] for r in rows],color='#18766a')
    ax[0].set_xlabel('Held-out gain vs constant (bits/spike)')
    for name,color in [('y','#182642'),('Hand','#ba5819'),('All','#18766a')]:
        ax[1].plot(START+20,d[name][bump].mean((0,2))/.04,label='Recorded' if name=='y' else name,color=color)
    ax[1].set(xlabel='Bin center from movement onset (ms)',ylabel='Mean rate per unit (Hz)',title='Bump trials across four blocks')
    ax[1].legend(frameon=False)
    for a in ax:
        a.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'encoding.png',dpi=150)


if __name__=='__main__':
    main()
    report()

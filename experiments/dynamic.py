"""Temporal encoding with training-only kinematic compression and transients."""
import csv
import numpy as np
import matplotlib.pyplot as plt
from encoding import load, blocks, poisson, START, OUT


def normalize(x,fit):
    a = x[fit]
    return (x-a.mean((0,1)))/np.maximum(a.std((0,1)),1e-9)


def design(f,fit,saturate=True):
    # Project correlated joint and muscle channels onto training PCs.
    arm = normalize(np.dstack([f['j'],f['m']]),fit)
    rows = arm[fit].reshape(-1,arm.shape[-1])
    axes = np.linalg.eigh(rows.T@rows)[1][:,-24:]
    base = np.dstack([arm@axes,f['h'],f['f']])
    # Unsigned speed and load changes can drive responses across directions.
    v = f['h'][:,:,4:]
    force = f['f']
    extra = []
    for stream in (v,force):
        old,new = np.split(stream,2,axis=2)
        extra.extend(np.linalg.norm(a,axis=2) for a in (old,new,new-old))
    for key in ('m','j'):
        vel = np.split(f[key],2,axis=2)[1]
        old,new = np.split(vel,2,axis=2)
        extra.extend(np.linalg.norm(a,axis=2) for a in (old,new,new-old))
    designs = (base,np.dstack([base,*extra]))
    if not saturate:
        return designs
    return [np.tanh(normalize(x,fit)/2) for x in designs]


def main():
    ids,units,bump,f,y = load()
    ref = np.load('work/encoder.npz')
    assert np.array_equal(ids,ref['ids']) and np.array_equal(y,ref['y'])
    preds = {name:ref[name] for name in ('Hand + muscles','All')}
    for name in ('Regularized','Dynamic'):
        preds[name] = np.full(y.shape,np.nan)
    for k in range(4):
        fit = blocks(len(y))!=k
        for name,x in zip(('Regularized','Dynamic'),design(f,fit)):
            preds[name][~fit] = poisson(x,y,fit,penalty=.35)
    assert all(np.isfinite(p).all() and p.min()>0 for p in preds.values())
    np.savez('work/dynamic.npz',ids=ids,y=y,bump=bump,**preds)
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    with (OUT/'dynamic.csv').open('w') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow('model,bits_per_spike,max_count,above8,bump_peak_Hz,peak_center_ms,bump_curve_rmse_Hz,block0,block1,block2,block3'.split(','))
        baseline = ref['Constant']
        observed = y[bump].mean((0,2))/.04
        for name,p in preds.items():
            bits = (y*np.log(p/baseline)-p+baseline)/np.log(2)
            curve = p[bump].mean((0,2))/.04
            gains = [bits[m].sum()/y[m].sum() for m in (blocks(len(y))==k for k in range(4))]
            writer.writerow([name,bits.sum()/y.sum(),p.max(),(p>8).sum(),curve.max(),
                             START[curve.argmax()]+20,np.mean((curve-observed)**2)**.5,*gains])
    for ax,mask,title in zip(axes,[bump,~bump],['Bump','Reach']):
        for name,a,color in [('Recorded',y,'#16273b'),('Original',preds['All'],'#bc5522'),
                             ('Dynamic',preds['Dynamic'],'#007b75')]:
            ax.plot(START+20,a[mask].mean((0,2))/.04,'.-',label=name,color=color)
        ax.set(title=title,xlabel='Bin center from movement onset (ms)',ylabel='Mean firing rate (Hz)')
        ax.spines[['top','right']].set_visible(False)
        ax.legend(frameon=False)
    fig.savefig(OUT/'dynamic.png',dpi=150)


if __name__=='__main__':
    main()

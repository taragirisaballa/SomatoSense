"""Hand-only encoding, real-spike readout and browser parameter export."""
import csv
import json
from pathlib import Path
import numpy as np
import h5py
from encoding import load, poisson, blocks, OUT, START
from stability import latent
from noise_audit import readout, history


def support(a,query):
    # Exclude a query's entire trial during calibration.
    flat = a.reshape(-1,8)
    scores = []
    for first in range(0,len(query),16):
        x = query[first:first+16].reshape(-1,8)
        dist = (x*x).sum(1)[:,None]+(flat*flat).sum(1)-2*x@flat.T
        if a is query:
            dist[np.arange(len(x))[:,None],(first+np.arange(len(x))//8)[:,None]*8+np.arange(8)] = np.inf
        scores.extend(np.sqrt(np.maximum(0,dist.min(1))))
    return np.array(scores)


def main():
    ids,units,bump,f,y = load()
    with h5py.File('work/full.nwb') as file:
        t = file['intervals/trials']
        on = np.rint(t['move_onset_time'][:][np.isin(t['split'][:],[b'train',b'val'])]*1000).astype(int)
        pos = file['processing/behavior/hand_pos/data']
        truth = np.stack([pos[o+START[2:]+39] for o in on])*pos.attrs['conversion']*1000
    hand = f['h']
    v = hand[:,:,4:]
    x = np.dstack([hand,np.linalg.norm(v[:,:,:2],axis=2),np.linalg.norm(v[:,:,2:],axis=2),
                   np.linalg.norm(v[:,:,:2]-v[:,:,2:],axis=2)])
    fold = blocks(len(y))
    result = []
    recursive = []
    for k in [0,1,2,3,None]:
        fit = np.ones(len(y),bool) if k is None else fold!=k
        mean,std = x[fit].mean((0,1)),x[fit].std((0,1))
        z = (x-mean)/std
        features = np.tanh(z/2)
        m,s,w,b = poisson(features,y,fit,return_model=True)
        w = w/s[:,None]
        b = b-m@w
        W,B = readout(y,truth,fit)
        a = y[fit].reshape(-1,65)
        center = a.mean(0)
        axes = np.linalg.eigh(np.cov(a.T))[1][:,-10:]
        states = latent(y,(center,axes))
        limit = float(np.quantile(np.linalg.norm(states[fit],axis=2),.90))
        aug = np.dstack([features,np.tanh(states/2)])
        rm,rs,rw,rb = poisson(aug,y,fit,return_model=True)
        rw = rw/rs[:,None]
        rb = rb-rm@rw
        # No observed spikes enter free-running predictions.
        state = np.zeros((len(y),10))
        generated = []
        for frame in range(8):
            inp = np.column_stack([features[:,frame],np.tanh(state/2)])
            counts = np.exp(inp@rw+rb)
            generated.append(counts)
            state = .5*(state+(counts-center)@axes)
            state *= np.minimum(1,limit/np.maximum(np.linalg.norm(state,axis=1,keepdims=True),1e-12))
        generated = np.stack(generated,axis=1)
        ref = z[fit,:,:8]
        radius = np.quantile(support(ref,ref),.99)
        if k is None:
            model = dict(rw=rw,rb=rb,axes=axes,center=center,limit=limit,mean=mean,std=std,w=w,b=b,W=W,B=B,radius=radius,
                         centers=ref.reshape(-1,8),home=hand[:,0,2:4].mean(0))
            Path('simulation/model.js').write_text('const MODEL='+json.dumps(model,default=lambda a:a.tolist(),allow_nan=False)+';\n')
            Path("work/recurrent_check.json").write_text(json.dumps(generated[0].tolist()))
            check = hand[0]
            p = np.exp(features[0]@w+b)
            Path('work/parity.json').write_text(json.dumps([a.tolist() for a in (check,p,history(p[None])[0]@W+B)]))
            break
        p = np.exp(features[~fit]@w+b)
        actual = y[~fit]
        base = y[fit].mean((0,1))
        bits = (actual*np.log(p/base)-p+base)/np.log(2)
        rp = generated[~fit]
        gain = (actual*np.log(rp/base)-rp+base).sum()/actual.sum()/np.log(2)
        error = history(rp)@W+B-truth[~fit]
        recursive.append([k,gain,rp.max(),np.sqrt((error**2).sum(2).mean())])
        pred = history(p)@W+B
        var = history(p)@(W*W)
        recorded = history(actual)@W+B
        outside = support(ref,z[~fit,:,:8]).reshape(-1,8)>radius
        assert np.isfinite(pred).all()
        for label,mask in [('all',np.ones(len(p),bool)),('bump',bump[~fit]),('reach',~bump[~fit])]:
            def rmse(a):
                return np.sqrt(a[mask].sum(2).mean())
            target = truth[~fit]
            result.append([k,label,mask.sum(),bits[mask].sum()/actual[mask].sum(),p[mask].max(),
                           rmse((target-truth[fit].mean((0,1)))**2),rmse((target-recorded)**2),
                           rmse((target-pred)**2),rmse((target-pred)**2+var),outside[mask].mean()])
    with (OUT/'twin_recurrent.csv').open('w') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(['block','recursive_bits_per_spike','max_expected','expected_mm'])
        writer.writerows(recursive)
    with (OUT/'twin.csv').open('w') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow('block,group,n,bits_per_spike,max_count,mean_mm,recorded_mm,expected_mm,sampled_mm,outside'.split(','))
        writer.writerows(result)


if __name__=='__main__':
    main()

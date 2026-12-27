"""Test latent clipping in short held-out physically driven replay."""
import csv
import numpy as np
from stability import latent, blocks, OUT
from recurrent import advance, rates
from noise_audit import readout, history, vector_loss
from manifold import recording


def main():
    d = np.load('work/recurrent.npz')
    rt = np.load('work/roundtrip.npz')
    assert np.array_equal(d['ids'],rt['ids'])
    y,bump,truth = d['y'],d['bump'],rt['truth']
    _,_,_,angles = recording()
    groups = {'all':np.ones(len(y),bool),'reach':~bump,'bump':bump}
    force = np.linalg.norm(truth[:,:,4:],axis=2).max(1)
    groups['high force'] = bump & (force>=np.quantile(force[bump],.75))
    for a in range(0,360,45):
        groups[str(a)] = bump & (angles==a)
    rows = []
    for name in ['Recorded','Original','Bounded']:
        reps = 1 if name=='Recorded' else 50
        losses = np.zeros((len(y),3))
        curves = np.zeros(y.shape[:2])
        maxima = np.zeros(len(y))
        clipped = np.zeros(len(y))
        for k in range(4):
            m = blocks(len(y))==k
            s = np.load(f'work/state{k}.npz')
            proj = s['mu'],s['axes']
            limit = np.quantile(np.linalg.norm(latent(y[~m],proj),axis=2),.90)
            model = tuple(s['Hybrid'+str(i)] for i in range(4))
            w,b = readout(y,truth,~m)
            for rep in range(reps):
                z = y[m].copy()
                if name!='Recorded':
                    state = np.zeros((m.sum(),10))
                    for t in range(8):
                        a = np.column_stack([s['physical'][:,t],np.tanh(state/2)])
                        p = rates(model,a)
                        maxima[m] = np.maximum(maxima[m],p.max(1))
                        rng = np.random.default_rng([55,k,rep,t])
                        z[:,t] = rng.poisson(p)
                        state = advance(state,z[:,t],proj)
                        if name=='Bounded' and t<7:
                            norm = np.linalg.norm(state,axis=1,keepdims=True)
                            clipped[m] += (norm[:,0]>limit)/(7*reps)
                            state *= np.minimum(1,limit/np.maximum(norm,1e-12))
                            assert np.all(np.linalg.norm(state,axis=1)<=limit+1e-9)
                losses[m] += vector_loss((history(z)@w+b-truth[m])**2)/reps
                curves[m] += z.mean(2)/(.04*reps)
        for label,idx in groups.items():
            curve = curves[idx].mean(0)
            rows.append([name,label,idx.sum(),*np.sqrt(losses[idx].mean(0)),curve.max(),
                         40*curve.argmax()-60,maxima[idx].max() if name!='Recorded' else '',
                         clipped[idx].mean() if name=='Bounded' else ''])
    with (OUT/'driven.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('model,group,n,pos_mm,vel_mm_s,force_N,peak_Hz,peak_ms,max_expected,clipped_fraction'.split(','))
        writer.writerows(rows)


if __name__=='__main__':
    main()

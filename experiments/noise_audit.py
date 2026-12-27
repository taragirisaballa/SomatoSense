"""Exact expected squared decoder loss for independent Poisson observations."""
import csv
import numpy as np
from roundtrip import history
from encoding import blocks, OUT


def readout(y,truth,fit):
    a = history(y[fit]).reshape(-1,195)
    b = truth[fit].reshape(-1,truth.shape[-1])
    sd = a.std(0)
    sd[sd==0] = 1
    z = (a-a.mean(0))/sd
    w = np.linalg.solve(z.T@z+.1*len(z)*np.eye(195),z.T@(b-b.mean(0)))/sd[:,None]
    return w,b.mean(0)-a.mean(0)@w


def vector_loss(x):
    return x.reshape(len(x),-1,3,2).sum(-1).mean(1)


def main():
    d = np.load('work/dynamic.npz')
    r = np.load('work/roundtrip.npz')
    assert np.array_equal(d['ids'],r['ids'])
    fold = blocks(len(d['ids']))
    truth = r['truth']
    rng = np.random.default_rng(42)
    loss = np.zeros((2,len(fold),2,3))
    for k in range(4):
        test = fold==k
        w,b = readout(d['y'],truth,~test)
        np.testing.assert_allclose(history(d['y'][test])@w+b,r['Recorded'][test],atol=1e-8)
        for j,name in enumerate(['All','Dynamic']):
            x = history(d[name][test])
            loss[j,test,0] = vector_loss((x@w+b-truth[test])**2)
            loss[j,test,1] = vector_loss(x@(w*w))
    total = loss.sum(2)
    idx = rng.integers(len(fold),size=(5000,len(fold)))
    samples = np.sqrt(total[:,idx].mean(2))
    ci = np.percentile(samples[1]-samples[0],[2.5,97.5],axis=0)
    print('RMSE',np.sqrt(total.mean(1)),'gap interval',ci)
    print('MSE components',loss.mean(1))
    with (OUT/'noise_audit.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['target','source','mean_mse','sampling_mse','rmse','dynamic_minus_old_low','high'])
        for i,key in enumerate(['position_mm','velocity_mm_s','force_N']):
            for j,name in enumerate(['All','Dynamic']):
                writer.writerow([key,name,*loss[j,:,:,i].mean(0),np.sqrt(total[j,:,i].mean()),*ci[:,i]])
    mu = d['Dynamic']
    residual = d['y']-mu
    print('dispersion',np.sum(residual**2)/mu.sum(),
          'population variance ratio',np.sum(residual.sum(2)**2)/mu.sum(),
          'lag product',np.sum(residual[:,1:]*residual[:,:-1])/np.sum(residual[:,:-1]**2))


if __name__=='__main__':
    main()

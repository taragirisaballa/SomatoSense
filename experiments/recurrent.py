"""Low-rank autoregressive Poisson encoder. No held-out neural initialization."""
import csv
import numpy as np
from dynamic import design
from encoding import blocks, load, poisson, OUT


def rates(model,x):
    mu,sd,w,b = model
    return np.exp((x-mu)/sd@w+b)


def advance(state,counts,projection):
    mu,axes = projection
    return .5*state+.5*((counts-mu)@axes)


def rollout(model, projection, physical, steps, rng=None, n=None, gain=1.):
    state = np.zeros((len(physical) if physical is not None else n,10))
    means, draws, states = [],[],[]
    for t in range(steps):
        x = np.tanh(gain*state/2)
        if physical is not None:
            x = np.column_stack([physical[:,t],x])
        p = rates(model,x)
        y = p if rng is None else rng.poisson(p)
        means.append(p)
        draws.append(y)
        states.append(state)
        state = advance(state,y,projection)
    return tuple(np.stack(a,1) for a in (means,draws,states))


def main():
    ids,units,bump,f,y = load()
    fold = blocks(len(ids))
    output = {key:np.zeros_like(y,dtype=float) for key in
              ['Physical','History','Hybrid','Recursive','Unforced','Baseline']}
    for k in range(4):
        fit = fold!=k
        physical = design(f,fit)[1]
        rows = y[fit].reshape(-1,65)
        mu = rows.mean(0)
        axes = np.linalg.eigh(np.cov(rows.T))[1][:,-10:]
        projection = mu,axes
        state = np.zeros((len(y),10))
        features = []
        for t in range(y.shape[1]):
            features.append(np.tanh(state/2))
            state = advance(state,y[:,t],projection)
        neural = np.stack(features,1)
        params = {}
        for key,x in [('Physical',physical),('History',neural),('Hybrid',np.dstack([physical,neural]))]:
            model = poisson(x,y,fit,return_model=True)
            output[key][~fit] = rates(model,x[~fit])
            for j,a in enumerate(model):
                params[key+str(j)] = a
        output['Baseline'][~fit] = mu
        output['Recursive'][~fit] = rollout(model,projection,physical[~fit],8)[0]
        hist = tuple(params['History'+str(j)] for j in range(4))
        output['Unforced'][~fit] = rollout(hist,projection,None,8,n=sum(~fit))[0]
        np.savez(f'work/state{k}.npz',mu=mu,axes=axes,physical=physical[~fit],**params)
    np.testing.assert_allclose(output['Physical'],np.load('work/light.npz')['rates'])
    np.testing.assert_allclose(output['Hybrid'][:,0],output['Recursive'][:,0])
    np.savez('work/recurrent.npz',ids=ids,units=units,bump=bump,y=y,**output)
    with (OUT/'recurrent.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('model,bits_per_spike,peak_bump_hz,peak_ms,max_expected,unit1001_pre_hz,b0,b1,b2,b3'.split(','))
        ref = output['Baseline']
        for name,p in output.items():
            bits = (y*np.log(p/ref)-p+ref)/np.log(2)
            curve = p[bump].mean((0,2))/.04
            writer.writerow([name,bits.sum()/y.sum(),curve.max(),curve.argmax()*40-60,
                             p.max(),p[~bump,1,list(units).index(1001)].mean()/.04,
                             *[bits[fold==k].sum()/y[fold==k].sum() for k in range(4)]])


if __name__=='__main__':
    main()

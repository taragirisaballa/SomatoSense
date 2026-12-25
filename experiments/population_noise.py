"""Generate count populations using empirical dependence and Poisson marginals."""
import csv
import numpy as np
import matplotlib.pyplot as plt
from dynamic import design
from encoding import load, poisson, blocks, OUT
from noise_audit import readout, vector_loss, history


def ranks(count,mu,rng):
    # Randomized probability integral transform for discrete counts.
    mass = np.exp(-mu)
    below = np.zeros_like(mu)
    for k in range(1,int(count.max())+1):
        below += mass*(count>=k)
        mass = np.where(count>=k,mass*mu/k,mass)
    values = below+rng.random(mu.shape)*mass
    flat = values.reshape(-1,mu.shape[-1])
    return flat.argsort(0).argsort(0).reshape(mu.shape)


def draw(mu,rank,rng,temporal):
    n,t,_ = mu.shape
    if temporal:
        # Shared trial and circular shift give every frame uniform rank marginals.
        idx = rng.integers(len(rank),size=(n,1))
        bins = (rng.integers(t,size=(n,1))+np.arange(t))%t
        r = rank[idx,bins]
    else:
        r = rank.reshape(-1,mu.shape[-1])[rng.integers(len(rank)*t,size=(n,t))]
    u = (r+rng.random(mu.shape))/(len(rank)*t)
    mass = np.exp(-mu)
    cdf = mass.copy()
    y = np.zeros(mu.shape,dtype=int)
    for k in range(1,100):
        active = u>cdf
        if not active.any():
            return y
        y += active
        mass *= mu/k
        cdf += mass
    raise ArithmeticError('Poisson quantile did not converge')


def stats(y,mu,w,b,truth):
    r = y-mu
    loss = vector_loss((history(y)@w+b-truth)**2)
    return np.r_[(r*r).sum(),(r.sum(2)**2).sum(),(r[:,1:]*r[:,:-1]).sum(),
                 (r[:,:-1]**2).sum(),loss.sum(0)]


def pairs(y,mu):
    r = (y-mu).reshape(-1,y.shape[-1])
    return np.cov(r.T)[np.triu_indices(r.shape[-1],1)]


def main():
    ids,units,bump,f,y = load()
    data = np.load('work/dynamic.npz')
    rt = np.load('work/roundtrip.npz')
    assert np.array_equal(ids,rt['ids']) and np.array_equal(y,data['y'])
    mu = data['Dynamic']
    truth = rt['truth']
    fold = blocks(len(y))
    rng = np.random.default_rng(42)
    names = ['Recorded','Independent','Shared frame','Shared sequence']
    results = np.zeros((4,4,7))
    cov = np.zeros((4,4,2080))
    examples = np.zeros_like(mu)
    for k in range(4):
        fit = fold!=k
        x = design(f,fit)[1]
        train_mu = poisson(x,y,fit,penalty=.35,return_train=True)
        rank = ranks(y[fit],train_mu,rng)
        w,b = readout(y,truth,fit)
        rates = mu[~fit]
        args = rates,w,b,truth[~fit]
        cov[k,0] = pairs(y[~fit],rates)
        results[k,0] = stats(y[~fit],*args)
        for _ in range(50):
            for j,sample in enumerate([rng.poisson(rates),draw(rates,rank,rng,False),
                                       draw(rates,rank,rng,True)],1):
                cov[k,j] += pairs(sample,rates)/50
                results[k,j] += stats(sample,*args)/50
                if j==3:
                    examples[~fit] = sample
    np.savez('work/population_samples.npz',ids=ids,units=units,generated=examples)
    with (OUT/'population_noise.csv').open('w') as out:
        writer = csv.writer(out,lineterminator='\n')
        writer.writerow('block,source,unit_ratio,population_ratio,lag1,position_mm,velocity_mm_s,force_N,pair_cov_rmse'.split(','))
        for k in [0,1,2,3,'all']:
            mask = np.ones(len(y),bool) if k=='all' else fold==k
            v = results.sum(0) if k=='all' else results[k]
            values = np.column_stack((v[:,:2]/mu[mask].sum(),v[:,2]/v[:,3],np.sqrt(v[:,4:]/mask.sum())))
            for name,row in zip(names,values):
                diff = cov[:,names.index(name)]-cov[:,0]
                writer.writerow([k,name,*row,np.sqrt(np.mean((diff if k=='all' else diff[k])**2))])
    print(values)
    fig,axes = plt.subplots(1,3,figsize=(11,4),layout='constrained')
    for ax,j,title in zip(axes,[1,2,3],['Population residual ratio','Adjacent-bin residual slope','Position RMSE (mm)']):
        ax.bar(range(4),values[:,j],color=['#21384d','#a2aeb7','#008478','#bb5a29'])
        ax.set_xticks(range(4),names,rotation=28,ha='right')
        ax.set_title(title)
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'population_noise.png',dpi=150)


if __name__=='__main__':
    main()

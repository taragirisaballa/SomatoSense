"""Frozen Stage 03E comparison. Run from the project root."""
import csv
import numpy as np
from alarms import metrics, BUDGET, OUT
from context import gate, windows
from manifold import recording
from transfer import motion

SEEDS = (11, 23, 47)
METHODS = ['Logistic','Directional','Accumulation','GRU']


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-50,50)))


def network(x, params, y=None):
    """Reset-before GRU, returning logits or mean BCE gradients."""
    W,U,b,V,c = params
    h = np.zeros((len(x),len(U)))
    cache = []
    for a in x.transpose(1,0,2):
        gx, candidate = np.split(a@W+b,[2*len(U)],axis=1)
        gates, state = np.split(U,[2*len(U)],axis=1)
        r,z = np.split(sigmoid(gx+h@gates),2,axis=1)
        n = np.tanh(candidate+(r*h)@state)
        cache.append((a,h,r,z,n))
        h = z*h+(1-z)*n
    logits = (h@V+c).ravel()
    if y is None:
        return logits
    err = (sigmoid(logits)-y)[:,None]/len(y)
    grad = [np.zeros_like(p) for p in params]
    grad[3] = h.T@err
    grad[4] = err.sum(0)
    dh = err@V.T
    for a,h,r,z,n in reversed(cache):
        dn = dh*(1-z)*(1-n*n)
        drh = dn@state.T
        dg = np.column_stack([drh*h*r*(1-r),dh*(h-n)*z*(1-z)])
        dx = np.column_stack([dg,dn])
        grad[0] += a.T@dx
        grad[1] += np.column_stack([h.T@dg,(r*h).T@dn])
        grad[2] += dx.sum(0)
        dh = dh*z+drh*r+dg@gates.T
    return grad


def recurrent(x,y,fit,seed):
    rng = np.random.default_rng(seed)
    a = x[fit]
    data = (x-a.mean((0,1)))/np.maximum(a.std((0,1)),.1)
    d,h = x.shape[-1],12
    params = [rng.normal(size=(d,3*h))/np.sqrt(d),
              rng.normal(size=(h,3*h))/np.sqrt(h),np.zeros(3*h),
              rng.normal(size=(h,1))/np.sqrt(h),np.zeros(1)]
    m,v = [[np.zeros_like(p) for p in params] for _ in range(2)]
    pos,neg = [np.flatnonzero(fit & mask) for mask in (y,~y)]
    for step in range(1,201):
        batch = np.r_[rng.choice(pos,64),rng.choice(neg,192)]
        for j,g in enumerate(network(data[batch],params,y[batch])):
            m[j] = .9*m[j]+.1*g
            v[j] = .999*v[j]+.001*g*g
            params[j] -= .005*(m[j]/(1-.9**step)/(np.sqrt(v[j]/(1-.999**step))+1e-8)
                               +.02*params[j])
    return sigmoid(network(data,params))


def calibrate(p,row,dt,n):
    options = []
    for t in np.r_[np.quantile(p,np.linspace(.90,1,201)),np.inf]:
        latency,false = metrics(p,t,row,dt,n)
        if false.sum() <= BUDGET*len(row)/3000:
            options.append((np.isfinite(latency).sum(),-false.sum(),t))
    return max(options)[2]


def main():
    _,train,bump,angle = recording()
    ids,_ = motion()
    row,time,x,event,_ = windows()
    dt = time-event[row]
    y = (dt>=20)&(dt<=200)
    # Six causal frames span 200 ms. Pad with zeros only at the trial start.
    index = np.arange(len(row))[:,None]+np.arange(-5,1)
    valid = (index>=0)&(row[index]==row[:,None])
    history = x[index]*valid[:,:,None]
    assert np.all(time[index][valid]<=np.broadcast_to(time[:,None],valid.shape)[valid])
    rng = np.random.default_rng(42)
    folds = np.full(len(train),-1)
    for flag in (False,True):
        sel = rng.permutation(np.flatnonzero(train & (bump==flag)))
        folds[sel] = np.arange(len(sel))%5
    scores = np.full((len(row),6),np.nan)
    for held in [0,1,2,3,4,-1]:
        fit = train[row] & (folds[row]!=held)
        test = folds[row]==held
        p = gate(x,y,fit)
        scores[test,0] = p[test]
        # Fit all eight against the same background. No direction input at inference.
        scores[test,1] = np.maximum.reduce([
            gate(x,y & (angle[row]==d),fit)[test] for d in range(0,360,45)])
        scores[test,2] = (p[index[:,-3:]]*valid[:,-3:]).mean(1)[test]
        for j,seed in enumerate(SEEDS):
            scores[test,3+j] = recurrent(history,y,fit,seed)[test]
        print('Scored fold',held,flush=True)
    assert np.isfinite(scores).all()
    np.savez('work/03e.npz',scores=scores,folds=folds)



def report(scores,folds):
    _,train,bump,angle = recording()
    ids,_ = motion()
    row,time,_,event,_ = windows()
    dt = time-event[row]
    summary, detail = [], []
    models = [*scores[:,:3].T,scores[:,3:].mean(1),*scores[:,3:].T]
    for name,p in zip(METHODS+[f'GRU-{s}' for s in SEEDS],models):
        cal = train[row]
        threshold = calibrate(p[cal],row[cal],dt[cal],len(train))
        lag,fa = metrics(p,threshold,row,dt,len(train))
        for split,mask in [('oof',train),('validation',~train)]:
            hit = np.isfinite(lag)&mask
            focus = mask&bump&(angle==135)
            summary.append([name,split,threshold,hit.sum(),sum(hit&focus),
                            sum(hit&~focus),fa[mask].sum(),fa[mask].sum()*3000/mask[row].sum(),
                            np.median(lag[hit]) if hit.any() else ''])
            print(name,split,*summary[-1][3:7],summary[-1][-1])
            for i in np.flatnonzero(mask):
                detail.append([name,split,ids[i],folds[i],angle[i] if bump[i] else '',
                               lag[i] if hit[i] else '',fa[i]])
    for key,header,records in [
        ('temporal','model,split,threshold,hits,hits135,other_hits,false,false_per_min,median_ms',summary),
        ('temporal_trials','model,split,id,fold,bump_angle,latency_ms,false',detail)]:
        with (OUT/(key+'.csv')).open('w') as f:
            writer = csv.writer(f,lineterminator='\n')
            writer.writerow(header.split(','))
            writer.writerows(records)


if __name__=='__main__':
    main()
    report(**np.load('work/03e.npz'))

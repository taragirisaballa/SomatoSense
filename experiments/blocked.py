"""Nested calibration on contiguous trial blocks. Run from the project root."""
import csv
from itertools import combinations
import numpy as np
from temporal import METHODS, SEEDS, recurrent, calibrate
from alarms import metrics, OUT
from context import windows, gate
from manifold import recording


def blocks(n):
    return np.arange(n)*4//n


def main():
    _,_,bump,angle = recording()
    row,time,x,event,_ = windows()
    dt = time-event[row]
    y = (dt>=20)&(dt<=200)
    block = blocks(len(bump))
    index = np.arange(len(row))[:,None]+np.arange(-5,1)
    valid = (index>=0)&(row[index]==row[:,None])
    history = x[index]*valid[:,:,None]
    scores = {}
    # Holding out A and B gives both A's inner predictions for B and vice versa.
    for size in (1,2):
        for held in combinations(range(4),size):
            fit = ~np.isin(block[row],held)
            p = gate(x,y,fit)
            direct = np.maximum.reduce([gate(x,y & (angle[row]==d),fit)
                                        for d in range(0,360,45)])
            smooth = (p[index[:,-3:]]*valid[:,-3:]).mean(1)
            gru = np.mean([recurrent(history,y,fit,s) for s in SEEDS],0)
            scores[held] = np.stack([p,direct,smooth,gru])
            assert np.isfinite(scores[held]).all()
            print('Excluded',held,flush=True)
    results = []
    for j,name in enumerate(METHODS):
        latency = np.full(len(bump),np.inf)
        false = np.zeros(len(bump),int)
        for outer in range(4):
            cal = np.full(len(row),np.nan)
            for inner in set(range(4))-{outer}:
                m = block[row]==inner
                cal[m] = scores[tuple(sorted([outer,inner]))][j,m]
            mask = block!=outer
            m = mask[row]
            assert np.isfinite(cal[m]).all() and np.isnan(cal[~m]).all()
            threshold = calibrate(cal[m],row[m],dt[m],len(bump))
            lag,fa = metrics(scores[(outer,)][j],threshold,row,dt,len(bump))
            latency[~mask],false[~mask] = lag[~mask],fa[~mask]
            for group in ([outer,'all'] if outer==3 else [outer]):
                use = np.ones_like(mask) if group=='all' else ~mask
                hit = use & np.isfinite(latency)
                focus = use & bump & (angle==135)
                results.append([name,group,threshold if group!='all' else '',sum(use&bump),
                                hit.sum(),focus.sum(),sum(hit&focus),false[use].sum(),
                                false[use].sum()*3000/use[row].sum(),np.median(latency[hit]) if hit.any() else ''])
        print(results[-1])
    with (OUT/'blocked.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('method,block,threshold,bumps,hits,n135,hits135,false,false_per_min,median_ms'.split(','))
        writer.writerows(results)


if __name__ == '__main__':
    main()

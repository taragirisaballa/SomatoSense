"""Compare autonomous dynamics with held-out 320 ms recordings at equal sample size."""
import csv
import numpy as np
import matplotlib.pyplot as plt
from stability import latent, simulate, blocks, OUT, NAMES


def stats(y):
    # Remove time-specific mean across trials, keeping correlated trial fluctuations.
    r = y-y.mean(0)
    def lag(k):
        a,b = r[:,:-k],r[:,k:]
        return (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())
    return np.array([y.mean()/.04,*(lag(k) for k in range(1,6)),
                     (r*r).sum()/y.sum(),(r.sum(2)**2).sum()/y.sum()])


def main():
    y = np.load('work/recurrent.npz')['y']
    names = ['Recorded',*NAMES,'Tighter bound']
    scores = np.zeros((4,len(names),8))
    stress = []
    for k in range(4):
        test = y[blocks(len(y))==k]
        scores[k,0] = stats(test)
        s = np.load(f'work/state{k}.npz')
        proj = s['mu'],s['axes']
        for j,name in enumerate(names[1:],1):
            source = 'Original' if name=='Tighter bound' else name
            d = np.load(f'work/stability{k}_{source}.npz')
            model = tuple(d[f'p{i}'] for i in range(4))
            opts = {key:float(d[key]) for key in ['gain','limit'] if key in d}
            if name=='Tighter bound':
                states = latent(y[blocks(len(y))!=k],proj)
                opts['limit'] = np.quantile(np.linalg.norm(states,axis=2),.90)
            for seed in range(5):
                _,p,z = simulate(model,proj,len(test),250,5000+100*k+seed,**opts)
                stress.append([name,k,seed,p.max(),sum(p.max((1,2))>8),z[:,-25:].mean()/.04,*stats(z[:,-8:])])
                scores[k,j] += stats(z[:,:8])/5
    for key,header,rows in [
        ('realism','fold,model,hz,lag40,lag80,lag120,lag160,lag200,unit_ratio,pop_ratio',
         [[k,n,*scores[k,j]] for k in range(4) for j,n in enumerate(names)]),
        ('stress_seeds','model,fold,seed_index,max_expected,flagged_of_91,end_hz,last_hz,last40,last80,last120,last160,last200,last_unit,last_pop',stress)]:
        with (OUT/(key+'.csv')).open('w') as f:
            w = csv.writer(f,lineterminator='\n')
            w.writerow(header.split(','))
            w.writerows(rows)
    fig,axes = plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for j,(name,a,color) in enumerate(zip(names,scores.mean(0),
            ['#172944','#bc5228','#8e8893','#007969','#8552ac','#3976ac','#ba8414'])):
        selected = [r for r in stress if r[0]==name]
        print(name,a.round(3),sum(r[4] for r in selected),max([r[3] for r in selected] or [0]))
        axes[0].plot(np.arange(40,201,40),a[1:6],'.-',color=color,label=name)
        if selected:
            axes[1].barh(name,max(r[3] for r in selected),color=color)
    axes[0].set(xlabel='Lag (ms)',ylabel='Pooled count correlation',title='First 320 ms')
    axes[0].legend(frameon=False,fontsize=7)
    axes[1].axvline(8,color='gray',ls=':')
    axes[1].set(xlabel='Largest expected count per unit per 40 ms',title='10-second stress tests')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'realism.png',dpi=150)


if __name__=='__main__':
    main()

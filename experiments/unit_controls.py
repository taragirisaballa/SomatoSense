"""Isolate stabilization steps and inspect direction-specific response amplitude."""
import csv
import numpy as np
import matplotlib.pyplot as plt
from dynamic import design
from encoding import load, blocks, poisson, OUT, START
from noise_audit import readout, history, vector_loss
from manifold import recording
from unit_audit import write


def main():
    ids,units,bump,f,y = load()
    _,_,_,angles = recording()
    d = np.load('work/dynamic.npz')
    truth = np.load('work/roundtrip.npz')['truth']
    ref = np.load('work/encoder.npz')['Constant']
    fold = blocks(len(ids))
    models = {'Original':d['All'],'PCs':np.zeros_like(ref),'PCs + penalty':np.zeros_like(ref),
              'Saturated':d['Regularized'],'Dynamic':d['Dynamic'],'Unsaturated dynamic':np.zeros_like(ref)}
    models['Light dynamic'] = np.zeros_like(ref)
    for k in range(4):
        fit = fold!=k
        models['Light dynamic'][~fit] = poisson(design(f,fit)[1],y,fit,penalty=.1)
        base,extra = design(f,fit,saturate=False)
        for name,x,penalty in [('PCs',base,.1),('PCs + penalty',base,.35),
                               ('Unsaturated dynamic',extra,.35)]:
            models[name][~fit] = poisson(x,y,fit,penalty)
    np.savez('work/light.npz',rates=models['Light dynamic'])
    rows = []
    for name,p in models.items():
        loss = np.zeros((len(ids),3))
        variance = np.zeros_like(loss)
        for k in range(4):
            m = fold==k
            w,b = readout(y,truth,~m)
            variance[m] = vector_loss(history(p[m])@(w*w))
            loss[m] = vector_loss((history(p[m])@w+b-truth[m])**2)
        score = (y*np.log(p/ref)-p+ref).sum()/y.sum()/np.log(2)
        rows.append([name,score,p.max(),*np.sqrt(loss.mean(0)),*[loss[fold==k,0].mean() for k in range(4)],*np.sqrt((loss+variance).mean(0)),p[bump].mean((0,2)).max()/.04])
    write('unit_controls','model,bits_per_spike,max_count,pos_mm,vel_mm_s,force_N,b0_pos_mse,b1_pos_mse,b2_pos_mse,b3_pos_mse,sampled_mm,sampled_mm_s,sampled_N,bump_peak_Hz',rows)
    fig,axes = plt.subplots(2,3,figsize=(12,6),layout='constrained')
    records = []
    for j,unit in enumerate([1001,3801,5101]):
        u = list(units).index(unit)
        for name,p,color in [('Recorded',y,'#142c45'),('Original',d['All'],'#c35825'),
                             ('Dynamic',d['Dynamic'],'#008279'),('Light',models['Light dynamic'],'#8642a0')]:
            rate = p[~bump,:,u].mean(0)/.04
            late = [p[(~bump)&(angles==a),-3:,u].mean()/.04 for a in range(0,360,45)]
            records.append([unit,name,START[rate.argmax()]+20,rate.max(),np.ptp(late),*late])
            axes[0,j].plot(START+20,rate,'.-',label=name,color=color)
            axes[1,j].plot(range(0,360,45),late,'.-',color=color)
        axes[0,j].set(title=f'Unit {unit} · voluntary reaches',xlabel='Bin center (ms)')
        axes[1,j].set(xlabel='Target direction (degrees)',xticks=[0,90,180,270,315])
    axes[0,0].set_ylabel('Mean rate (Hz)')
    axes[1,0].set_ylabel('120–240 ms rate (Hz)')
    axes[0,0].legend(frameon=False)
    for ax in axes.flat:
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'unit_tuning.png',dpi=150)
    write('unit_tuning','unit,source,peak_ms,peak_hz,range_hz,d0,d45,d90,d135,d180,d225,d270,d315',records)


if __name__=='__main__':
    main()

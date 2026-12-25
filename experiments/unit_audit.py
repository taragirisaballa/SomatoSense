"""Exact signed decomposition of changes in frozen decoder squared error."""
import csv
import numpy as np
from noise_audit import readout, history, blocks, OUT
from manifold import recording


def write(name, header, rows):
    with (OUT/(name+'.csv')).open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(header.split(','))
        w.writerows(rows)


def main():
    d = np.load('work/dynamic.npz')
    e = np.load('work/encoder.npz')
    r = np.load('work/roundtrip.npz')
    y,truth = d['y'],r['truth']
    assert np.array_equal(e['ids'],d['ids']) and np.array_equal(r['ids'],d['ids'])
    _,_,bump,angle = recording()
    assert np.array_equal(bump,d['bump'])
    fold = blocks(len(y))
    effects = np.zeros((len(y),6,65,3))
    ablation = np.zeros_like(effects)
    steps = np.zeros((len(y),6,2,3))
    for k in range(4):
        m = fold==k
        w,b = readout(y,truth,~m)
        real = history(y[m])
        residual = real@w+b-truth[m]
        def parts(delta):
            return np.einsum('ntlu,luc->ntuc',delta.reshape(len(delta),6,3,65),w.reshape(3,65,6))
        removed = parts(history(y[~m]).mean((0,1))-real)
        ablation[m] = ((residual[:,:,None]+removed)**2-residual[:,:,None]**2).reshape(-1,6,65,3,2).sum(-1)
        x = [history(d[key][m]) for key in ('All','Regularized','Dynamic')]
        err = [a@w+b-truth[m] for a in x]
        for j in range(2):
            steps[m,:,j] = (err[j+1]**2-err[j]**2).reshape(-1,6,3,2).sum(-1)
        effects[m] = (parts(x[2]-x[0])*(err[2]+err[0])[:,:,None]).reshape(-1,6,65,3,2).sum(-1)
    np.testing.assert_allclose(effects.sum(2),steps.sum(2),atol=1e-7)
    def bits(p):
        return (y*np.log(p/e['Constant'])-p+e['Constant']).sum((0,1))/y.sum((0,1))/np.log(2)
    models = ['Hand','Hand + force','Joints','Muscles','All']
    values = np.column_stack([bits(e[a]) for a in models]+[bits(d['Dynamic'])])
    units = e['units']
    for i,key in enumerate(['position','velocity','force']):
        gap = effects[:,:,:,i].mean(1)
        impact = ablation[:,:,:,i].mean((0,1))
        byblock = np.stack([gap[fold==k].mean(0) for k in range(4)])
        rows = [[unit,*values[j],impact[j],gap[:,j].mean(),*byblock[:,j]] for j,unit in enumerate(units)]
        write('units_'+key,'unit,hand,hand_force,joints,muscles,original,dynamic,ablation_mse,delta_mse,b0,b1,b2,b3',rows)
        print(key,'steps',steps[:,:,:,i].mean((0,1)),'top impact',units[impact.argsort()[-5:]])
        for j in gap.mean(0).argsort()[-3:]:
            print(units[j],values[j,-2:].round(3),byblock[:,j].round(3))
    rows = []
    for label,mask in [('reach',~bump),('bump',bump)]:
        for group,idx in [('all',mask)]+[(str(a),mask&(angle==a)) for a in range(0,360,45)]:
            for t in range(6):
                rows.append([label,group,idx.sum(),39+40*t,*effects[idx,t].sum(1).mean(0)])
        print(label,effects[mask].sum(2).mean(0).round(2))
    write('unit_windows','condition,direction,n,ms,position,velocity,force',rows)


if __name__=='__main__':
    main()

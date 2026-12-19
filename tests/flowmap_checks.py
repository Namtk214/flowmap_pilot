"""Numerical reference only. Run: python flowmap_checks.py (NumPy + SciPy).
Pass pooled [K,d] arrays and symmetric distance matrices with zero diagonals.
Use per_prompt separately for DreamSim, LPIPS and DINO. Bootstrap prompt rows.
"""
import numpy as np
from scipy.stats import spearmanr

def centered(h):
    h = np.asarray(h, dtype=float)
    if h.ndim != 2 or len(h)<2 or not np.isfinite(h).all():
        raise ValueError('invalid features')
    h = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
    return (h-h.mean(0))/np.sqrt(len(h)-1)

def bures(h, ref, mode='gram', scale=1.0):
    """Scale multiplies reference Gram, not reference features."""
    x,y = centered(h),centered(ref)*np.sqrt(scale)
    if len(x)!=len(y) or scale<=0:
        raise ValueError('invalid reference')
    if mode=='cov':
        cross = x@y.T
    elif mode=='gram':
        w,v = np.linalg.eigh(y@y.T)
        w[w<1e-13*max(w.max(),1e-15)] = 0
        cross = np.sqrt(w)[:,None]*(v.T@x)
    else:
        raise ValueError(mode)
    s = np.linalg.svd(cross,compute_uv=False).sum()
    return max(0., ((x*x).sum()+(y*y).sum()-2*s)/((y*y).sum()+1e-8))

def corr(x,y):
    if np.ptp(x)==0 or np.ptp(y)==0:
        return np.nan
    return float(spearmanr(x,y).statistic)

def per_prompt(reward, dist, rho, held=None):
    r,d = np.asarray(reward,float),np.asarray(dist,float)
    n=len(r)
    if (n<3 or r.shape!=(n,) or d.shape!=(n,n) or
        not np.isfinite(r).all() or not np.isfinite(d).all() or
        not np.allclose(d,d.T) or not np.allclose(d.diagonal(),0)):
        raise ValueError('check group')
    best = int(r.argmax())
    pairs = d[np.triu_indices(n,1)]
    nearest=np.min(np.where(np.eye(n,dtype=bool),np.inf,d),axis=1)
    out=dict(slot=best,top1=r[best],mean=r.mean(),worst=r.min(),
             sat=np.mean(r>=rho),all_sat=float(r.min()>=rho),
             diversity=pairs.mean(),minimum=pairs.min(),nn=nearest.mean(),
             within=corr(r,d.sum(1)/(n-1)),near_corr=corr(r,nearest))
    for name,h in (held or {}).items():
        h=np.asarray(h,float)
        if h.shape!=r.shape or not np.isfinite(h).all():
            raise ValueError(name)
        out[name+'_top1']=h[best]
        out[name+'_mean']=h.mean()
        out[name+'_min']=h.min()
    out['loo']=[]
    for i in range(n):
        keep=np.arange(n)!=i
        reduced=d[np.ix_(keep,keep)][np.triu_indices(n-1,1)].mean()
        out['loo'].append(dict(removed=i,div=reduced,delta=pairs.mean()-reduced,
                               worst=r[keep].min(),mean=r[keep].mean()))
    return out

def paired(a,b,draws=10000,seed=20261219):
    """Arrays must be aligned by prompt ID, repeats averaged within prompt."""
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.ndim!=1 or a.shape!=b.shape or len(a)<2 or not np.isfinite(a-b).all():
        raise ValueError('unmatched prompts')
    rng=np.random.default_rng(seed)
    delta=a-b
    sims=np.array([rng.choice(delta,len(a)).mean() for _ in range(draws)])
    return dict(delta=delta.mean(),ci=np.percentile(sims,[2.5,97.5]),
                win=np.mean((a>b)+.5*(a==b)))

if __name__=='__main__':
    angles=np.arange(8)*np.pi/4
    ref=np.c_[np.cos(angles),np.sin(angles),np.zeros((8,2))]
    clones=np.repeat(ref[::2],2,axis=0)
    rot=np.roll(ref,2,axis=1)
    assert bures(ref,ref)<1e-7 and bures(clones,ref,'cov')<1e-7
    assert np.isclose(bures(clones,ref),.1522409349)
    assert bures(rot,ref)<1e-7 and np.isclose(bures(rot,ref,'cov'),2)
    assert np.isclose(bures(np.ones_like(ref),ref),1)
    rng=np.random.default_rng(48)
    for _ in range(100):
        a,b=rng.normal(size=(8,17)),rng.normal(size=(8,22))
        x,y=centered(a),centered(b)
        expected=((x*x).sum()+(y*y).sum()-2*np.linalg.svd(x.T@y,compute_uv=False).sum())/((y*y).sum()+1e-8)
        assert abs(expected-bures(a,b))<1e-8
        assert bures(a[[1,0,2,3,4,5,6,7]],a,'cov')<1e-7
    d=np.linalg.norm(ref[:,None]-ref[None,:],axis=-1)
    r=np.arange(8)
    m=per_prompt(r,d,3.5,{'held':-r})
    assert m['slot']==7 and m['held_top1']==-7 and m['sat']==.5
    assert np.isclose(np.mean([v['delta'] for v in m['loo']]),0)
    assert per_prompt(np.ones(8),d,1)['slot']==0
    assert np.allclose(paired(r+1,r)['ci'],[1,1])
    print('PASS: geometry, 100 cross-space checks, Bo8, held-out, SAT, LOO and paired CI')

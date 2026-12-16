"""Pre-specified mixed-question ranking diagnostics, independent of the actor."""
import numpy as np
from scipy.stats import rankdata

SEEDS=(1729,2718,3141)
ENSEMBLE=(8,17,27)
DEFAULT=27
ORDER=tuple(dict.fromkeys((DEFAULT,*ENSEMBLE,35,0,26,28,20,23,32,*range(36))))
EPOCHS=5
K=102   # floor(0.2*512)
def auc(y,s):
    n=y.sum()
    return float((rankdata(s)[y].sum()-n*(n+1)*.5)/(n*(len(y)-n)))

def metrics(y,s):
    # Label = the five responses contain at least one correct and one incorrect answer.
    y=np.asarray(y,dtype=bool)
    s=np.asarray(s,dtype=np.float64)
    assert s.shape==y.shape==(512,) and 0<y.sum()<512
    assert np.isfinite(s).all() and s.min()>=0 and s.max()<=1
    order=np.argsort(-s,kind='stable')
    rank=y[order].astype('float64')
    last=np.flatnonzero(np.r_[np.diff(s[order])!=0,True])
    tp=rank.cumsum()[last]
    rec=tp/y.sum()
    prec=tp/(last+1)
    ap=prec@np.diff(np.r_[0.,rec])
    auc2=np.trapz(np.r_[0.,rec],np.r_[0.,(last+1-tp)/(len(y)-y.sum())])
    score=auc(y,s)
    assert abs(auc2-score)<1.e-12
    # Fractional inclusion for exact ties at the cutoff, so ranking does not depend on file order.
    threshold=s[order[K-1]]
    n_top=float(y[s>threshold].sum()+(K-(s>threshold).sum())*y[s==threshold].mean())
    return dict(roc_auc=score,ap=float(ap),hits_at_102=n_top,precision_at_102=n_top/K,
                n_unique=len(last),mean_score=float(s.mean()),brier=float(np.mean((y-s)**2)))

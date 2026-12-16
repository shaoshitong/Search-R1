"""Read-only with respect to the examples and fits. Export summary statistics only."""
import json, os, csv, io, time
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from data3 import ROOT, D, read, log, save, sha
from measure import metrics, ORDER, DEFAULT, SEEDS, ENSEMBLE, EPOCHS, K

R=ROOT/'results'
F=ROOT/'features'
TABLES=ROOT/'tables'

def tabulate(name,records):
    dst=TABLES/name
    buf=io.StringIO()
    out=csv.DictWriter(buf,fieldnames=list(records[0]))
    out.writeheader()
    out.writerows(records)
    tmp=dst.with_suffix('.tmp')
    tmp.write_text(buf.getvalue())
    tmp.replace(dst)

def pair_kernel(y,scores):
    dif=scores[:,y,None]-scores[:,None,~y]
    return ((dif>0)+.5*(dif==0)).mean(axis=0)

def paired_ci(y,first,second,repeat=4000):
    # Stratified paired bootstrap of *questions*. All seeds see the same resample.
    kernel=pair_kernel(y,first)-pair_kernel(y,second)
    r=np.random.default_rng(107)
    pos,neg=kernel.shape
    p=r.multinomial(pos,np.full(pos,1./pos),size=repeat)
    n=r.multinomial(neg,np.full(neg,1./neg),size=repeat)
    trials=((p@kernel)*n).sum(axis=1)/(pos*neg)
    lo,hi=np.quantile(trials,[.025,.975])
    return dict(delta=float(kernel.mean()),low=float(lo),high=float(hi),replications=repeat)

def summary():
    cfg=read(R/'experiment.json')
    key=sha(R/'experiment.json')
    schema=read(F/'schema.json')
    assert cfg['feature_sha']==sha(F/'schema.json')==read(F/'ready.json')['source']
    assert schema['data_sha']==[sha(D/'prepared.json'),sha(D/'fixed-ready.json')]
    assert cfg['seeds']==list(SEEDS) and cfg['ensemble']==list(ENSEMBLE)
    assert cfg['readout']==DEFAULT and cfg['actor_updates']==0
    rows=schema['rows']
    i,j=cfg['test_index'],cfg['train_index']
    assert len(set(i))==len(i)==512 and len(set(j))==len(j)==5120
    assert not set(i).intersection(set(j)) and len({r['qid'] for r in rows})==5632
    assert all(rows[k]['split']=='diagnostic' for k in i) and all(rows[k]['split']=='train' for k in j)
    y=np.asarray([0<sum(rows[k]['y'])<5 for k in i])
    assert int(y.sum())==read(D/'fixed-ready.json')['mixed']
    mix_train=sum(0<sum(rows[k]['y'])<5 for k in j)
    packed={}; lengths={}; allruns=[]; summary=[]; stats={}; checks={}
    for layer in ORDER:
        for kind in (['linear','mlp','qdp'] if layer==DEFAULT else ['qdp']):
            label='%s-L%02d'%(kind,layer)
            actual=[]
            for seed in SEEDS:
                path=R/(label+'-%d.json'%seed)
                if not path.is_file():continue
                rec=read(path)
                assert (rec['experiment'],rec['layer'],rec['name'],rec['seed'])==(key,layer,kind,seed)
                assert rec['steps']==500 and rec['epochs']==EPOCHS and len(rec['train_history'])==EPOCHS
                scores=np.array(rec['mixed_prob'])
                logits=np.array(rec['logits'])
                assert logits.shape==(512,5) and np.isfinite(logits).all()
                from scipy.special import expit
                prob=expit(logits)
                direct=1.-prob.prod(1)-(1.-prob).prod(1)
                np.testing.assert_allclose(scores,direct,atol=2e-10,rtol=2e-8)
                vals=metrics(y,scores)
                assert abs(vals['roc_auc']-roc_auc_score(y,scores))<1.e-12
                assert abs(vals['ap']-average_precision_score(y,scores))<1.e-12
                for field,v in vals.items():assert abs(rec['stats'][field]-v)<1.e-10
                assert rec['layout_check']['max_other_branch_influence']<2.e-5
                allruns.append(dict(label=label,seed=seed,params=rec['params'],steps=rec['steps'],
                                    job=rec['job'],device=rec['device'],revision=rec['release'],
                                    seconds=rec['training_s'],**vals))
                actual.append(scores)
                checks[path.name]=sha(path)
                lengths[label]=rec['params']
            if len(actual)==len(SEEDS):packed[label]=np.array(actual)
    if not allruns:raise ValueError('No completed trial')
    for name,layers in [('equal-08-17-27',ENSEMBLE),('equal-00-through-35',range(36))]:
        labels=['qdp-L%02d'%k for k in layers]
        if all(k in packed for k in labels):
            packed[name]=np.mean([packed[k]for k in labels],axis=0)
            lengths[name]=sum(lengths[k]for k in labels)
    for label,mat in packed.items():
        measurements=[metrics(y,s)for s in mat]
        s=dict(label=label,params=lengths[label])
        for metric in ('roc_auc','ap','hits_at_102','precision_at_102'):
            arr=np.array([a[metric]for a in measurements])
            s[metric]=float(arr.mean())
            s[metric+'_sd']=float(arr.std(ddof=1))
        s.update({'auc_seed_'+str(seed):m['roc_auc']for seed,m in zip(SEEDS,measurements)})
        summary.append(s)
        stats[label]=s
    contrasts=[]
    for left,right in [('qdp-L27','linear-L27'),('qdp-L27','mlp-L27'),
                       ('equal-08-17-27','qdp-L27'),('equal-00-through-35','qdp-L27')]:
        if not all(k in packed for k in (left,right)):continue
        ci=paired_ci(y,packed[left],packed[right])
        assert abs(ci['delta']-(stats[left]['roc_auc']-stats[right]['roc_auc']))<1.e-12
        contrasts.append(dict(first=left,second=right,**ci))
    complete=(R/'complete.json').exists()
    if complete:
        end=read(R/'complete.json')
        assert end['count']==len(checks)==len(allruns)==114 and len(summary)==40
        assert end['files']==checks and end['experiment']==key and end['actor_updates']==0
    TABLES.mkdir(exist_ok=True)
    tabulate('trials.csv',allruns)
    if summary:tabulate('means.csv',sorted(summary,key=lambda m:m['label']))
    if contrasts:tabulate('differences.csv',contrasts)
    receipt=dict(train=5120,train_mixed=mix_train,diagnostic=len(y),diagnostic_mixed=int(y.sum()),
        random_top_k=K*y.mean(),K=K,seeds=list(SEEDS),mixed_rule='0 < correct < 5',
        features=read(F/'ready.json'),job_ids=sorted(set(m['job'] for m in allruns)),
        complete=complete,verified=len(checks),methods_with_three_seeds=len(packed),experiment=key,
        table_hashes={p.name:sha(p)for p in TABLES.glob('*.csv')},completed_at_utc=time.strftime('%FT%TZ',time.gmtime()))
    save(TABLES/'audit.json',receipt)
    print('verified',len(allruns),'of 114','complete',complete,'mixed',int(y.sum()),'/512')
    for s in sorted(summary,key=lambda r:-r['roc_auc']):
        if s['label'] in ['qdp-L27','linear-L27','mlp-L27','equal-08-17-27','equal-00-through-35'] or s['roc_auc']==max(r['roc_auc']for r in summary):
            print(s['label'],'roc %.5f ± %.5f, AP %.5f, hits %.2f'%(s['roc_auc'],s['roc_auc_sd'],s['ap'],s['hits_at_102']))
    for c in contrasts:print(c['first'],c['second'],*[round(c[f],5)for f in ('delta','low','high')])

if __name__=='__main__':summary()

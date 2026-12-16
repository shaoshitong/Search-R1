"""Post-hoc L27 robustness check. Keep all original trials, including flat predictions.

Repeat the matched protocol at one tenth of the learning rate for all three heads.
The experiment key and readout in the main sweep remain immutable.
"""
import math, time, os
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from fit import (R, F, DEVICE, BUDGET, read, save, sha, log, elapsed, get_batch,
                 load_layer, qwen_components, predict, plan, Probe, MODEL, joint_loss)
from measure import DEFAULT, EPOCHS, SEEDS, metrics
from summarize import paired_ci, TABLES, tabulate

OUT=R/'reduced-lr'
HEADS=('linear','mlp','qdp')
START,END=3.e-6,3.e-7

def repeat(name,seed,schedule,features,native,source):
    x,q,p,y,qlens,i_test=features
    torch.manual_seed(seed)
    m=Probe(name,native).to(DEVICE).train()
    params=list(m.parameters())
    weights=[a.detach().clone()for a in params]
    opt=torch.optim.Adam(params,lr=START,weight_decay=0.,fused=True)
    history=[]
    step=0
    t=time.monotonic()
    for epoch,groups in enumerate(schedule,1):
        accum=torch.zeros((),dtype=torch.float64,device=DEVICE)
        for idx,w in groups:
            rate=END+.5*(START-END)*(1+math.cos(math.pi*step/(EPOCHS*100-1)))
            opt.param_groups[0]['lr']=rate
            opt.zero_grad(set_to_none=True)
            z,ql,pl,b=get_batch(idx,w,x,q,p,y)
            with torch.autocast(DEVICE,dtype=torch.bfloat16):
                h=m(z,ql,pl,w)
                loss=joint_loss(h,b,group_weight=1.)['loss']
            loss.backward()
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(weights,params,.01)
                accum+=len(idx)*loss.detach()
            step+=1
        history.append(accum.item()/5120)
        assert math.isfinite(history[-1])
        log('LR check',name,seed,'epoch',epoch,'step',step,'loss',round(history[-1],5))
    assert len(params)==len(opt.state) and {int(s['step'].item())for s in opt.state.values()}=={500}=={step}
    with torch.no_grad():
        for a,b in zip(params,weights):a.copy_(b)
    label,prob,logits=predict(m,i_test,x,q,p,y,qlens)
    stats=metrics(label,prob)
    log('LOW_LR',name,seed,'AUC',stats['roc_auc'],'unique',stats['n_unique'])
    return dict(name=name,seed=seed,steps=step,lr=[START,END],layer=DEFAULT,train_loss=history,
                experiment=source,run_sha=sha(Path(__file__)),release=Path(__file__).parent.name,
                job=os.environ['SLURM_JOB_ID'],seconds=time.monotonic()-t,logits=logits.tolist(),
                stats=stats,mixed_prob=prob.tolist())

def main():
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    ready=read(R/'complete.json')
    config=read(R/'experiment.json')
    source=sha(R/'experiment.json')
    assert ready['count']==114 and ready['experiment']==source
    assert config['feature_sha']==sha(F/'schema.json') and config['readout']==DEFAULT
    assert config['code']=={s:sha(Path(__file__).parent/s)for s in config['code']}
    rows=read(F/'schema.json')['rows']
    qlens=[r['qlen']for r in rows]
    i_test=config['test_index']
    label=np.array([0<sum(rows[k]['y'])<5 for k in i_test])
    q=torch.tensor(qlens,device=DEVICE)
    p=torch.tensor([r['plen'] for r in rows],device=DEVICE)
    y=torch.tensor([r['y'] for r in rows],dtype=torch.float32,device=DEVICE)
    native=qwen_components(MODEL)
    x=load_layer(DEFAULT,rows,config['feature_sha'])
    feats=(x,q,p,y,qlens,i_test)
    measures=[]
    matrix={name:[]for name in HEADS}
    hashes={}
    for seed in SEEDS:
        groups=plan(config['train_index'],qlens,seed)
        for name in HEADS:
            f=OUT/('%s-L%02d-%d.json'%(name,DEFAULT,seed))
            if not f.exists():
                if elapsed()>BUDGET-35:
                    log('time boundary, resume LR check');return
                save(f,repeat(name,seed,groups,feats,native,source))
            rec=read(f)
            assert (rec['name'],rec['seed'],rec['lr'],rec['layer'],rec['steps'],rec['experiment'])==(name,seed,[START,END],DEFAULT,500,source)
            p0=np.asarray(rec['mixed_prob'])
            from scipy.special import expit
            v=expit(np.asarray(rec['logits']))
            np.testing.assert_allclose(p0,1-v.prod(1)-(1-v).prod(1),atol=2e-10,rtol=2e-8)
            s=metrics(label,p0)
            assert abs(s['roc_auc']-roc_auc_score(label,p0))<1e-12 and abs(s['ap']-average_precision_score(label,p0))<1e-12
            matrix[name].append(p0)
            measures.append(dict(head=name,seed=seed,lr_start=START,lr_end=END,job=rec['job'],
                         revision=rec['release'],steps=rec['steps'],**s))
            hashes[f.name]=sha(f)
    tabulate('lower-lr.csv',measures)
    contrasts=[]
    for other in ('linear','mlp'):
        ci=paired_ci(label,np.asarray(matrix['qdp']),np.asarray(matrix[other]))
        contrasts.append(dict(first='qdp',second=other,**ci))
    tabulate('lower-lr-differences.csv',contrasts)
    save(OUT/'complete.json',dict(experiment=source,count=len(hashes),files=hashes,
                    tables={p.name:sha(p)for p in TABLES.glob('lower-lr*.csv')}))
    audit=read(TABLES/'audit.json')
    audit['lr_check']=dict(verified=len(hashes),lr=[START,END],staged_after_flat_mlp=True)
    audit['table_hashes']={p.name:sha(p)for p in TABLES.glob('*.csv')}
    save(TABLES/'audit.json',audit)
    log('ROBUSTNESS READY',len(hashes))

if __name__=='__main__':main()

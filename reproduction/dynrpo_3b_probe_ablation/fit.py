"""Offline ablations on one allocated GPU. No policy, optimizer or other job is touched."""
import gc, os, time, random, math
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from data3 import MODEL, ROOT, REV, read, log, sha, save
from features import F, BUCKET
from heads import G, P, Q, H, Probe, check_layout, qwen_components
from measure import DEFAULT, ENSEMBLE, EPOCHS, ORDER, SEEDS, metrics
from reproduction.prefix20_group_joint100.loss import joint_loss

R=ROOT/'results'
DEVICE='cuda'
BUDGET=int(os.environ.get('QDP_LIMIT','1800'))-70

def elapsed():
    return time.time()-int(os.environ['QDP_T0'])

def slots(w):
    # Align the total length to eight for efficient masked SDPA.
    return ((int(w)+G*P+7)//8)*8-G*P

def batches(train,seed,epoch):
    order=list(train)
    random.Random(seed+epoch).shuffle(order)
    off=0
    for j in range(100):
        n=52 if (j+1)%5==0 else 51
        yield order[off:off+n]
        off+=n
    assert off==len(order)==5120

def plan(train,qlens,seed):
    result=[]
    for epoch in range(1,EPOCHS+1):
        groups=list(batches(train,seed,epoch))
        assert len(groups)==100 and sorted(sum(groups,[]))==sorted(train)
        result.append([(torch.tensor(ids,device=DEVICE),slots(max(qlens[i]for i in ids)))for ids in groups])
    return result

def load_layer(layer,rows,digest):
    t=time.monotonic()
    n=len(rows)
    width=slots(max(m['qlen']for m in rows))
    assert n==5632 and width<=Q
    x=torch.zeros((n,width+G*P,H),dtype=torch.bfloat16,device=DEVICE)
    for k,offset in enumerate(range(0,n,BUCKET)):
        path=F/('chunk-%03d'%k)
        info=read(path/'complete.json')
        if info['data_sha']!=digest:raise ValueError('feature schema changed')
        f=load_file(str(path/('L%02d.safetensors'%layer)))['features']
        w=info['packed_width']-G*P
        assert f.shape==(BUCKET,w+G*P,H) and f.dtype==x.dtype
        assert w==max(r['qlen']for r in rows[offset:offset+BUCKET])
        x[offset:offset+BUCKET,:w].copy_(f[:,:w])
        x[offset:offset+BUCKET,width:].copy_(f[:,w:])
    assert torch.isfinite(x.abs().amax()).item()
    log('loaded layer',layer,'in',round(time.monotonic()-t,2),'s',tuple(x.shape))
    return x

def get_batch(i,w,x,q,p,y):
    z=x.index_select(0,i)
    if w+G*P!=z.size(1):
        z=torch.cat((z[:,:w],z[:,-G*P:]),dim=1)
    return z,q.index_select(0,i),p.index_select(0,i),y.index_select(0,i)

def predict(m,i_test,x,q,p,y,qlens):
    m.eval()
    targets=[]; scores=[]; logits=[]
    with torch.inference_mode(),torch.autocast(DEVICE,dtype=torch.bfloat16):
        for start in range(0,512,64):
            ids=i_test[start:start+64]
            w=slots(max(qlens[i]for i in ids))
            z,ql,pl,b=get_batch(torch.tensor(ids,device=DEVICE),w,x,q,p,y)
            h=m(z,ql,pl,w)
            obj=joint_loss(h.double(),b)
            s=obj['mixed_probability']
            prob=torch.sigmoid(h.double())
            direct=1.-prob.prod(1)-(1.-prob).prod(1)
            assert torch.allclose(s,direct,rtol=2.e-8,atol=2.e-10)
            targets.append(obj['mixed_label'])
            scores.append(s)
            logits.append(h)
    return (torch.cat(targets).bool().cpu().numpy(),torch.cat(scores).cpu().numpy(),
            torch.cat(logits).cpu().numpy())

def fit_one(name,layer,seed,schedule,data,components,checks,info):
    x,q,p,y,qlens,i_test=data
    t=time.monotonic()
    torch.manual_seed(seed)
    m=Probe(name,components).to(DEVICE)
    nparams=sum(a.numel()for a in m.parameters())
    if name not in checks:
        idx=schedule[0][0][0][:2]
        w=slots(int(q[idx].max().item()))
        z,ql,pl,_=get_batch(idx,w,x,q,p,y)
        checks[name]=check_layout(m,z,ql,pl,w)
        log('packed vs independent',name,checks[name])
    params=list(m.parameters())
    ema=[a.detach().clone()for a in params]
    opt=torch.optim.Adam(params,lr=3e-5,weight_decay=0.,fused=True)
    updates=0
    history=[]
    for epoch,groups in enumerate(schedule,1):
        m.train()
        sums=torch.zeros(3,dtype=torch.float64,device=DEVICE)
        for idx,w in groups:
            rate=3e-6+.5*(3e-5-3e-6)*(1+math.cos(math.pi*updates/(EPOCHS*100-1)))
            opt.param_groups[0]['lr']=rate
            opt.zero_grad(set_to_none=True)
            z,ql,pl,b=get_batch(idx,w,x,q,p,y)
            with torch.autocast(DEVICE,dtype=torch.bfloat16):
                h=m(z,ql,pl,w)
                objective=joint_loss(h,b,group_weight=1.)
            loss=objective['loss']
            loss.backward()
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema,params,.01)
                sums+=len(idx)*torch.stack([objective[j].detach() for j in ('loss','trajectory_bce','group_bce')])
            updates+=1
        vals=(sums/5120).tolist()
        if not all(math.isfinite(a) for a in vals):raise ValueError('Nonfinite training loss')
        history.append(vals)
        log('epoch',name,'L',layer,'seed',seed,epoch,updates,'loss',round(vals[0],6),
            'run_s',round(time.monotonic()-t,2),'job_s',round(elapsed(),1))
    assert {int(s['step'].item())for s in opt.state.values()}=={updates}=={500}
    assert len(opt.state)==len(params)
    with torch.no_grad():
        for a,b in zip(params,ema):a.copy_(b)
    labels,scores,logits=predict(m,i_test,x,q,p,y,qlens)
    score=metrics(labels,scores)
    log('EVALUATED',name,layer,seed,'AUC',round(score['roc_auc'],6),'AP',round(score['ap'],6))
    return dict(**info,seed=seed,name=name,layer=layer,params=nparams,epochs=EPOCHS,steps=updates,
                train_history=history,layout_check=checks[name],training_s=time.monotonic()-t,
                elapsed_s=elapsed(),stats=score,logits=logits.tolist(),mixed_prob=scores.tolist())

def main():
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32=False
    R.mkdir(exist_ok=True)
    meta=read(F/'schema.json')
    digest=sha(F/'schema.json')
    assert read(F/'ready.json')['source']==digest and meta['revision']==REV
    rows=meta['rows']
    qlens=[r['qlen'] for r in rows]
    i_train=sorted((j for j,r in enumerate(rows)if r['split']=='train'),key=lambda j:rows[j]['qid'])
    i_test=sorted((j for j,r in enumerate(rows)if r['split']=='diagnostic'),key=lambda j:rows[j]['qid'])
    assert len(i_train)==5120 and len(i_test)==512 and set(i_train).isdisjoint(i_test)
    q=torch.tensor(qlens,device=DEVICE)
    p=torch.tensor([r['plen']for r in rows],device=DEVICE)
    y=torch.tensor([r['y'] for r in rows],dtype=torch.float32,device=DEVICE)
    assert q.max()<=Q and p.min()>=0 and p.max()<=P and p.shape==y.shape==(5632,G)
    cfg=dict(revision=REV,feature_sha=digest,seeds=list(SEEDS),epoch=EPOCHS,steps=500,
             trained_questions=5120,heldout_questions=512,ema=.99,adam='cosine 3e-5 to 3e-6',
             mixed_event_bce_weight=1.,actor_updates=0,ensemble=list(ENSEMBLE),readout=DEFAULT,
             test_index=i_test,train_index=i_train,code={s:sha(Path(__file__).parent/s)
                 for s in ['heads.py','fit.py','measure.py']})
    if (R/'experiment.json').exists():
        assert cfg==read(R/'experiment.json'),'different training configuration'
    else:save(R/'experiment.json',cfg)
    key=sha(R/'experiment.json')
    info=dict(experiment=key,job=os.environ['SLURM_JOB_ID'],device=torch.cuda.get_device_name(),
              release=os.environ['QDP_SRC'].split('/')[-1])
    trials={layer:[(kind,seed,R/('%s-L%02d-%d.json'%(kind,layer,seed)))
                  for seed in SEEDS for kind in (('linear','mlp','qdp') if layer==DEFAULT else ('qdp',))]
            for layer in ORDER}
    def pending(layer):
        todo=[]
        for kind,seed,path in trials[layer]:
            if path.exists():
                obj=read(path)
                assert(obj['name'],obj['layer'],obj['seed'],obj['experiment'],obj['steps'])==(kind,layer,seed,key,500)
                assert len(obj['mixed_prob'])==512
            else:todo.append((kind,seed,path))
        return todo
    num=sum(len(qs) for qs in trials.values())
    remaining=sum(len(pending(i))for i in ORDER)
    assert num==114
    log('offline fit',info,'remaining',remaining,'/',num)
    components=qwen_components(MODEL) if remaining else None
    plans={seed:plan(i_train,qlens,seed)for seed in SEEDS}
    check={}
    prediction={'linear':40,'mlp':50,'qdp':75}
    for layer in ORDER:
        todo=pending(layer)
        if not todo:continue
        if elapsed()+prediction[todo[0][0]]+20>BUDGET:
            log('time boundary, resume fit',remaining);return
        x=load_layer(layer,rows,digest)
        for name,seed,path in todo:
            if elapsed()+prediction[name]>BUDGET:
                log('time boundary, resume fit',remaining);return
            obj=fit_one(name,layer,seed,plans[seed],(x,q,p,y,qlens,i_test),components,check,info)
            prediction[name]=max(15,math.ceil(obj['training_s']*1.3))
            save(path,obj)
            remaining-=1
            log('verified prediction outputs',num-remaining,'/',num,'peak GiB',round(torch.cuda.max_memory_allocated()/2**30,2))
        del x
        gc.collect()
    assert remaining==0
    save(R/'complete.json',dict(experiment=key,count=num,files={path.name:sha(path)
         for trial in trials.values()for _,_,path in trial},actor_updates=0))
    log('FIT READY',num)

if __name__=='__main__':main()

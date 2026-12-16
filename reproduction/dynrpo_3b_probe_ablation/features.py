"""One frozen forward per observed G5 prefix. Save post-block states, never answer tokens."""
import os, time, gc, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
from data3 import D,ROOT,MODEL,REV,log,read,save,sha
from safetensors.torch import save_file

LAYERS=36
F=ROOT/'features'
G=5
P=5
H=2048
BUCKET=128

def dataset():
    train=read(D/'prepared.json'); test=read(D/'fixed-ready.json')
    assert train['revision']==test['actor']==REV
    rows=[]
    for spec,split in [(train['sources'],'train'),(test['files'],'diagnostic')]:
        for file,expected in sorted(spec.items()):
            if file=='diagnostic-prompts.json':continue
            if sha(D/file)!=expected:raise ValueError(file)
            for g in read(D/file)['rows']:
                assert len(g['prefixes'])==len(g['y'])==5 and set(g['y'])<={0,1}
                assert 0<len(g['prompt'])<=273 and all(0<=len(p)<=5 for p in g['prefixes'])
                rows.append(dict(qid=g['qid'],split=split,y=g['y'],prompt=g['prompt'],prefixes=g['prefixes']))
    assert len(rows)==5632 and len(set(x['qid'] for x in rows))==5632
    assert sum(r['split']=='train' for r in rows)==5120
    rows.sort(key=lambda x:len(x['prompt']))
    return rows

def make_tokens(rows,pad):
    n=len(rows)
    qlen=torch.tensor([len(r['prompt']) for r in rows])
    plen=torch.tensor([[len(p) for p in r['prefixes']]for r in rows])
    width=qlen.max().item()
    ids=torch.full((n*G,width+P),pad,dtype=torch.long)
    for i,r in enumerate(rows):
        for j,pr in enumerate(r['prefixes']):
            seq=r['prompt']+pr
            ids[G*i+j,:len(seq)]=torch.tensor(seq)
    lengths=(qlen[:,None]+plen).flatten()
    valid=torch.arange(width+P)[None,:]<lengths[:,None]
    return ids.cuda(),valid.long().cuda(),qlen.cuda(),plen.cuda(),width

def write_part(k,cpu,digest):
    b=F/('chunk-%03d'%k)
    b.mkdir(exist_ok=True)
    for i,x in enumerate(cpu):
        tmp=b/('L%02d.tmp'%i)
        save_file({'features':x},str(tmp))
        tmp.replace(b/('L%02d.safetensors'%i))
    save(b/'complete.json',dict(rows=cpu.shape[1],layers=36,packed_width=cpu.shape[2],data_sha=digest))
    log('stored chunk',k+1,'rows',(k+1)*BUCKET,'cumulative_layers',LAYERS)

@torch.inference_mode()
def run():
    from transformers import Qwen2Model
    assert torch.cuda.device_count()==1
    F.mkdir(exist_ok=True)
    rows=dataset()
    labels=[dict(qid=r['qid'],split=r['split'],y=r['y'],qlen=len(r['prompt']),plen=[len(p)for p in r['prefixes']]) for r in rows]
    meta=dict(revision=REV,training=5120,diagnostic=512,group=5,prefix=5,hidden=H,layers=LAYERS,
              after_block=True,pre_final_norm=True,chunk=BUCKET,rows=labels,
              data_sha=[sha(D/'prepared.json'),sha(D/'fixed-ready.json')])
    save(F/'schema.json',meta)
    digest=sha(F/'schema.json')
    log('post-block features',digest,'prefix<5',sum(l<5 for m in labels for l in m['plen']))
    model=Qwen2Model.from_pretrained(str(MODEL),local_files_only=True,torch_dtype=torch.bfloat16,
                       attn_implementation="flash_attention_2",low_cpu_mem_usage=True).cuda().eval()
    model.requires_grad_(False)
    assert len(model.layers)==LAYERS and model.config.hidden_size==H
    chunk_out=None
    def capture(i):
        def save_states(mod,inp,out):
            # The prompt states are shared across G=5 by causal attention.
            h=out[0].view(n,G,w+P,H)
            x=h[:,0,:w].masked_fill(~qm[:,:,None],0.)
            z=h.gather(2,idx).masked_fill(~pm[:,:,:,None],0.)
            if i in (0,27,35):
                delta=(h[:,0,:w] - h[:,-1,:w]).masked_fill(~qm[:,:,None],0.).abs().amax()
                deltas.append(delta)
            chunk_out[i,:,:w].copy_(x)
            chunk_out[i,:,w:].copy_(z.flatten(1,2))
        return save_states
    handles=[layer.register_forward_hook(capture(i))for i,layer in enumerate(model.layers)]
    total=0
    future=None
    with ThreadPoolExecutor(max_workers=1) as pool:
        for k,start in enumerate(range(0,len(rows),BUCKET)):
            part=F/('chunk-%03d'%k)
            done=part/'complete.json'
            if done.is_file():
                assert read(done)['data_sha']==digest and len(list(part.glob('L*.safetensors')))==36
                total+=read(done)['rows'];continue
            segment=rows[start:start+BUCKET]
            n=len(segment)
            ids,mask,q,p,w=make_tokens(segment,model.config.pad_token_id or 151643)
            qm=torch.arange(w,device='cuda')[None,:]<q[:,None]
            a=torch.arange(P,device='cuda')
            pm=a[None,None,:]<p[:,:,None]
            idx=(q[:,None,None]+a[None,None,:]).unsqueeze(-1).expand(n,G,P,H)
            chunk_out=torch.empty((LAYERS,n,w+G*P,H),device='cuda',dtype=torch.bfloat16)
            deltas=[]
            model(input_ids=ids,attention_mask=mask,use_cache=False,output_hidden_states=False)
            assert torch.isfinite(chunk_out.abs().amax()).item()
            maxdiff=torch.stack(deltas).max().item()
            if maxdiff>0.02: raise ValueError(('causal prompt identity', k, maxdiff))
            if future is not None:future.result()
            future=pool.submit(write_part,k,chunk_out.cpu(),digest)
            total+=n
            log('forward',total,'width',w,'max_shared_error',maxdiff,'peak_GiB',round(torch.cuda.max_memory_allocated()/2**30,2))
            del chunk_out
            if time.time()-int(os.environ['QDP_T0'])>int(os.environ.get('QDP_LIMIT','1800'))-120 and total<len(rows):
                future.result()
                log('time boundary, resume features');return
        if future is not None:future.result()
    for h in handles:h.remove()
    assert total==len(rows)
    paths=list(F.glob('chunk-*/L*.safetensors'))
    assert len(paths)==LAYERS*len(rows)//BUCKET
    save(F/'ready.json',dict(rows=total,layers=36,source=digest,storage_bytes=sum(p.stat().st_size for p in paths),
        actor_frozen=True,actor_updates=0,device=torch.cuda.get_device_name(),job=os.environ['SLURM_JOB_ID']))
    log('FEATURES READY',read(F/'ready.json'))

if __name__=='__main__':run()

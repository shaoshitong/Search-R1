"""Frozen 3B, generation-only on the original diagnostic IDs. No RL or probe ranking."""
import os, time, json, mmap, tarfile, struct, random
from pathlib import Path
import numpy as np
import torch
from data3 import ASSETS, MODEL, D, ROOT, SRC, REV, log, read, sha, save
from reproduction.common8.context_budget import final_stage, observation_room, observation_tokens, protocol
from reproduction.common8.behavior_trace import raw_prefix_to_first_closing_tag
from reproduction.prefix20_online.rollout import strict_label
from search_r1.llm_agent.generation import LLMGenerationManager, GenerationConfig

class Corpus:
    """FlatIP, all 21,015,324 documents. Keep the original tar, index its JSONL by byte offset."""
    def __init__(self):
        from transformers import AutoTokenizer, AutoModel
        base=ASSETS/'bundle/retrieval'
        cp=base/'wiki/wiki-18.jsonl'
        with tarfile.open(str(cp), 'r:') as arc:
            mem,=[m for m in arc if m.name.endswith('.jsonl')]
            assert mem.size==14393573105
            start,end=mem.offset_data,mem.offset_data+mem.size
        self.fp=cp.open('rb')
        self.mm=mmap.mmap(self.fp.fileno(),0,access=mmap.ACCESS_READ)
        off=D/'doc-offsets.npy'
        if not off.exists():
            log('cataloging corpus')
            pieces=[np.array([start],dtype=np.int64)]
            for a in range(start,end,64<<20):
                vals=np.frombuffer(self.mm,dtype='u1',offset=a,count=min(64<<20,end-a))
                pieces.append(a+1+np.flatnonzero(vals==10))
            offsets=np.concatenate(pieces)
            if offsets[-1]!=end:offsets=np.append(offsets,end)
            assert len(offsets)==21015325
            np.save(D/'doc-offsets.tmp.npy',offsets)
            (D/'doc-offsets.tmp.npy').replace(off)
        self.offsets=np.load(off,mmap_mode='r')
        idx=base/'wiki/e5_Flat.index'
        with idx.open('rb')as f:
            h=f.read(45)
            assert h[:4]==b'IxFI' and struct.unpack('<iQ',h[4:16])==(768,21015324)
            assert idx.stat().st_size==45+21015324*768*4
            # Same exhaustive inner product over FP16 vectors as the sharded retriever.
            self.x=torch.empty((21015324,768),dtype=torch.float16,device='cuda')
            for i in range(0,len(self.x),262144):
                y=np.fromfile(f,dtype='<f4',count=min(len(self.x)-i,262144)*768).reshape(-1,768)
                self.x[i:i+len(y)].copy_(torch.from_numpy(y).to('cuda').half())
                if i%4194304==0:log('index',i+len(y))
        self.tk=AutoTokenizer.from_pretrained(str(base/'e5-base-v2'),local_files_only=True)
        self.m=AutoModel.from_pretrained(str(base/'e5-base-v2'),local_files_only=True).half().cuda().eval()
        self.manager=None
        self.n=0

    @torch.inference_mode()
    def queries(self,qs):
        if not qs:return []
        res=[]
        for k in range(0,len(qs),256):
            batch=qs[k:k+256]
            t=self.tk(['query: '+q for q in batch],padding=True,truncation=True,max_length=256,return_tensors='pt').to('cuda')
            h=self.m(**t).last_hidden_state
            mask=t.attention_mask.unsqueeze(-1)
            v=torch.nn.functional.normalize(h.masked_fill(~mask.bool(),0).sum(1)/mask.sum(1),dim=-1).half()
            assert torch.isfinite(v).all()
            vals=[];ids=[]
            for lo in range(0,len(self.x),131072):
                score=v @ self.x[lo:lo+131072].T
                s,ix=score.topk(3,dim=-1)
                vals.append(s);ids.append(ix+lo)
            order=torch.cat(vals,dim=1).topk(3,dim=-1).indices
            top=torch.cat(ids,dim=1).gather(1,order).cpu().tolist()
            for row in top:
                passages=[{'document':json.loads(self.mm[self.offsets[u]:self.offsets[u+1]])}for u in row]
                res.append(self.manager._passages2string(passages))
            self.n+=len(top)
        return res

def sample():
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    cfg=read(D/'prepared.json')
    assert cfg['revision']==REV and cfg['sources']['diagnostic-prompts.json']==sha(D/'diagnostic-prompts.json')
    test=read(D/'diagnostic-prompts.json')
    assert len(test)==512
    if (D/'fixed-ready.json').is_file():return
    tk=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    gen=GenerationConfig(4,2048,4096,500,500,1,topk=3)
    budget=protocol(gen)
    manager=LLMGenerationManager(tk,None,gen,is_validation=False)
    stops=read(MODEL/'generation_config.json')['eos_token_id']
    assert set(stops)=={151643,151645}
    log('vLLM startup',torch.cuda.get_device_name(),torch.cuda.mem_get_info())
    llm=LLM(model=str(MODEL),tokenizer=str(MODEL),dtype='bfloat16',tensor_parallel_size=1,
            max_model_len=4096,gpu_memory_utilization=.33,seed=1729,swap_space=0,
            enforce_eager=True,disable_async_output_proc=True,disable_log_stats=True,
            max_num_seqs=256,max_num_batched_tokens=8192,enable_chunked_prefill=True)
    log('model loaded',torch.cuda.mem_get_info())
    corpus=Corpus()
    corpus.manager=manager
    manager.batch_search=corpus.queries
    log('E5 FlatIP ready',torch.cuda.mem_get_info())
    def first(raw):
        return raw_prefix_to_first_closing_tag(raw,lambda x:tk.decode(x,skip_special_tokens=False,clean_up_tokenization_spaces=False),
            eos_token_id=tk.eos_token_id,pad_token_id=tk.pad_token_id,special_token_ids=sorted(tk.all_special_ids),
            executor_decode=lambda x:tk.decode(x,skip_special_tokens=True,clean_up_tokenization_spaces=False),effective_stop_token_ids=stops)
    for start in range(0,len(test),64):
        dst=D/('fixed-%03d.json'%start)
        if dst.exists():
            assert [x['qid'] for x in read(dst)['rows']]==[q['qid'] for q in test[start:start+64]]
            continue
        if time.time()-int(os.environ['QDP_T0'])>int(os.environ.get('QDP_LIMIT','1800'))-140:
            log('time boundary, resume fixed');return
        part=test[start:start+64]
        allrows=[dict(row=q,ids=[],mask=[],first=None,turns=[],sid=start*5+idx*5+j) for idx,q in enumerate(part) for j in range(5)]
        active=allrows
        for turn in range(5):
            if not active:break
            pending=active
            active=[]
            for final in (False,True):
                rows=[r for r in pending if final_stage(len(r['row']['prompt'])+len(r['ids']),turn,4,budget)==final]
                if not rows:continue
                reqs=[r['row']['prompt']+r['ids'] for r in rows]
                assert all(len(x)+500<=4096 for x in reqs)
                pars=[SamplingParams(n=1,temperature=1.,top_p=1.,top_k=-1,repetition_penalty=1.,max_tokens=500,
                       stop_token_ids=stops,ignore_eos=False,detokenize=False,seed=57201+10*r['sid']+turn) for r in rows]
                outputs=llm.generate(prompt_token_ids=reqs,sampling_params=pars,use_tqdm=False)
                assert len(outputs)==len(reqs)
                cuts=[first(list(o.outputs[0].token_ids)) for o in outputs]
                obs,done,good,search=manager.execute_predictions([x['execution_text'] for x in cuts],tk.pad_token,[True]*len(cuts),do_search=not final)
                for i,r in enumerate(rows):
                    kept=cuts[i]['kept_token_ids']
                    if turn==0:r['first']=kept[:5]
                    room=observation_room(len(reqs[i]),len(kept),budget)
                    env=[] if final else observation_tokens(tk,obs[i],min(room,500))[0]
                    r['ids'].extend(kept+env)
                    r['mask'].extend([1]*len(kept)+[0]*len(env))
                    r['turns'].append([len(kept),len(env),int(search[i] and not final)])
                    if not(final or done[i]):active.append(r)
            log('fixed',start,'turn',turn,'active',len(active),'retrievals',corpus.n)
        assert not active
        results=[]
        for i,q in enumerate(part):
            group=allrows[5*i:5*i+5]
            labels=[strict_label(tk,r['ids'],r['mask'],dict(target=q['gold'])) for r in group]
            results.append(dict(qid=q['qid'],prompt=q['prompt'],prefixes=[r['first'] for r in group],y=labels,
                        raw=[{k:r[k] for k in ('ids','mask','turns','sid')}for r in group]))
        save(dst,dict(rows=results,actor=REV))
        log('diagnostic saved',start+len(part),'mixed',sum(0<sum(x['y'])<5 for x in results))
    paths=sorted(D.glob('fixed-???.json'))
    groups=[g for p in paths for g in read(p)['rows']]
    assert [g['qid']for g in groups]==[x['qid']for x in test]
    mixed=sum(0<sum(g['y'])<5 for g in groups)
    assert 0<mixed<512
    save(D/'fixed-ready.json',dict(questions=512,trajectories=2560,mixed=mixed,actor=REV,files={p.name:sha(p)for p in paths},sampling_seed=57201))
    log('FIXED READY',mixed)
if __name__=='__main__':sample()

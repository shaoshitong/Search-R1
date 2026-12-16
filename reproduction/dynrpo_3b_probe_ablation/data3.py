"""Replay original 3B teacher G5 on HPC3 and resolve the disjoint fixed diagnostic."""
import os, time, json, hashlib, gzip, collections, gc
from pathlib import Path

ROOT = Path(os.environ["QDP_OUT"])
BASE = Path('/data/user/jxu957/experiments')
ASSETS = BASE/'topd-20261008'
MODEL = ASSETS/'runtime/assets/qwen2.5-3b-instruct-aa8e725'
TEACHER = BASE/'qprobe-teacher-warmup200-sigma3-20261015'
SRC = TEACHER/'teacher-warmup-cache'
TASK = BASE/'dynrpo-prefix5-thread5-20261017'
FIXED = TASK/'reference-assets/fixed512-identities.json'
REV = 'aa8e72537993ba99e69dfaafa59ed015b17504d1'
MANIFEST = '0b002b0038d58d0ce07c073e41a8be785ce47eb4f15a1ee883fe19cc86dbcf24'
D = ROOT/'data'
D.mkdir(exist_ok=True)

def log(*a):
    print(time.strftime('%F %T'), *a, flush=True)

def read(path):
    return json.loads(path.read_bytes())

def save(path, obj):
    tmp = path.with_name('.'+path.name+'.tmp')
    with tmp.open('wt') as f:
        json.dump(obj, f, separators=(',',':'), ensure_ascii=False, allow_nan=False)
    tmp.replace(path)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20), b''):h.update(b)
    return h.hexdigest()

def checked(p, expected):
    if sha(p)!=expected:raise ValueError('source hash mismatch '+str(p))
    return read(p)

def records():
    import pyarrow.parquet as pq
    from search_g1.qprobe_features import original_question_and_id,question_text_sha
    from search_g1.mixed_selection import question_identity
    from reproduction.prefix20_online.rollout import prompt_tokens
    from transformers import AutoTokenizer
    c=read(SRC/'complete.json')
    t=checked(SRC/'identity.json',c['identity_sha256'])
    assert t['model_revision']==REV and t['data_manifest_sha256']==MANIFEST
    assert (c['questions'],c['trajectories'])==(5120,25600)
    assert sha(TEACHER/'data/manifest.json')==MANIFEST
    path=TEACHER/'data/train.parquet'
    assert sha(path)==t['train_parquet_sha256']
    test=read(FIXED)['records']
    spec={r['qid']:r for r in t['questions']+test}
    assert len(spec)==5632 and len(test)==512
    tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,trust_remote_code=False)
    index={}
    for chunk in pq.ParquetFile(path).iter_batches(batch_size=4096):
        for row in chunk.to_pylist():
            q,qid=original_question_and_id(row)
            if qid not in spec:continue
            assert question_text_sha(q)==spec[qid]['question_hash'] and qid not in index
            ids=prompt_tokens(tok,row['prompt'])
            assert 0<len(ids)<=273
            index[qid]=dict(qid=qid,key=question_identity(q),prompt=ids,gold=row['reward_model']['ground_truth']['target'])
    train=[index[q['qid']] for q in t['questions']]
    test=[index[q['qid']] for q in test]
    assert set(r['key']for r in train).isdisjoint(r['key']for r in test)
    assert len(set(tuple(r['prompt'])for r in train)&set(tuple(r['prompt'])for r in test))==0
    log('verified train,holdout',len(train),len(test),'unique text',len(set(r['key'] for r in train)),len(set(r['key'] for r in test)),'max_q',max(len(x['prompt']) for x in train+test))
    return t,c,train,test

def prepare():
    from reproduction.prefix_only_correctness_ab.features import load_verified_raw,retained_segments
    t,c,train,test=records()
    assert len(t['model_files_sha256'])>=6
    for name,expect in t['model_files_sha256'].items():
        if sha(MODEL/name)!=expect:raise ValueError('wrong model '+name)
    log('frozen actor verified',REV)
    save(D/'diagnostic-prompts.json',test)
    seen=set()
    for i,item in enumerate(c['chunks']):
        path=D/('warmup-%02d.json'%i)
        b=checked(SRC/item['relative_path'],item['sha256'])
        groups=b['groups']
        assert len(groups)==512 and b['index']==i
        r=b['raw_rollout']
        assert b['contracts']['strict_scoring_contract']['target']=='strict_terminal_em'
        if path.exists() and read(path)['raw_sha256']==r['sha256']:
            rows=read(path)['rows']
        else:
            raw=load_verified_raw(dict(raw_path=str(SRC/r['relative_path']),raw_sha256=r['sha256'],raw_bytes=r['bytes']))
            batch=raw['output'].non_tensor_batch
            seq=[tid for g in groups for tid in g['trajectory_ids']]
            assert seq==list(raw['identity']['trajectory_ids'])==list(batch['behavior_trajectory_id'])
            assert raw['question_bindings']==[dict(qid=g['qid'],question_hash=g['question_hash']) for g in groups]
            rows=[]
            for a,g in enumerate(groups):
                question=train[i*512+a]
                assert g['qid']==question['qid'] and g['source_outer']==0
                labels=g['strict_em']
                assert len(labels)==5 and sum(labels)==g['correct_count'] and set(labels)<={0,1}
                prefixes=[]
                for j,tid in enumerate(g['trajectory_ids']):
                    turns=batch['behavior_turns'][a*5+j]
                    segments,toks,pos=retained_segments(turns,tid,5)
                    assert list(turns[0]['actual_request_token_ids'])==question['prompt']
                    assert len(segments)<=1 and (not segments or segments[0]['turn_index']==0)
                    prefixes.append(toks)
                rows.append(dict(qid=g['qid'],prompt=question['prompt'],prefixes=prefixes,y=labels))
            save(path,dict(rows=rows,raw_sha256=r['sha256']))
            del raw,batch
            gc.collect()
        assert len(rows)==512 and [x['qid'] for x in rows]==[r['qid']for r in train[i*512:i*512+512]]
        for g in groups:
            assert len(set(g['trajectory_ids']))==5 and seen.isdisjoint(g['trajectory_ids'])
            seen.update(g['trajectory_ids'])
        log('checked teacher chunk',i,'trajectories',len(seen),'mixed',sum(0<sum(g['y'])<5 for g in rows))
    assert len(seen)==25600
    save(D/'prepared.json',dict(revision=REV,manifest=MANIFEST,teacher_identity=c['identity_sha256'],train=5120,heldout=512,
          teacher_complete=sha(SRC/'complete.json'),fixed_identity=sha(FIXED),train_prompt_qid_text_overlap=0,
          sources={p.name:sha(p) for p in sorted(D.glob('warmup-*.json'))+[D/'diagnostic-prompts.json']}))
    log('PREPARED')

if __name__=='__main__': prepare()

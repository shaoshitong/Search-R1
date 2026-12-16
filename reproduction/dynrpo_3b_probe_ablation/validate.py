"""Small, synthetic unit checks. Never counted as study data."""
import itertools
import numpy as np
import torch
import heads
from heads import Probe, mask_info, check_layout
from measure import metrics

def geometry():
    w=11
    q=torch.tensor([8,9])
    p=torch.tensor([[1,1,0,4,5],[5,2,3,4,2]])
    v,position,att=mask_info(q,p,w,torch.float32)
    for b in range(2):
        qn=int(q[b])
        for i in range(w+25):
            if i<w:
                assert v[b,i].item()==(i<qn)
                assert position[b,i]==i
                want=list(range(min(i+1,qn)))
            else:
                g,r=divmod(i-w,5)
                assert v[b,i].item()==(r<p[b,g].item())
                assert position[b,i]==qn+r
                want=list(range(qn))+list(range(w+g*5,w+g*5+min(r+1,p[b,g].item())))
            assert (att[b,0,i]==0).nonzero().flatten().tolist()==want
    print('isolated branches and real RoPE positions OK')

def tiny():
    from transformers import Qwen2Config
    from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer,Qwen2RotaryEmbedding
    heads.Q=17
    heads.H=32
    torch.manual_seed(42)
    torch.set_num_threads(1)
    cfg=Qwen2Config(hidden_size=32,num_attention_heads=4,num_key_value_heads=2,
                    intermediate_size=48,attention_dropout=0.,max_position_embeddings=512)
    cfg._attn_implementation='sdpa'
    native=(Qwen2DecoderLayer(cfg,layer_idx=0),Qwen2RotaryEmbedding(config=cfg))
    w=15
    q=torch.tensor([14,7])
    p=torch.tensor([[4,0,2,4,5],[5,5,5,5,5]])
    v,pos,att=mask_info(q,p,w,torch.float32)
    x=torch.randn(2,w+25,32)*v.unsqueeze(-1)
    for name in ('linear','mlp','qdp'):
        m=Probe(name,native)
        stats=check_layout(m,x,q,p,w)
        z=m(x,q,p,w)
        z.square().sum().backward()
        grad=[a.grad.detach().clone()for a in m.parameters()]
        m.zero_grad(set_to_none=True)
        m.unpacked(x,q,p,w).square().sum().backward()
        for a,b in zip(grad,m.parameters()):
            torch.testing.assert_close(a,b.grad,atol=1e-5,rtol=1e-4)
        print(name,stats,'gradients match')

def scores():
    from sklearn.metrics import roc_auc_score,average_precision_score
    from fit import batches
    r=np.random.default_rng(1731)
    for seed in (1729,2718,3141):
        for epoch in (1,2,3,4,5):
            order=list(batches(range(5120),seed,epoch))
            assert len(order)==100 and sorted(sum(order,[]))==list(range(5120))
    for k in (1,2,5,20,5000):
        y=r.integers(0,2,512)
        pred=r.integers(0,k,512)/k
        metric=metrics(y,pred)
        assert abs(roc_auc_score(y,pred)-metric['roc_auc'])<1.e-12
        assert abs(average_precision_score(y,pred)-metric['ap'])<1.e-12
    print('exact question coverage and tie-aware scores OK')

if __name__=='__main__':
    geometry()
    tiny()
    scores()

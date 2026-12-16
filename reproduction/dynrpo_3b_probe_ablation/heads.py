"""Rank complete groups. The five branches share a prompt, not one another's prefixes."""
import json
import torch
from torch import nn
from torch.nn import functional as F

P, G, Q, H = 5, 5, 273, 2048

def mask_info(qlen, plen, width, dtype, group=G):
    # Layout [right-padded prompt | 5 slots for each of the group members].
    dev=qlen.device
    n=width+group*P
    t=torch.arange(n,device=dev)
    suffix=(t-width).clamp_min(0)
    branch=suffix//P
    offsets=suffix%P
    positions=torch.where(t[None,:]<width,t[None,:],qlen[:,None]+offsets[None,:])
    valid=torch.where(t[None,:]<width,t[None,:]<qlen[:,None],
                      offsets[None,:]<plen.index_select(1,branch))
    # Row is a query, column is a key. The prompt has no access to any response.
    causal=t[:,None]>=t[None,:]
    same=(t[None,:]<width)|(branch[:,None]==branch[None,:])
    vis=(causal & same)[None,:,:] & valid[:,None,:]
    bias=torch.zeros(vis.shape,device=dev,dtype=dtype).masked_fill_(~vis,torch.finfo(dtype).min)
    return valid, positions, bias.unsqueeze(1)

def qwen_components(model_dir):
    from transformers import Qwen2Config
    from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RotaryEmbedding
    from safetensors import safe_open
    cfg=Qwen2Config.from_pretrained(str(model_dir),local_files_only=True)
    assert (cfg.hidden_size,cfg.num_hidden_layers,cfg.num_attention_heads,
            cfg.num_key_value_heads,cfg.intermediate_size,cfg.attention_dropout)==(2048,36,16,2,11008,0.)
    # SDPA supports the custom isolation mask. All trainable weights match the native block.
    cfg._attn_implementation='sdpa'
    block=Qwen2DecoderLayer(cfg, layer_idx=35).float()
    rotary=Qwen2RotaryEmbedding(config=cfg).float()
    prefix='model.layers.35.'
    paths=json.loads((model_dir/'model.safetensors.index.json').read_text())['weight_map']
    paths={k:p for k,p in paths.items() if k.startswith(prefix)}
    weights={}
    for p in sorted(set(paths.values())):
        with safe_open(str(model_dir/p),framework='pt',device='cpu') as s:
            for k,v in paths.items():
                if v==p:weights[k[len(prefix):]]=s.get_tensor(k).float()
    block.load_state_dict(weights,strict=True)
    assert len(weights)==12 and all(torch.equal(w,weights[k])for k,w in block.state_dict().items())
    return block,rotary

class Probe(nn.Module):
    def __init__(self,name,components=None):
        import copy
        super().__init__()
        self.name=name
        assert name in ('qdp','linear','mlp')
        if name=='qdp':
            self.block,self.rotary=copy.deepcopy(components)
        # Identical position-specific input, with padding masked to zero. The MLP width
        # of 128 matches the QDP parameter count to within 10%.
        self.output=nn.Linear((Q+P)*H,128 if name=='mlp' else 1)
        if name=='mlp':self.finish=nn.Linear(128,1)

    def encode(self,x,q,p,w,group=G):
        if self.name!='qdp':return x
        valid,pos,bias=mask_info(q,p,w,x.dtype,group)
        h=self.block(x,attention_mask=bias,position_ids=pos,
                     position_embeddings=self.rotary(x,pos),use_cache=False,output_attentions=False)[0]
        return h.masked_fill(~valid.unsqueeze(-1),0.)

    def forward(self,x,q,p,w):
        h=self.encode(x,q,p,w)
        # Algebraically the same readout as flatten([right_padded_q, prefix]).
        # Missing Q slots are zeros, and the bias is applied exactly once.
        weight=self.output.weight
        a=F.linear(h[:,:w].flatten(1),weight[:,:w*H],self.output.bias)
        b=F.linear(h[:,w:].reshape(len(x),G,P*H),weight[:,Q*H:])
        out=a[:,None]+b
        if self.name=='mlp':out=self.finish(F.gelu(out))
        return out.squeeze(-1).float()

    def unpacked(self,x,q,p,w):
        # Reference computation: each prompt repeated five times, no shared states.
        a=x[:,:w].repeat_interleave(G,dim=0)
        b=x[:,w:].reshape(-1,P,H)
        h=self.encode(torch.cat((a,b),dim=1),q.repeat_interleave(G),p.reshape(-1,1),w,1)
        z=F.pad(h[:,:w],(0,0,0,Q-w))
        out=self.output(torch.cat((z,h[:,w:]),dim=1).flatten(1))
        if self.name=='mlp':out=self.finish(F.gelu(out))
        return out.view(-1,G).float()

@torch.no_grad()
def check_layout(model,x,q,p,w):
    # Independent, full-precision test before fitting on the training split only.
    x=x.float()
    original=model(x,q,p,w)
    reference=model.unpacked(x,q,p,w)
    maxerr=(original-reference).abs().max().item()
    if not torch.allclose(original,reference,atol=2e-4,rtol=2e-4):
        raise ValueError(('packed vs independent', model.name,maxerr))
    corrupted=x.clone()
    corrupted[:,w+P:]=0.
    untouched=model(corrupted,q,p,w)[:,0]
    leakage=(original[:,0]-untouched).abs().max().item()
    assert leakage<2e-5
    return dict(max_error=maxerr,max_other_branch_influence=leakage)

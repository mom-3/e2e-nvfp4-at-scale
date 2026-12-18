import os,json,torch,functools,time
import torch.nn.functional as F
from unittest.mock import patch
from batch_invariant_ops.batch_invariant_ops import mm_batch_invariant
sdpa=F.scaled_dot_product_attention
stats={}
def add(k,v=1):stats[k]=stats.get(k,0)+v
def attention(q,k,v,attn_mask=None,dropout_p=0.,is_causal=False,**kw):
    m=attn_mask
    if m is None:
        assert is_causal or q.size(-2)==1
        row=torch.arange(q.size(2),device=q.device)+k.size(2)-q.size(2)
        col=torch.arange(k.size(2),device=q.device)
        m=torch.zeros((q.size(2),k.size(2)),device=q.device,dtype=q.dtype).masked_fill_(col[None,:]>row[:,None],torch.finfo(q.dtype).min)[None,None]
        add('made_mask')
    else:assert not is_causal
    # Cyclically permute K/V and corresponding mask columns, moving left padding
    # after all real keys so the same logical key always occupies the same tile.
    # The last query row sees all valid keys in this decoder-only mask.
    b,h,n,d=k.shape
    if m.size(0)==b and b:
        assert m.dtype!=torch.bool and m.size(1)==1
        left=(m[:,0,-1,:]==0).int().argmax(dim=-1)
        idx=(torch.arange(n,device=k.device)[None,:]+left[:,None])%n
        ij=idx[:,None,:,None].expand_as(k)
        k=k.gather(2,ij)
        v=v.gather(2,ij)
        m=m.gather(-1,idx[:,None,None,:].expand_as(m))
    return sdpa(q,k,v,attn_mask=m,dropout_p=dropout_p,is_causal=False,**kw)
def aligned(fn):
    @functools.wraps(fn)
    def wrapped(*args,**kwargs):
        lib=torch.library.Library('aten','IMPL')
        lib.impl('aten::mm',mm_batch_invariant,'CUDA')
        try:
            with patch.object(F,'scaled_dot_product_attention',attention):
                return fn(*args,**kwargs)
        finally:
            lib._destroy()
    return wrapped
@torch.no_grad()
def compare(x,lp,mb):
    valid=mb['response_mask'].bool()
    old=mb['old_log_probs'][valid].contiguous()
    q=mb['rollout_vocab_log_probs'][valid].contiguous()
    p=lp[valid].contiguous()
    labels=mb['responses'][valid].unsqueeze(-1)
    chosen=p.gather(-1,labels).squeeze(-1)
    original=(x.gather(-1,mb['responses'].unsqueeze(-1)).squeeze(-1)-torch.logsumexp(x,-1))[valid]
    assert torch.equal(q.gather(-1,labels).squeeze(-1),old)
    assert torch.isfinite(p).all() and torch.isfinite(q).all()
    if not os.path.exists(os.path.join(os.environ['RUN_DIR'],'probe.jsonl')) or 'first_hash' in stats:
        import hashlib
        digest=hashlib.sha256(stats.get('first_hash','').encode())
        for tensor in (mb['input_ids'],mb['responses'],valid,mb['advantages'],q):
            digest.update(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        stats['first_hash']=digest.hexdigest()
    add('microbatches')
    add('tokens',len(p))
    add('vocab_values',p.numel())
    add('old_formula_diff',(original.view(torch.int32)!=old.view(torch.int32)).sum().item())
    add('chosen_diff',(chosen.view(torch.int32)!=old.view(torch.int32)).sum().item())
    diff=p.view(torch.int32)!=q.view(torch.int32)
    differences=diff.sum().item()
    if differences or (chosen.view(torch.int32)!=old.view(torch.int32)).any().item():
        rows=diff.any(-1) | (chosen.view(torch.int32)!=old.view(torch.int32))
        torch.save(dict(indices=valid.nonzero()[rows].cpu(),teacher=p[rows].cpu(),rollout=q[rows].cpu(),
                        inputs=mb['input_ids'].cpu(),mask=mb['attention_mask'].cpu(),positions=mb['position_ids'].cpu(),
                        labels=labels[rows].cpu(),microbatch=stats['microbatches']),
                   os.path.join(os.environ['RUN_DIR'],'incident.pt'))
        raise RuntimeError(f"KL0 mismatch before optimizer step, {differences} vocabulary differences")
    add('vocab_diff',differences)
    add('positions_diff',diff.any(-1).sum().item())
    stats['max_abs']=max(stats.get('max_abs',0.),(p-q).abs().max().item())
    a,b=[z.double().log_softmax(-1) for z in (q,p)]
    add('kl_sum',(a.exp()*(a-b)).sum().item())
def finish(step,timing,selected):
    assert stats['tokens'] and stats['microbatches']==8
    stats.update(step=step,kl=stats['kl_sum']/stats['tokens'],timing=timing,peak_gib=torch.cuda.max_memory_allocated()/2**30)
    lag=int(os.environ['POLICY_LAG'])
    assert selected['actor/policy_lag']==min(lag,step-1)
    assert selected['actor/behavior_version']==selected['actor/learner_version']==step-1 and lag==0
    assert stats['tokens']*85==stats['vocab_values'] and stats['kl_sum']==0 and selected['rollout_corr/kl_k3']==0
    assert selected['rollout_corr/policy_tokens']==stats['tokens']
    stats.update(lag=lag,k3=selected['rollout_corr/kl_k3'],grad=selected['actor/grad_norm'],reward=selected['critic/rewards/mean'])
    stats.update(arm=os.environ['ARM'],wgrad='nvfp4_rtn_XG',dgrad='nvfp4_rtn_GW')
    import math
    assert math.isfinite(stats['grad'])
    if step==1:assert stats['tokens']==29114 and stats['reward']==0.0703125
    line=json.dumps(stats,allow_nan=False)
    with open('/var/lib/adv444/run/probe.jsonl','a') as f:f.write(line+'\n')
    print('KLSTEP',line,flush=True)
    if (not lag or step==1) and stats['vocab_diff']:
        print("MISMATCH",step,stats["vocab_diff"],flush=True)
    stats.clear()
    return False

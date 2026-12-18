audit=False
errors=[]
import os,torch
from llm_tokens.chess import projection_precision as pp
from torch.nn import functional as F
mode='native'
factor=None
count=0
seen=0
_installed=False
def q(x):
    n=x.shape[-1]
    a=x.float()
    if n%16:a=F.pad(a,(0,-n%16))
    blocks=a.unflatten(-1,(-1,16))
    outer=pp.safe_scale(blocks.abs().amax((-2,-1),keepdim=True),448*6)
    target=pp._divide(blocks,outer)
    scale=pp.e4mx(pp._divide(target.abs().amax(-1,keepdim=True),6),3)
    return pp._decode_nvfp4(target,scale,outer).flatten(-2)[...,:n]
def weighted(t):
    if factor is None:return t.float()
    assert t.shape[0]==len(factor),t.shape
    return t.float()*factor.view((-1,)+(1,)*(t.ndim-1))
def bind(cl):
    orig=cl.backward
    def backward(c,*gs):
        global count
        if mode=='native':return orig(c,*gs)
        count+=1
        x,w=c.saved_tensors
        g=torch.cat([a.flatten(0,-2).bfloat16() for a in gs],dim=-1) if len(gs)>1 else gs[0].flatten(0,-2).bfloat16()
        assert g.shape[0]==x.shape[0]*x.shape[1] and x.ndim==3
        assert mode in ('full','full_late')
        assert (factor is not None)==(mode=='full_late')
        dx=q(g).contiguous()@q(w.T).T.contiguous()
        u=g.view(*x.shape[:-1],g.shape[-1])
        pad=(-x.size(1))%16
        def token_q(v):
            if pad:v=F.pad(v,(0,0,0,pad))
            return q(v.flatten(0,1).T).T.view_as(v)
        h=token_q(u)
        a=token_q(x)
        partial=torch.bmm(h.transpose(1,2),a)
        assert partial.dtype==torch.float32
        if factor is not None:partial.mul_(factor[:,None,None])
        dw=partial.sum(0)
        if audit and count in (1,35,72):
            check=(weighted(h).flatten(0,1).T@a.flatten(0,1))
            err=(check-dw).norm()/dw.norm().clamp_min(1e-15)
            assert torch.isfinite(err) and err<2e-5,err
            errors.append(err.item())
            ref=q(g)@q(w.T).T
            assert torch.allclose(ref,dx,rtol=1e-4,atol=1e-6)
        dx=dx.reshape(x.shape).to(gs[0].dtype)
        if len(gs)==1:return dx,dw,None,None,None,None,None
        return (dx,None,None,None,None,None,None,*dw.split(c.split_sizes,dim=0))
    cl.backward=staticmethod(backward)
class Head(torch.autograd.Function):
    @staticmethod
    def forward(c,x,w):
        c.save_for_backward(x,w)
        return F.linear(x.float().flatten(0,-2),w).view(*x.shape[:-1],w.shape[0])
    @staticmethod
    def backward(c,g):
        global seen
        seen+=1
        x,w=c.saved_tensors
        return (g.flatten(0,-2)@w).view_as(x).to(x.dtype),weighted(g).flatten(0,-2).T@x.float().flatten(0,-2)
def install(model):
    global _installed
    if getattr(model,'_late_installed',False):return
    if not _installed:
        for cl in (pp.Projection,pp.FusedMultiProjection):bind(cl)
        _installed=True
    model._late_installed=True
    head=model.get_output_embeddings()
    old=head.forward
    head.forward=lambda x: Head.apply(x,head.weight) if torch.is_grad_enabled() and mode!='native' else old(x)
    def embedding(m,inputs,y):
        if y.requires_grad and mode!='native':
            def hook(g):
                global seen
                seen+=1
                return weighted(g).to(g.dtype)
            y.register_hook(hook)
    model.get_input_embeddings().register_forward_hook(embedding)
    def rms(m):
        # Only replace parameter gradients. The native input adjoint remains unscaled.
        saved=[]
        def hook(mod,args,y):
            if not y.requires_grad or mode=='native':return
            x=args[0].detach()
            def back(g):
                global seen
                seen+=1
                if factor is None:return
                v=x.float()
                v=v*torch.rsqrt(v.square().mean(-1,keepdim=True)+m.variance_epsilon)
                if not getattr(m,'_exp_fused',False):v=v.to(x.dtype).float()
                saved.append((weighted(g)*v).sum(dim=tuple(range(x.ndim-1))).to(m.weight.dtype))
            y.register_hook(back)
        m.register_forward_hook(hook)
        def replace(g):
            if saved:return saved.pop()
            return g
        m.weight.register_hook(replace)
    for n,m in model.named_modules():
        if type(m).__name__=='Qwen3RMSNorm':
            m._exp_fused=n.endswith(('input_layernorm','post_attention_layernorm'))
            rms(m)
def begin(arm):
    global mode
    mode=arm
def backward(lp,seed,advantages,mask,retain=False):
    global count,seen,factor
    count=seen=0
    factor=None
    if mode.endswith('late'):
        mask=mask.bool()
        a=advantages.float().gather(1,mask.long().argmax(1,keepdim=True)).squeeze(1)
        assert ((advantages.float()-a[:,None]).abs()[mask]<1e-6).all()
        # PG coefficient already includes token mean + eight microbatches.
        # Keep KL and any token-dependent multiplier inside the exact VJP seed.
        factor=torch.where(a!=0,-a/(mask.sum()*8),torch.ones_like(a))
        divided=seed/factor[:,None]
        assert torch.isfinite(divided).all() and torch.allclose(divided*factor[:,None],seed,rtol=2e-6,atol=1e-12)
        seed=divided
    lp.backward(seed,retain_graph=retain)
    factor=None
    if mode!='native':assert count==72 and seen==51,(count,seen)
def train(actor,loss,lp,advantages,mask):
    assert actor.gradient_accumulation==8 and lp.shape[0]==16
    seed=torch.autograd.grad(loss,lp,retain_graph=True)[0]
    backward(lp,seed,advantages,mask)

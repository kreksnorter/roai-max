"""Decoder-only causal Transformer. Tied embeddings; pre-RMSNorm; ReLU MLP."""
import math
import torch
from torch import nn
import torch.nn.functional as F

class RMS(nn.Module):
    def __init__(self,d):
        super().__init__(); self.weight=nn.Parameter(torch.ones(d))
    def forward(self,x):
        return x*torch.rsqrt(x.square().mean(dim=-1,keepdim=True)+1e-5)*self.weight

class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        d=c.dim; self.h=c.heads; self.n1=RMS(d); self.n2=RMS(d)
        self.q=nn.Linear(d,d,bias=False); self.k=nn.Linear(d,d,bias=False)
        self.v=nn.Linear(d,d,bias=False); self.o=nn.Linear(d,d,bias=False)
        self.up=nn.Linear(d,4*d,bias=False); self.down=nn.Linear(4*d,d,bias=False)
    def forward(self,x,mask):
        b,t,d=x.shape; z=self.n1(x)
        def heads(m): return m(z).reshape(b,t,self.h,d//self.h).transpose(1,2)
        q,k,v=heads(self.q),heads(self.k),heads(self.v)
        scores=(q@k.transpose(-1,-2))*(d//self.h)**-0.5 + mask
        a=(torch.softmax(scores,dim=-1)@v).transpose(1,2).contiguous().reshape(b,t,d)
        x=x+self.o(a)
        return x+self.down(F.relu(self.up(self.n2(x))))

class Model(nn.Module):
    def __init__(self,c):
        super().__init__(); self.c=c.validate()
        self.emb=nn.Embedding(c.vocab,c.dim); self.pos=nn.Embedding(c.context,c.dim)
        self.blocks=nn.ModuleList([Block(c) for _ in range(c.layers)])
        self.norm=RMS(c.dim)
        self.apply(self.init)
        for b in self.blocks:
            nn.init.normal_(b.o.weight,std=0.02/math.sqrt(2*c.layers))
            nn.init.normal_(b.down.weight,std=0.02/math.sqrt(2*c.layers))
    @staticmethod
    def init(m):
        if isinstance(m,(nn.Linear,nn.Embedding)): nn.init.normal_(m.weight,std=0.02)
    def forward(self,ids):
        t=ids.shape[1]
        if t>self.c.context: raise ValueError("context overflow")
        pos=torch.arange(t).to(ids.device)
        x=self.emb(ids)+self.pos(pos)
        # Construct mask on CPU then transfer (avoids backend-specific fused attention).
        mask=torch.full((t,t),float("-inf")).triu(1).to(ids.device)
        for b in self.blocks: x=b(x,mask)
        return F.linear(self.norm(x),self.emb.weight)

from torch import nn
import torch

class Model(nn.Module):
 def __init__(self,rep):
  super().__init__()
  self.rep=rep
  self.p=nn.Sequential(nn.Linear(1280,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,48),nn.LayerNorm(48))
  self.g=nn.Sequential(nn.Linear(128,48,bias=False),nn.GELU(),nn.Linear(48,48,bias=False))
  if rep in ("morgan","film"):
   self.c=nn.Linear(2048,128)
   self.post=nn.Sequential(nn.LayerNorm(128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,48),nn.LayerNorm(48))
   if rep=="film":
    self.film_beta=nn.Linear(48,48);self.film_gamma=nn.Linear(48,48)
    nn.init.zeros_(self.film_beta.weight);nn.init.zeros_(self.film_beta.bias)
    nn.init.zeros_(self.film_gamma.weight);nn.init.zeros_(self.film_gamma.bias)
  elif rep=="chemberta_only":
   self.cb=nn.Linear(384,128)
   self.post=nn.Sequential(nn.LayerNorm(128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,48),nn.LayerNorm(48))
  elif rep=="morgan_chemberta_concat":
   self.c=nn.Linear(2048,64);self.cb=nn.Linear(384,64)
   self.post=nn.Sequential(nn.LayerNorm(128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,48),nn.LayerNorm(48))
  elif rep=="morgan_chemberta_gate":
   self.c=nn.Sequential(nn.Linear(2048,64),nn.LayerNorm(64),nn.GELU())
   self.cb=nn.Sequential(nn.Linear(384,64),nn.LayerNorm(64),nn.GELU())
   self.gate=nn.Sequential(nn.Linear(176,64),nn.GELU(),nn.Linear(64,1))
   nn.init.zeros_(self.gate[-1].weight);nn.init.zeros_(self.gate[-1].bias)
   self.post=nn.Sequential(nn.LayerNorm(64),nn.GELU(),nn.Dropout(.15),nn.Linear(64,48),nn.LayerNorm(48))
  else:raise ValueError(rep)
  self.shared=nn.Sequential(nn.Linear(240,96),nn.LayerNorm(96),nn.GELU(),nn.Dropout(.15),nn.Linear(96,48),nn.GELU())
  self.heads=nn.Linear(48,2)
 def forward(self,p,m,cb,g,e):
  q=self.p(p)
  if self.rep in ("morgan","film"):
   h=self.post(self.c(m))
   if self.rep=="film":q=q*(1.0+self.film_gamma(h))+self.film_beta(h)
  elif self.rep=="chemberta_only":h=self.post(self.cb(cb))
  elif self.rep=="morgan_chemberta_concat":h=self.post(torch.cat([self.c(m),self.cb(cb)],dim=-1))
  else:
   hm=self.c(m);hb=self.cb(cb)
   alpha=torch.sigmoid(self.gate(torch.cat([q,hm,hb],dim=-1)))
   h=self.post(alpha*hm+(1.0-alpha)*hb)
  v=self.g(g)
  z=self.shared(torch.cat([q,h,q*h,(q-h).abs(),v],dim=-1))
  return self.heads(z).gather(1,e[:,None]).squeeze(1)


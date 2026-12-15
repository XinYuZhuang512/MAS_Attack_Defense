"""Causal raw-text front-end; only prior observations enter the context network."""
import numpy as np
import torch
from ..state import Online
from .relation_view import encode,query


class OnlineRouter:
    def __init__(self,backbone,router):
        self.context=Online(backbone);self.router=router.eval()
    def start(self,v,a,metadata):
        self.context.start(v,a);self.query=query(metadata)
    def thought(self,v,a,metadata,details=False):
        base=self.context.thought(v,a)
        f,mask,actions=encode(self.query,metadata)
        z,r,w=self.router(torch.tensor([base]),torch.from_numpy(f)[None],torch.from_numpy(mask)[None],True)
        output=float(z[0])
        return {'logit':output,'context_logit':base,'relation_logits':r[0].tolist(),'weights':w[0].tolist(),'actions':actions} if details else output
    def observe(self,v,a,metadata=None):self.context.observe(v,a)

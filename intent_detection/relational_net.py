"""Independent relation predictions and an inspectable context/intent router."""
import torch
from torch import nn
from .relation_view import N_RELATION,N_SCOPE


class RelationalRouter(nn.Module):
    def __init__(self,mode='mixture'):
        super().__init__()
        if mode not in {'additive','mixture','relation_only'}:raise ValueError(mode)
        self.mode=mode
        self.relation=nn.Sequential(nn.Linear(N_RELATION,32),nn.GELU(),nn.Linear(32,1))
        self.route=nn.Sequential(nn.Linear(N_RELATION+N_SCOPE,16),nn.GELU(),nn.Linear(16,1))

    def forward(self,base,frames,mask,details=False):
        relation=self.relation(frames[...,:N_RELATION]).squeeze(-1)
        route=self.route(frames).squeeze(-1).masked_fill(~mask,-1e4)
        if self.mode=='mixture':
            scores=torch.cat((torch.zeros_like(base[...,None]),route),-1)
            weights=scores.softmax(-1)
            output=weights[...,0]*base+(weights[...,1:]*relation).sum(-1)
        else:
            weights=route.softmax(-1)*mask
            structural=(weights*relation).sum(-1)
            output=base+structural if self.mode=='additive' else structural
            if self.mode=='relation_only':output=torch.where(mask.any(-1),output,torch.zeros_like(base))
        return (output,relation,weights) if details else output

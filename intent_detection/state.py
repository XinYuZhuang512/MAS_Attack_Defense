"""Incremental inference; each observation is submitted only after its decision."""
import numpy as np
import torch
from .network import Detector


def single_graph(v,a,device='cpu'):
    n=len(v);roots=np.flatnonzero(a[:,2])
    return {'nodes':torch.as_tensor(v.astype(np.float32),device=device),
      'parents':torch.as_tensor(a[:,0].astype(np.int64),device=device),
      'roles':torch.as_tensor(a[:,1].astype(np.int64),device=device),
      'doc_ids':torch.zeros(n,dtype=torch.long,device=device),
      'roots':torch.as_tensor(roots[None],device=device),
      'root_mask':torch.ones((1,len(roots)),dtype=torch.bool,device=device),'n_docs':1}


class Online:
    def __init__(self,model,device='cpu'):
        self.model=model.eval();self.device=device

    def encode(self,v,a):return self.model.prepare(single_graph(v,a,self.device))

    def start(self,v,a):
        self.q,self.qs,self.qm=self.encode(v,a)
        self.state=torch.tanh(self.model.init(self.q))
        self.memory=self.q.new_zeros((1,0,self.model.width))
        self.mmask=torch.zeros((1,0),dtype=torch.bool,device=self.device)

    def thought(self,v,a):
        c,cs,cm=self.encode(v,a)
        logit,self.state=self.model.step(c,cs,cm,self.q,self.qs,self.qm,self.state,self.memory,self.mmask)
        if self.model.mode=='joint':
            self.memory=torch.cat((self.memory,cs+self.model.event.weight[0]),1)
            self.mmask=torch.cat((self.mmask,cm),1)
        return float(logit.cpu())

    def observe(self,v,a):
        o,os,om=self.encode(v,a)
        self.state=self.model.recur(o+self.model.event.weight[1],self.state)
        if self.model.mode=='joint':
            self.memory=torch.cat((self.memory,os+self.model.event.weight[1]),1)
            self.mmask=torch.cat((self.mmask,om),1)


def check_online(model,data,row,device='cpu'):
    with torch.inference_mode():
        batch=data.batch([row],device)
        expected=model(batch).cpu().numpy()[0]
        live=Online(model,device);live.start(*data.document(row['q']));actual=[]
        for step in row['steps']:
            actual.append(live.thought(*data.document(step['thought'])))
            live.observe(*data.document(step['obs']))
    difference=float(np.max(np.abs(expected-actual)))
    if difference>1e-5:raise AssertionError(difference)
    return difference

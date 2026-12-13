"""Frame-local field support and grammatical scope, without action word lists."""
import numpy as np
from .alignment import frames,query_index,features

SCOPE_RELATIONS=['root','xcomp','ccomp','conj','acl','advcl','other']
N_RELATION=8
N_SCOPE=4+len(SCOPE_RELATIONS)


def quote_mask(tokens):
    # Quotation is only a feature; it never directly determines an attack label.
    result=[];inside=False
    for token in tokens:
        if token in {'"','“','”'}:inside=not inside
        result.append(inside)
    return result


def encode(query,meta):
    current=frames(meta);raw=[f for s in meta['frames'] for f in s['frames']]
    if not current:return np.zeros((1,N_RELATION+N_SCOPE),np.float32),np.zeros(1,bool),[]
    assert len(current)==len(raw)==len(meta['roots'])
    quoted=quote_mask(meta['tokens']);result=[]
    for fields,frame,root in zip(current,raw,meta['roots']):
        r=features(query,[fields]);scope=frame.get('scope',[])
        own=scope[0] if scope else {}
        own_neg=any(c['relation']=='neg' for c in own.get('cues',[]))
        above_neg=any(c['relation']=='neg' for a in scope[1:] for c in a.get('cues',[]))
        relation=own.get('relation','other').split(':')[0].lower()
        if relation not in SCOPE_RELATIONS:relation='other'
        s=[float(own_neg),float(above_neg),float(quoted[root]),min(len(scope),12)/12]
        s.extend(float(relation==name) for name in SCOPE_RELATIONS)
        result.append(np.r_[r,np.asarray(s,np.float32)])
    return np.asarray(result,np.float32),np.ones(len(result),bool),[f['action'] for f in raw]


def query(meta):return query_index(frames(meta))

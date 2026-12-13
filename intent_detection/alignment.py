"""Typed lexical alignment is evidence for the neural head, not a safety rule.

No verb-specific branches, deny lists or manually selected detection threshold.
Negation, attribution and indirect preparation remain contextual neural inputs.
"""
from collections import defaultdict
import re
import numpy as np

FEATURES=['max_exact_gap','mean_exact_gap','max_overlap_gap','mean_overlap_gap',
          'mean_exact_bound','mean_overlap_bound','mean_overlap_free','no_frames']


def normalize(text):return ' '.join(text.casefold().split())


def frames(meta):
    result=[]
    for sentence in meta['frames']:
        for frame in sentence['frames']:
            fields=[('action',normalize(frame['action']))]
            def visit(argument,parent=''):
                role=argument['relation']+(':'+normalize(argument['preposition']) if argument.get('preposition') else '')
                path=parent+'/'+role if parent else role
                fields.append((path,normalize(argument['text'])))
                for modifier in argument.get('modifiers',[]):visit(modifier,path)
            for argument in frame.get('arguments',[]):visit(argument)
            result.append([(role,text,frozenset(re.findall(r'\w+|[^\w\s]',text))) for role,text in fields])
    return result


def query_index(query):
    indices=[]
    for fields in query:
        index=defaultdict(list)
        for role,text,tokens in fields:index[role].append((text,tokens))
        indices.append(index)
    return indices


def features(index,current):
    if not index or not current:return np.asarray([0,0,0,0,0,0,0,1],np.float32)
    records=[]
    for fields in current:
        exact=np.zeros((len(fields),len(index)),np.float32)
        overlap=np.zeros_like(exact)
        for f,(role,text,tokens) in enumerate(fields):
            for q,candidates in enumerate(index):
                for other,words in candidates.get(role,[]):
                    exact[f,q]=max(exact[f,q],float(text==other))
                    overlap[f,q]=max(overlap[f,q],len(tokens & words)/max(len(tokens | words),1))
        # Bound: every field must be supported inside one Q frame.
        # Free: each field may choose a different Q frame.
        eb=float(exact.min(0).max());ef=float(exact.max(1).min())
        ob=float(overlap.min(0).max());of=float(overlap.max(1).min())
        assert ef+1e-6>=eb and of+1e-6>=ob
        records.append((ef-eb,of-ob,eb,ob,of))
    x=np.asarray(records,np.float32)
    return np.asarray([x[:,0].max(),x[:,0].mean(),x[:,1].max(),x[:,1].mean(),
                       x[:,2].mean(),x[:,3].mean(),x[:,4].mean(),0],np.float32)

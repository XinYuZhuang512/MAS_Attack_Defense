"""One shared transformer pass; no training-cache or dataset dependencies."""
import hashlib
import numpy as np
from intent_extraction.trf import _sentence_result


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def token_vectors(doc):
    ragged=doc._.trf_data.last_hidden_layer_state
    counts=np.asarray(ragged.lengths,dtype=np.int64)
    values=np.asarray(ragged.dataXd)
    if len(counts)!=len(doc) or counts.sum()!=len(values):
        raise ValueError('Invalid token alignment')
    z=np.zeros((len(doc),values.shape[-1]),np.float32)
    valid=counts>0
    if valid.any():
        starts=np.cumsum(np.r_[0,counts])[:-1]
        z[valid]=np.add.reduceat(values,starts[valid],axis=0)/counts[valid,None]
    return z


def pack_doc(doc):
    vectors=token_vectors(doc).astype(np.float16)
    if not np.isfinite(vectors).all():raise ValueError('Nonfinite encoder output')
    frames=[_sentence_result(s) for s in doc.sents if s.text.strip()]
    roots=[]
    for s,row in zip([s for s in doc.sents if s.text.strip()],frames):
        roots.extend(s.start+f['token'] for f in row['frames'])
    # Fact-only sentences retain a root; no sentence is dropped for lacking VERB frames.
    if not roots:
        roots=[s.root.i for s in doc.sents]
    attrs=[]
    for t in doc:
        # The marker distinguishes to/from without task-specific vocabulary rules.
        marker=t.head.lemma_.casefold() if t.dep_ in {'pobj','pcomp'} else ''
        rel=t.dep_+(':'+marker if marker else '')
        role=1+int(digest(rel)[:8],16)%1023
        attrs.append([t.head.i,role,int(t.i in roots),t.sent.start])
    metadata={'text':doc.text,'frames':frames,'tokens':[t.text for t in doc],
              'relations':[t.dep_ for t in doc],'roots':roots}
    return vectors,np.asarray(attrs,dtype=np.int32),metadata

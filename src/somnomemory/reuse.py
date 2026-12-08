"""Complete candidate-pool reuse from the cross-turn replay implementation."""
from dataclasses import dataclass
from collections import defaultdict
import numpy as np

@dataclass(frozen=True, slots=True)
class Scope:
    event: int
    lo: int
    hi: int
    state: int
    required: frozenset

def eligible(state_bits,q,lo,hi):
    return np.flatnonzero(state_bits[lo:hi] & q.state)+lo

def select_top(scores,q,ids,k=5):
    values=scores[ids,q.event]
    if len(values)>k:
        selected=np.argpartition(values,len(values)-k)[-k:]
        boundary=values[selected].min()
        stronger=np.flatnonzero(values>boundary)
        tied=np.flatnonzero(values==boundary)[:k-len(stronger)]
        selection=np.concatenate((stronger,tied))
        values,ids=values[selection],ids[selection]
    order=np.lexsort((ids,-values))
    return tuple(zip(map(int,ids[order]),map(float,values[order])))

class CandidatePlans:
    def __init__(self, state_bits, capacity=16):
        self.state_bits=state_bits
        self.capacity=capacity
        self.exact={}
        self.event=defaultdict(dict)

    def get(self,q,reuse):
        if q in self.exact:
            return self.exact[q],"exact",0
        parent=None
        overlap=0
        if reuse:
            for p in self.event[q.event]:
                if not (p.state&q.state)==q.state or not p.required.issubset(q.required):
                    continue
                span=min(p.hi,q.hi)-max(p.lo,q.lo)
                if span>overlap:
                    overlap,parent=span,p
        if parent is None:
            values=eligible(self.state_bits,q,q.lo,q.hi)
            mode="scan"
        else:
            lo,hi=max(parent.lo,q.lo),min(parent.hi,q.hi)
            ids=self.exact[parent]
            left,right=np.searchsorted(ids,[lo,hi])
            inner=ids[left:right]
            if parent.state!=q.state:
                inner=inner[(self.state_bits[inner]&q.state)!=0]
            # The replay applies recording-level support before plans are built.
            # A child has a supported request and adds no per-epoch measurement filter.
            values=(inner.copy() if (lo,hi)==(q.lo,q.hi) else np.concatenate((
                    eligible(self.state_bits,q,q.lo,lo),inner,eligible(self.state_bits,q,hi,q.hi))))
            mode="contained" if (lo,hi)==(q.lo,q.hi) else "partial"
        if len(self.exact)>=self.capacity:
            removed=next(iter(self.exact))
            del self.exact[removed]
            del self.event[removed.event][removed]
        self.exact[q]=values
        self.event[q.event][q]=None
        return values,mode,max(0,q.hi-q.lo-overlap)

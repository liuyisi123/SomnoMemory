"""Exact, lazy block reuse for fixed event scores and predicted states."""
from math import ceil, floor

from numba import njit
import numpy as np


BLOCK = 64
WIDTH = 5
STAGES = ('W', 'N1', 'N2', 'N3', 'REM', 'UNKNOWN')
EVENTS = ('apnea', 'hypopnea', 'arousal')


@njit(cache=True, inline='always')
def insert(ids, values, epoch, value, k):
    i = k - 1
    if value < values[i] or (value == values[i] and ids[i] >= 0 and epoch >= ids[i]):
        return
    while i and (value > values[i - 1] or
                 (value == values[i - 1] and (ids[i - 1] == -1 or epoch < ids[i - 1]))):
        ids[i] = ids[i - 1]
        values[i] = values[i - 1]
        i -= 1
    ids[i] = epoch
    values[i] = value


@njit(cache=True, inline='always')
def scan_into(scores, stages, state, lo, hi, ids, vals, k):
    for j in range(lo, hi):
        if state < 0 or stages[j] == state:
            insert(ids, vals, j, scores[j], k)


@njit(cache=True)
def scan(scores, stages, state, lo, hi, k):
    ids = np.full(k, -1, np.int32)
    vals = np.full(k, -np.inf, np.float32)
    scan_into(scores, stages, state, lo, hi, ids, vals, k)
    return ids, vals, hi - lo, 0


@njit(cache=True, inline='always')
def insert_block(ids, values, group, block, epoch, value, k):
    i = k - 1
    old = ids[group, block, i]
    score = values[group, block, i]
    if value < score or (value == score and old >= 0 and epoch >= old):
        return
    while i:
        old = ids[group, block, i - 1]
        score = values[group, block, i - 1]
        if value < score or (value == score and old >= 0 and epoch >= old):
            break
        ids[group, block, i] = old
        values[group, block, i] = score
        i -= 1
    ids[group, block, i] = epoch
    values[group, block, i] = value


@njit(cache=True)
def block_query(scores, stages, state, lo, hi, k, bsize, cached_ids, cached_scores, valid, fused):
    ids = np.full(k, -1, np.int32)
    values = np.full(k, -np.inf, np.float32)
    first = (lo + bsize - 1) // bsize
    last = hi // bsize
    if first >= last:
        scan_into(scores, stages, state, lo, hi, ids, values, k)
        return ids, values, hi - lo, 0
    scan_into(scores, stages, state, lo, first * bsize, ids, values, k)
    scan_into(scores, stages, state, last * bsize, hi, ids, values, k)
    fresh = first * bsize - lo + hi - last * bsize
    hits = 0
    for b in range(first, last):
        if valid[state, b]:
            hits += 1
        else:
            width = cached_ids.shape[2]
            if state == -1:
                # Partition an unrestricted block once, then merge its stage lists.
                # A narrowed follow-up can address the child's stage list directly.
                for epoch in range(b * bsize, (b + 1) * bsize):
                    group = stages[epoch]
                    if not valid[group, b]:
                        if fused:
                            insert_block(cached_ids,cached_scores,group,b,epoch,scores[epoch],width)
                        else:
                            insert(cached_ids[group, b], cached_scores[group, b], epoch, scores[epoch], width)
                for group in range(valid.shape[0] - 1):
                    valid[group, b] = True
                    for j in range(width):
                        epoch = cached_ids[group, b, j]
                        if epoch >= 0:
                            if fused:
                                insert_block(cached_ids,cached_scores,-1,b,epoch,cached_scores[group,b,j],width)
                            else:
                                insert(cached_ids[-1, b], cached_scores[-1, b], epoch, cached_scores[group, b, j], width)
            else:
                scan_into(scores, stages, state, b * bsize, (b + 1) * bsize,
                          cached_ids[state, b], cached_scores[state, b], width)
            valid[state, b] = True
            fresh += bsize
        for j in range(k):
            epoch = cached_ids[state, b, j]
            if epoch >= 0:
                insert(ids, values, epoch, cached_scores[state, b, j], k)
    return ids, values, fresh, hits


@njit(cache=True)
def bound_query(scores, stages, state, lo, hi, k, size, bounds, known, seed_best):
    ids = np.full(k, -1, np.int32)
    vals = np.full(k, -np.inf, np.float32)
    first = (lo + size - 1) // size
    last = hi // size
    if first >= last:
        scan_into(scores, stages, state, lo, hi, ids, vals, k)
        return ids, vals, hi - lo, 0
    scan_into(scores, stages, state, lo, first * size, ids, vals, k)
    scan_into(scores, stages, state, last * size, hi, ids, vals, k)
    fresh = first * size - lo + hi - last * size
    pruned = 0
    best = -1
    if seed_best and state >= 0:
        upper = -np.inf
        for b in range(first,last):
            if known[state,b] and bounds[state,b] > upper:
                best,upper = b,bounds[state,b]
        if best >= 0:
            if upper >= vals[-1]:
                scan_into(scores,stages,state,best*size,(best+1)*size,ids,vals,k)
                fresh += size
            else:
                pruned += 1
    for b in range(first, last):
        if b == best:
            continue
        if known[state,b] and bounds[state,b] < vals[-1]:
            pruned += 1
            continue
        fresh += size
        if known[state,b]:
            scan_into(scores, stages, state, b*size, (b+1)*size,ids,vals,k)
        elif state == -1:
            vmax = -np.inf
            for epoch in range(b*size,(b+1)*size):
                group = stages[epoch]
                value = scores[epoch]
                bounds[group,b] = max(bounds[group,b],value)
                vmax = max(vmax,value)
                insert(ids,vals,epoch,value,k)
            bounds[-1,b] = vmax
            known[:,b] = True
        else:
            for epoch in range(b*size,(b+1)*size):
                if stages[epoch] == state:
                    value = scores[epoch]
                    bounds[state,b] = max(bounds[state,b],value)
                    insert(ids,vals,epoch,value,k)
            known[state,b] = True
    return ids, vals, fresh, pruned


class BlockPlans:
    def __init__(self, scores, stages, block_size=BLOCK, reuse=True, memoize=False, fused=False,
                 prune=False, seed_best=False, reserve_blocks=False):
        self.scores = np.ascontiguousarray(scores.T, dtype=np.float32)
        self.stages = np.ascontiguousarray(stages, dtype=np.int32)
        self.block_size = block_size
        self.reuse = reuse
        self.memoize = memoize
        self.fused = fused
        self.prune = prune
        self.seed_best = seed_best
        self.results = {}
        shape = (len(EVENTS), len(STAGES) + 1, len(stages) // block_size)
        if reuse or reserve_blocks:
            self.valid = np.zeros(shape, dtype=np.bool_)
            if prune:
                self.bounds = np.full(shape, -np.inf, dtype=np.float32)
            else:
                self.ids = np.full((*shape, WIDTH), -1, dtype=np.int32)
                self.values = np.full((*shape, WIDTH), -np.inf, dtype=np.float32)

    def query(self, event, state, lo, hi, k):
        key = (event, state, lo, hi, k)
        if self.memoize and key in self.results:
            ids, values = self.results[key]
            return ids, values, 0, 0
        result = self._execute(event, state, lo, hi, k)
        if self.memoize:
            self.results[key] = result[:2]
        return result

    def _execute(self, event, state, lo, hi, k):
        scores = self.scores[event]
        if not self.reuse or k > WIDTH:
            return scan(scores, self.stages, state, lo, hi, k)
        if self.prune:
            return bound_query(scores,self.stages,state,lo,hi,k,self.block_size,self.bounds[event],self.valid[event],self.seed_best)
        return block_query(scores, self.stages, state, lo, hi, k, self.block_size,
                           self.ids[event], self.values[event], self.valid[event], self.fused)



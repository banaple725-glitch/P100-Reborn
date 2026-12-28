"""Metadata selection for immutable single-session snapshots. Positions are exclusive."""
from dataclasses import dataclass
from concurrent.futures import Future
from typing import Callable
from collections.abc import Mapping

@dataclass(frozen=True)
class Scope:
    session: str
    branch: str
    model: str
    template: str
    layout: str

@dataclass(frozen=True)
class Part:
    end: int
    generation: int
    data: bytes

@dataclass(frozen=True)
class Snapshot:
    scope: Scope
    tokens: tuple[int,...]
    boundary: str
    generation: int
    ready: Future

def choose(scope, tokens, snapshots, required, logits=False):
    required=frozenset(required)
    if not required or not tokens:
        return None
    limit=len(tokens) if logits else len(tokens)-1
    for item in sorted(snapshots,key=lambda x:len(x.tokens),reverse=True):
        n=len(item.tokens)
        if item.scope!=scope or not 0<n<=limit or item.tokens!=tuple(tokens[:n]):
            continue
        f=item.ready
        if not f.done() or f.cancelled() or f.exception() is not None:
            continue
        parts=f.result()
        names=set(required)
        if logits and n==len(tokens):
            names.add('logits')
        if not isinstance(parts,Mapping) or not names.issubset(parts):
            continue
        if all(isinstance(parts[k],Part) and parts[k].generation==item.generation and parts[k].end==n and parts[k].data for k in names):
            return item
    return None

def resume(scope,tokens,snapshots,required,reset:Callable,restore:Callable,prefill:Callable):
    item=choose(scope,tokens,snapshots,required)
    n=0
    try:
        restored=item is not None and restore(item)
    except OSError:
        # A failed host read may already have replaced some device state.
        restored=False
    if restored:
        n=len(item.tokens)
    else:
        reset()
    return n,prefill(tokens[n:],n)

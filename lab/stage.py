import numpy as np
from lenia import *
def evaluate(g, seeds, s1=80, s2=320):
    """two-stage rollout with early culling. returns list of (idx, final state, stats)"""
    A,st,_=rollout(g,seeds,steps=s1)
    keep=np.where((st['area']>0.003)&(st['area']<0.45))[0]
    if len(keep)==0: return keep, None, None
    A2,st2,_=rollout(g[keep],seeds[keep],steps=s2,A0=A[keep])
    return keep, A2, st2

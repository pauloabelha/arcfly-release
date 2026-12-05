"""Small NumPy image-to-button teacher, separate from the fly connectome."""
import json
from pathlib import Path
import numpy as np


class ImagePolicy:
    def __init__(self,hidden=128,seed=7):
        rng=np.random.default_rng(seed)
        self.mean=np.zeros(4096,dtype=np.float32)
        self.scale=np.ones(4096,dtype=np.float32)
        self.w1=rng.normal(0,np.sqrt(2/4096),(4096,hidden)).astype(np.float32)
        self.b1=np.zeros(hidden,dtype=np.float32)
        self.w2=rng.normal(0,np.sqrt(2/hidden),(hidden,4)).astype(np.float32)
        self.b2=np.zeros(4,dtype=np.float32)
        self.metadata={}

    @staticmethod
    def pixels(frames):
        a=np.asarray(frames)
        if a.ndim==2:a=a[None]
        if a.ndim!=3 or a.shape[1:]!=(64,64) or not np.isfinite(a).all() or (a<0).any() or (a>15).any():
            raise ValueError('Expected 64x64 ARC palette images')
        return a.reshape(len(a),-1).astype(np.float32)/15

    def probabilities(self,frames):
        x=(self.pixels(frames)-self.mean)/self.scale
        h=np.maximum(x@self.w1+self.b1,0)
        logits=h@self.w2+self.b2
        exp=np.exp(logits-logits.max(axis=1,keepdims=True))
        return exp/exp.sum(axis=1,keepdims=True)

    def choose(self,frame,legal):
        p=self.probabilities(frame)[0]
        allowed=[a for a in legal if 1<=a<=4]
        if not allowed:raise ValueError('Teacher supports direction buttons 1–4 only')
        return max(allowed,key=lambda action:float(p[action-1]))

    def save(self,path):
        np.savez_compressed(path,**{k:getattr(self,k) for k in ('mean','scale','w1','b1','w2','b2')},metadata=json.dumps(self.metadata))

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as data:
            obj=cls(hidden=data['b1'].size)
            for key in ('mean','scale','w1','b1','w2','b2'):
                value=data[key]
                if value.shape!=getattr(obj,key).shape or not np.isfinite(value).all():raise ValueError('Invalid policy weights')
                setattr(obj,key,value.copy())
            if (obj.scale<=0).any():raise ValueError('Invalid image normalization')
            obj.metadata=json.loads(str(data['metadata']))
        return obj

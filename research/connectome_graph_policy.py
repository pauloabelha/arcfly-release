"""Differentiable feedforward subgraph of real fly connections.

Engineering model: selected anatomical neurons/edges, simplified ReLU dynamics,
free signed synaptic weights, fixed retinal sampling and fixed DN outputs.
Not the complete connectome, not a physiological or spiking-model simulation.
"""
import json
from pathlib import Path
import numpy as np
from research.image_policy import ImagePolicy
from research.neural_action_interface import UNIVERSAL
from research.neural_action_interface_bits import UNIVERSAL as BIT_INTERFACE

UNIVERSAL_INTERFACES = (UNIVERSAL, BIT_INTERFACE)


class ConnectomeGraphPolicy:
    def __init__(self,layers,masks,uv,seed=7):
        self.layers=layers;self.masks=masks;self.uv=uv
        rng=np.random.default_rng(seed)
        self.weights=[(rng.normal(size=m.shape)*np.sqrt(2/np.maximum(m.sum(0),1))*m).astype(np.float32) for m in masks]
        self.mean=np.zeros(len(layers[0]),np.float32);self.scale=np.ones(len(layers[0]),np.float32)
        self.metadata={}
        self.projection=None
        # Optional fixed injection for a bounded identical-frame streak.  The
        # comparator sees only consecutive actual policy observations; it has no
        # clock, trace cursor, or demonstration access.
        self.memory_projection=None
        self._previous_observation=None
        self._identical_frame_streak=0

    def encode(self,frames):
        a=ImagePolicy.pixels(frames).reshape(-1,64,64)
        from research.ls20_step_meter import normalize_policy_input
        a=normalize_policy_input(a,self.metadata)
        if self.projection is not None:return a.reshape(len(a),-1)@self.projection
        x=np.rint(self.uv[:,0]*63).astype(int);y=np.rint(self.uv[:,1]*63).astype(int)
        return a[:,y,x]

    def encode_temporal(self,frames, memory_states):
        """Encode current observations plus bounded identical-frame state.

        The image projection and scalar state injection are fixed.  Every
        learned transform after them remains restricted by ``self.masks`` to
        physical connectome edges.  The state is derived from real consecutive
        observations; trajectory indices have no representation.
        """
        if self.memory_projection is None:
            raise ValueError('Checkpoint has no bounded observation memory')
        if self.projection is None:
            raise ValueError('Temporal sensory injection requires a fixed projection')
        current=ImagePolicy.pixels(frames).reshape(-1,64,64)
        memory=np.asarray(memory_states,dtype=np.float32).reshape(-1,1)
        if len(current)!=len(memory):
            raise ValueError('Observation and bounded-state batches must match')
        from research.ls20_step_meter import normalize_policy_input
        current=normalize_policy_input(current,self.metadata).reshape(len(current),-1)
        return current@self.projection+memory@self.memory_projection

    def reset(self):
        """Clear bounded policy memory at an environment reset."""
        self._previous_observation=None
        self._identical_frame_streak=0

    def temporal_probabilities(self,frames,memory_states):
        encoded=(self.encode_temporal(frames,memory_states)-self.mean)/self.scale
        z=self.forward(encoded)[-1]
        if self.metadata.get('action_interface') in UNIVERSAL_INTERFACES:z=z[:,:7]
        p=np.exp(z-z.max(1,keepdims=True));return p/p.sum(1,keepdims=True)

    def forward(self,x):
        states=[x]
        for i,w in enumerate(self.weights):
            z=states[-1]@w
            states.append(np.maximum(z,0) if i<len(self.weights)-1 else z)
        return states

    def probabilities(self,frames):
        encoded=(self.encode(frames)-self.mean)/self.scale
        kind=self.metadata.get('kind')
        if kind=='native-spiking-transfer-candidate-v1':
            raise ValueError('Native transfer weights must be evaluated in the spiking simulator')
        if kind=='spiking-rate-surrogate-v1':
            from research._lif_rate import rate
            state=rate(self.metadata['input_bias']+self.metadata['input_gain']*encoded)[0]
            for w in self.weights:state=rate(self.metadata['layer_bias']+state@w)[0]
            z=10*state
        else:z=self.forward(encoded)[-1]
        if self.metadata.get('action_interface') in UNIVERSAL_INTERFACES:z=z[:,:7]
        p=np.exp(z-z.max(1,keepdims=True));return p/p.sum(1,keepdims=True)

    def choose(self,frame,legal):
        if self.metadata.get('action_interface') in UNIVERSAL_INTERFACES:
            action,coordinates=self.choose_action(frame,legal)
            if coordinates:raise RuntimeError('Click coordinates require the choose_action API')
            return action
        p=self.probabilities(frame)[0]
        return max((a for a in legal if 1<=a<=4),key=lambda a:float(p[a-1]))

    def choose_action(self,frame,legal):
        from research.neural_action_interface import decode
        if self.metadata.get('action_interface') == BIT_INTERFACE:
            from research.neural_action_interface_bits import decode
        if self.metadata.get('action_interface') not in UNIVERSAL_INTERFACES:
            return self.choose(frame,legal),{}
        if self.metadata.get('kind') not in ('connectome-subgraph-v1',
                                              'temporal-feature-connectome-subgraph-v1'):
            raise ValueError('Universal ReLU readout requires a ReLU checkpoint')
        if self.metadata.get('kind')=='temporal-feature-connectome-subgraph-v1':
            # Validate through the common image boundary, but retain exact ARC
            # palette integers for the equality comparator.
            ImagePolicy.pixels(frame)
            current=np.asarray(frame,dtype=np.int16).reshape(64,64)
            if (self._previous_observation is not None
                    and np.array_equal(current,self._previous_observation)):
                maximum=int(self.metadata['temporal_memory']['maximum_streak'])
                self._identical_frame_streak=min(maximum,self._identical_frame_streak+1)
            else:self._identical_frame_streak=0
            x=(self.encode_temporal(current[None],[self._identical_frame_streak])-
               self.mean)/self.scale
            self._previous_observation=current.copy()
        else:
            x=(self.encode(frame)-self.mean)/self.scale
        scores = self.forward(x)[-1][0]
        legal = tuple(legal)
        action, coordinates = decode(scores, legal)
        activity = self.metadata.get('required_head_activity')
        if activity is not None:
            if activity != 'nonzero-logits-v1':
                raise ValueError('Unknown required-head activity rule')
            # ReLU hidden units feed signed linear logits. Negative values are
            # valid evidence; only an entirely zero required head is silent.
            # Restrict the action head to legal choices, as decoding does.
            allowed = sorted({int(a) for a in legal if 1 <= int(a) <= 7})
            if not np.any(scores[np.asarray(allowed) - 1] != 0):
                raise RuntimeError('Neural action head is silent')
            if action == 6:
                if self.metadata.get('action_interface') == BIT_INTERFACE:
                    heads = [(f'{axis} bit {bit}', start + 2 * bit, 2)
                             for axis, start in [('x', 7), ('y', 19)]
                             for bit in range(6)]
                else:
                    heads = [('x coordinate', 7, 64), ('y coordinate', 71, 64)]
                for name, start, size in heads:
                    if not np.any(scores[start:start + size] != 0):
                        raise RuntimeError(f'Neural {name} head is silent')
        return action, coordinates

    def save(self,path):
        arrays={'mean':self.mean,'scale':self.scale,'uv':self.uv,'metadata':json.dumps(self.metadata),'depth':len(self.weights)}
        arrays.update({f'layer{i}':v for i,v in enumerate(self.layers)})
        arrays.update({f'mask{i}':v for i,v in enumerate(self.masks)})
        arrays.update({f'weight{i}':v for i,v in enumerate(self.weights)})
        if self.projection is not None:arrays['projection']=self.projection
        if self.memory_projection is not None:arrays['memory_projection']=self.memory_projection
        np.savez_compressed(path,**arrays)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as d:
            depth=int(d['depth']);obj=cls([d[f'layer{i}'].copy() for i in range(depth+1)],[d[f'mask{i}'].copy() for i in range(depth)],d['uv'].copy())
            obj.weights=[d[f'weight{i}'].copy() for i in range(depth)]
            obj.mean=d['mean'].copy();obj.scale=d['scale'].copy();obj.metadata=json.loads(str(d['metadata']))
            if 'projection' in d:obj.projection=d['projection'].copy()
            if 'memory_projection' in d:obj.memory_projection=d['memory_projection'].copy()
        for w,m in zip(obj.weights,obj.masks):
            if w.shape!=m.shape or not np.isfinite(w).all() or np.any(w[~m]!=0):raise ValueError('Invalid or nonanatomical weight')
        if obj.memory_projection is not None:
            if (obj.projection is None or obj.memory_projection.shape!=(1,obj.projection.shape[1])
                    or not np.isfinite(obj.memory_projection).all()):
                raise ValueError('Invalid temporal sensory projection')
        return obj


def build(graph_path,fan_in=16,output_count=4):
    from flywirehead.neural.common import annotations
    g=np.load(graph_path);ptr=g['ptr'];post=g['post'];weight=g['weight'];n=len(g['ids'])
    depth=np.full(n,-1,np.int32);depth[g['retina']]=0
    for d in range(1,4):
        frontier=np.flatnonzero(depth==d-1)
        targets=np.concatenate([post[ptr[i]:ptr[i+1]] for i in frontier])
        depth[targets[depth[targets]<0]]=d
    dn=np.flatnonzero(annotations(g['ids']).superclass.eq('descending_neuron'))
    pre=np.repeat(np.arange(n,dtype=np.int32),np.diff(ptr))
    eligible=(depth[post]==3)&(depth[pre]==2)
    scores=np.bincount(post[eligible],weights=np.abs(weight[eligible]),minlength=n)
    outputs=dn[depth[dn]==3]
    if not 1<=output_count<=len(outputs):raise ValueError('Insufficient eligible descending neurons')
    outputs=np.sort(outputs[np.argsort(scores[outputs],kind='stable')[-output_count:]])
    reverse_layers=[outputs];edge_layers=[]
    for d in (3,2,1):
        wanted=np.zeros(n,bool);wanted[reverse_layers[-1]]=True
        candidates=np.flatnonzero(wanted[post]&(depth[pre]==d-1))
        chosen=[]
        for target in reverse_layers[-1]:
            e=candidates[post[candidates]==target]
            e=e[np.argsort(np.abs(weight[e]),kind='stable')[-fan_in:]]
            chosen.extend(e.tolist())
        edges=np.asarray(chosen);sources=np.unique(pre[edges]);reverse_layers.append(sources);edge_layers.append(edges)
    layers=list(reversed(reverse_layers));edge_layers=list(reversed(edge_layers));masks=[]
    for source,target,edges in zip(layers,layers[1:],edge_layers):
        mask=np.zeros((len(source),len(target)),bool)
        mask[np.searchsorted(source,pre[edges]),np.searchsorted(target,post[edges])]=True
        # Outputs must also be sorted for the searchsorted mapping.
        masks.append(mask)
    retina_map={int(node):i for i,node in enumerate(g['retina'])}
    uv=g['uv'][[retina_map[int(node)] for node in layers[0]]]
    return ConnectomeGraphPolicy(layers,masks,uv),edge_layers,g['ids']


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--graph',type=Path,default=Path('data/graph.npz'))
    p.add_argument('--fan-in',type=int,default=32)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--input',choices=['uv','projection'],default='projection')
    args=p.parse_args()
    if args.fan_in<1:p.error('Fan-in must be positive')
    model,_,ids=build(args.graph,args.fan_in)
    model.metadata={'kind':'connectome-subgraph-v1','game':'ls20-9607627b',
                    'neuron_ids':[ids[layer].tolist() for layer in model.layers],
                    'sensory_mapping':args.input,'projection_seed':71 if args.input=='projection' else None}
    if args.input=='projection':
        model.projection=np.random.default_rng(71).normal(0,1/64,(4096,len(model.layers[0]))).astype(np.float32)
    model.save(args.out)

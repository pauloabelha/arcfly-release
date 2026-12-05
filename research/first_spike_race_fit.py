"""Alternating image-specific deadlines for a four-neuron first-spike race."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack


def image_margins(margin, count):
    values=np.asarray(margin,dtype=float)
    if values.ndim==0:values=np.full(count,float(values))
    if values.shape!=(count,) or not np.isfinite(values).all() or np.any(values<=0):
        raise ValueError('Positive finite per-image margins required')
    return values


def preservation_margins(voltages, labels, protected, requested):
    """Half the best strict race clearance, capped at the requested margin.

    A sufficient condition for retaining the original predicted winner. Tied
    or nonseparable histories fail explicitly; native validation is still needed.
    """
    labels=np.asarray(labels,dtype=int);protected=np.asarray(protected,dtype=bool)
    if protected.shape!=(len(labels),):raise ValueError('Invalid preservation mask')
    target=voltages[np.arange(len(labels))[:,None],np.arange(voltages.shape[1])[None,:],labels[:,None]]
    prefix=np.maximum.accumulate(voltages,axis=1)
    own=np.arange(voltages.shape[2])[None,None,:]==labels[:,None,None]
    competitors=np.where(own,-np.inf,prefix).max(axis=2)
    clearance=np.minimum(target-7,7-competitors).max(axis=1)
    if np.any(clearance[protected]<=0):raise ValueError('Protected decision has no strict positive race margin')
    margins=image_margins(requested,len(labels)).copy()
    margins[protected]=np.minimum(margins[protected],clearance[protected]*.5)
    return margins


def choose_deadlines(voltages, labels, margin=.5, positive_cost=1., minimum_tick=0):
    """Minimize target shortfall plus pre-deadline nontarget violations."""
    labels=np.asarray(labels,dtype=int)
    margins=image_margins(margin,len(labels))
    cost=np.asarray(positive_cost,dtype=float)
    if not np.isfinite(cost).all() or np.any(cost<=0):raise ValueError('Positive finite target costs required')
    if cost.ndim:
        if cost.shape!=(voltages.shape[2],):raise ValueError('Target costs must match output count')
        cost=cost[labels,None]
    prefix=np.maximum.accumulate(voltages,axis=1)
    negative=np.maximum(0,prefix-(7-margins[:,None,None]))
    selected=labels[:,None,None]
    target=np.take_along_axis(voltages,selected,axis=2)[:,:,0]
    own=np.take_along_axis(negative,selected,axis=2)[:,:,0]
    loss=cost*np.maximum(0,7+margins[:,None]-target)+negative.sum(axis=2)-own
    if not 0<=minimum_tick<voltages.shape[1]:raise ValueError('Invalid minimum decision tick')
    loss[:,:minimum_tick]=np.inf
    deadlines=loss.argmin(axis=1)
    return deadlines,loss[np.arange(len(labels)),deadlines]


def preservation_deadlines(voltages, labels, protected, margin, strategy):
    """Change old deadlines only within their currently feasible race window."""
    labels=np.asarray(labels,dtype=int);protected=np.asarray(protected,dtype=bool)
    if protected.shape!=(len(labels),):raise ValueError('Invalid preservation mask')
    if strategy not in ('max-clearance','latest'):raise ValueError('Unknown deadline strategy')
    margins=image_margins(margin,len(labels))
    target=np.take_along_axis(voltages,labels[:,None,None],axis=2)[:,:,0]
    own=np.arange(voltages.shape[2])[None,None,:]==labels[:,None,None]
    competitors=np.where(own,-np.inf,np.maximum.accumulate(voltages,axis=1)).max(axis=2)
    clearance=np.minimum(target-7,7-competitors)
    feasible=clearance>=margins[:,None]
    if np.any(~feasible[protected].any(axis=1)):
        raise ValueError('Protected image has no feasible deadline')
    scores=clearance if strategy=='max-clearance' else np.broadcast_to(np.arange(voltages.shape[1]),clearance.shape)
    return np.where(feasible,scores,-np.inf).argmax(axis=1)


def fit_deadlines(features, positive, deadlines, margin=.5, limit=1000., rounds=50, positive_cost=1., protected=None, protected_penalty=None, image_weights=None, reference=None, reference_cost=None, minimum_tick=0, parameter_bounds=None):
    m,ticks,n=features.shape;positive=np.asarray(positive,dtype=bool)
    if not 0<=minimum_tick<ticks or np.any(np.asarray(deadlines)<minimum_tick):raise ValueError('Deadlines must follow the minimum decision tick')
    margins=image_margins(margin,m)
    protected=np.zeros(m,dtype=bool) if protected is None else np.asarray(protected,dtype=bool)
    if protected.shape!=(m,):raise ValueError('Invalid protected image mask')
    if protected_penalty is not None and (not np.isfinite(protected_penalty) or protected_penalty<=0):
        raise ValueError('Positive finite protected penalty required')
    image_weights=np.ones(m) if image_weights is None else np.asarray(image_weights,dtype=float)
    if image_weights.shape!=(m,) or not np.isfinite(image_weights).all() or np.any(image_weights<=0):
        raise ValueError('Positive finite per-image weights required')
    center=np.zeros(n) if reference is None else np.asarray(reference,dtype=float)
    if center.shape!=(n,) or not np.isfinite(center).all():raise ValueError('Invalid reference parameters')
    if (reference is None)!=(reference_cost is None):raise ValueError('Reference and cost must be supplied together')
    regularization=1e-4 if reference is None else reference_cost
    if not np.isfinite(regularization) or regularization<=0:raise ValueError('Positive finite reference cost required')
    if parameter_bounds is None:parameter_bounds=[(-limit,limit)]*n
    else:
        parameter_bounds=np.asarray(parameter_bounds,dtype=float)
        if (parameter_bounds.shape!=(n,2) or not np.isfinite(parameter_bounds).all()
                or np.any(parameter_bounds[:,0]>parameter_bounds[:,1])
                or np.any(np.abs(parameter_bounds)>limit)):
            raise ValueError('Invalid parameter bounds')
        parameter_bounds=[tuple(row) for row in parameter_bounds]
    cuts=[set(range(0,int(t)+1,50))|{int(t)} for t in deadlines]
    early_cuts=[set(range(0,minimum_tick,50))|({minimum_tick-1} if minimum_tick else set()) for _ in range(m)]
    identity=eye(n,format='csr');history=[]
    for iteration in range(rounds):
        rows=[];owners=[];bounds=[];slack_values=[]
        for k,f in enumerate(features):
            if positive[k]:
                tick=int(deadlines[k]);rows.append(-f[tick:tick+1]);owners.append(k);bounds.append(-7-margins[k])
                slack_values.append(-1.)
            else:
                use=sorted(cuts[k]);rows.append(f[use]);owners.extend([k]*len(use));bounds.extend([7-margins[k]]*len(use))
                slack_values.extend([-1.]*len(use))
            if minimum_tick:
                use=sorted(early_cuts[k]);rows.append(f[use]);owners.extend([k]*len(use));bounds.extend([7-margins[k]]*len(use))
                slack_values.extend([0.]*len(use))
        a=csr_matrix(np.concatenate(rows));r=len(owners)
        slack=csr_matrix((slack_values,(np.arange(r),owners)),shape=(r,m))
        aub=vstack([hstack([a,slack,csr_matrix((r,n))]),
                    hstack([identity,csr_matrix((n,m)),-identity]),
                    hstack([-identity,csr_matrix((n,m)),-identity])],format='csr')
        costs=np.where(positive,positive_cost,1.)*image_weights
        if protected_penalty is not None:costs=costs*np.where(protected,protected_penalty,1.)
        result=linprog(np.r_[np.zeros(n),costs,np.full(n,regularization)],A_ub=aub,
                       b_ub=np.r_[bounds,center,-center],
                       bounds=parameter_bounds+[(0,0 if keep and protected_penalty is None else None) for keep in protected]+[(0,limit if reference is None else None)]*n,method='highs')
        if not result.success:raise RuntimeError(f'Deadline fit failed: {result.message}')
        z=result.x[:n];values=features@z;added=0
        if minimum_tick:
            for k in range(m):
                tick=int(np.argmax(values[k,:minimum_tick]))
                if values[k,tick]>7-margins[k]+1e-6:
                    if tick in early_cuts[k]:raise RuntimeError('Early-silence constraint violated numerically')
                    early_cuts[k].add(tick);added+=1
        for k in np.flatnonzero(~positive):
            tick=int(np.argmax(values[k,:deadlines[k]+1]))
            if values[k,tick]>7-margins[k]+result.x[n+k]+1e-6 and tick not in cuts[k]:
                cuts[k].add(tick);added+=1
        history.append({'iteration':iteration,'objective':float(result.fun),'cuts_added':added,'status':int(result.status)})
        if not added:return z,values,history
    raise RuntimeError('Deadline constraint generation did not converge')


def fit_race_candidates(features, labels, candidates, margin, limit, positive_costs,
                        protected, protected_penalty=None, image_weights=None,
                        references=None, reference_cost=None, callback=None,
                        minimum_tick=0, parameter_bounds=None):
    """Try complete four-output fits; never retain partial failed output solves."""
    if parameter_bounds is not None and len(parameter_bounds) != len(features):
        raise ValueError('Parameter bounds must match output count')
    for deadlines in candidates:
        parameters=[];values=[];details=[]
        attempt={'deadlines':np.asarray(deadlines).tolist()}
        try:
            for j,f in enumerate(features):
                z,v,history=fit_deadlines(f,np.asarray(labels)==j,deadlines,margin,limit,
                    positive_cost=float(positive_costs[j]),protected=protected,
                    protected_penalty=protected_penalty,image_weights=image_weights,
                    reference=None if references is None else references[j],reference_cost=reference_cost,minimum_tick=minimum_tick,
                    parameter_bounds=None if parameter_bounds is None else parameter_bounds[j])
                parameters.append(z);values.append(v);details.append({'action':j+1,'rounds':history})
        except RuntimeError as error:
            attempt.update(success=False,failure_action=j+1,message=str(error))
            if callback:callback(attempt)
            continue
        attempt['success']=True
        if callback:callback(attempt)
        return parameters,np.stack(values,axis=2),details,deadlines
    raise RuntimeError('No feasible fit among the candidate deadline sets')

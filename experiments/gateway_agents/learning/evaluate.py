"""Frozen, local-information execution on paired outages. Scoring never peeks into the repair."""
import numpy as np
from world import F, T, OUTAGE, Cache, Acks, relay_view, selector_view
from train import fixed_sender, VARIANTS
from neural import qvalues

RULES = ('ack','periodic','change','heuristic','full')
POLICIES = (*RULES, *VARIANTS, 'muted','rule_pick')


def select_rule(preferred,last):
    active = last > 0
    count = active.sum(-1)
    if last.shape[1]==2:
        return np.where(count==1,active.argmax(-1),preferred)
    current = active[np.arange(len(active)),preferred]
    return np.where((count>0) & ~current,active.argmax(-1),preferred)


def simulate(tr,policy,model=None,detail=False):
    if policy not in POLICIES:
        raise ValueError(policy)
    rule = policy in RULES
    cfg = None if rule else VARIANTS['team' if policy in ('muted','rule_pick') else policy]
    ablate = not (rule or cfg.history)
    n,k = tr.n,tr.k
    idx = np.arange(n)
    preferred = tr.fallback.copy()
    ack = Acks(n,k)
    source,heard = Cache(n,k),Cache(n,k)
    actions = np.zeros((n,OUTAGE),np.int16)
    success = np.zeros((n,OUTAGE),bool)
    messages = np.zeros(n,int)
    outage_messages = np.zeros(n,int)
    loss = np.zeros(n,int)
    trace = []
    for t in range(T):
        u = t+1  # A transmits one slot after C/D published at t
        active = (tr.start<=u) & (u<tr.start+OUTAGE)
        bits = tr.state[t].astype(F)*2-1
        old = ack.pending[t%4]
        if old is not None:
            past,received,valid = old
            switch = valid & ~received & (preferred==past)
            preferred[switch] = (preferred[switch]+1) % k
        ack.receive(t)
        if policy=='heuristic':
            # Independently suppress changes in rapidly switching peers; refresh every 16 slots.
            send = ((bits!=source.last) & (tr.gate_history[t,:,:,3]<=.20)) | (source.age>=16)
        elif policy=='muted':
            send = np.zeros_like(bits,bool)
        elif rule or cfg.sender!='learn':
            mode = ('off' if policy=='ack' else policy) if rule else cfg.sender
            send = fixed_sender(mode,t,bits,source.last)
        else:
            local = relay_view(bits,tr.gate_history[t],source.last,source.age,ablate)
            send = qvalues(model[1],local,True).argmax(-1).astype(bool)
        arrives = send & tr.report_ok[t]
        source.update(bits,send)
        heard.update(bits,arrives)
        messages += send.sum(1)
        outage_messages += send.sum(1)*((tr.start<=t)&(t<tr.start+OUTAGE))
        loss += (send & ~arrives).sum(1)
        if rule or policy=='rule_pick':
            chosen = select_rule(preferred,heard.last)
            preferred[active] = chosen[active]
        else:
            obs = selector_view(heard.last,heard.age,ack,ablate)
            chosen = qvalues(model[0],obs,False).argmax(-1)
        # Service is decided at t+2, and reaches B at t+3. Only the simulator
        # sees this outcome now. The sender first learns it at u+4.
        ok = tr.state[t+2,idx,chosen]
        ack.record(t,chosen,ok,active)
        rows = idx[active]
        rel = u-tr.start[active]
        actions[rows,rel] = chosen[active]
        success[rows,rel] = ok[active]
        if detail:
            trace.append((u,bits.copy(),send.copy(),heard.last.copy(),ack.v.copy(),chosen.copy(),ok.copy()))
    return dict(success=success,actions=actions,reports=messages,active_reports=outage_messages,
                lost_reports=loss,trace=trace)


def outcomes(flows):
    full = flows['success']
    y = full[:,:OUTAGE-2]
    k3 = y[:,2:] & y[:,1:-1] & y[:,:-2]
    first = np.where(y.any(1), y.argmax(1)+2, OUTAGE)
    three = np.where(k3.any(1), k3.argmax(1)+4, OUTAGE)
    switches = (flows['actions'][:,1:]!=flows['actions'][:,:-1]).sum(1)
    ack = (T-OUTAGE)+2*full.sum(1)
    return dict(first_slots=first,three_slots=three,by6_pct=100*(three<=6),
                not_recovered=~k3.any(1),delivered=y.sum(1),delivery_pct=100*y.mean(1),
                reports=flows['reports'],active_reports=flows['active_reports'],
                lost_reports=flows['lost_reports'],control_hops=ack+flows['reports'],
                ack_hops=ack,route_changes=switches)

"""Reconstruct per-packet traces, independently checking every count from the learner's queues."""
from collections import deque
import numpy as np
from environment import (Ring, G, CAP, BUFFER, BYTES, KEEP, SPLIT, METHODS, pressure_rule, neighbours)
from learner import forward
from guard import select_action, assisting

DEADLINE = 3             # service completed in birth slot costs one slot
WINDOW = 4               # two adjacent non-overlapping windows are needed
LEVEL = 90               # both the affected region and the entire ring must meet this percentage
PRE = 12
POST = 12


def execute(tr, method, params, evacuate=False, avoid=False, reserve=None):
    """Execute a frozen policy or a rule. Optional action restrictions only read local observations."""
    if reserve not in (None, 'hard', 'soft'):
        raise ValueError(reserve)
    if method not in METHODS:
        raise ValueError(method)
    protocol = {'rule':'event', 'local':'silent', 'split':'silent', 'silent_fit':'silent'}.get(method, method)
    env = Ring(tr, protocol)
    flows = {key:[] for key in ('left', 'right', 'served', 'drop', 'sent', 'waiting', 'action')}
    if reserve:
        advertised = np.zeros((tr.size, G), bool)
        flows.update({k:[] for k in ('ask_left', 'ask_right', 'help_left', 'help_right', 'help_sent')})
    for t in range(len(tr.arrivals)):
        heard = neighbours(advertised) if reserve else None
        if method == 'rule':
            actions = pressure_rule(env)
        elif method == 'split':
            actions = np.where(env.c == 0, SPLIT, KEEP)
        elif method == 'local':
            actions = np.zeros((tr.size, G), np.int16)
        else:
            q = forward(env.obs, params)
            actions = select_action(env.obs, q, evacuate, avoid, heard, soft=(reserve == 'soft'))
        if reserve:
            # Read old advertisements before step() publishes this slot's signals.
            offer = assisting(env.obs)
            flows['ask_left'].append(env.obs[:, :, 8].astype(bool))
            flows['ask_right'].append(env.obs[:, :, 11].astype(bool))
            flows['help_left'].append(heard[0])
            flows['help_right'].append(heard[1])
        _, info = env.step(actions)
        if reserve:
            advertised = np.where(info['sent'], offer, advertised)
            flows['help_sent'].append(info['sent'] & offer)
        for k in info:
            flows[k].append(info[k])
        flows['action'].append(actions)
    return {k:np.stack(v, axis=0) for k, v in flows.items()}


def packets(tr, flows, e):
    """FIFO replay. A packet ID is (birth_slot, region); equal-cohort packets are interchangeable."""
    arrivals = tr.arrivals[:, e].tolist()
    service = tr.service[:, e].tolist()
    L = flows['left'][:, e].tolist()
    R = flows['right'][:, e].tolist()
    served = flows['served'][:, e].tolist()
    dropped = flows['drop'][:, e].tolist()
    waiting = flows['waiting'][:, e].tolist()
    horizon = len(arrivals)
    born = [[0] * G for _ in range(horizon)]
    success = [[0] * G for _ in range(horizon)]
    late = [[0] * G for _ in range(horizon)]
    loss = [[0] * G for _ in range(horizon)]
    latency = [[0] * G for _ in range(horizon)]
    native = [deque() for _ in range(G)]
    relay = [deque() for _ in range(G)]
    incoming = [[] for _ in range(G)]
    for t in range(horizon + 2 * BUFFER + 2):
        active = t < horizon
        outgoing = [[] for _ in range(G)]
        for i in range(G):
            a, b = native[i], relay[i]
            b.extend(incoming[i])
            if active:
                number = arrivals[t][i]
                born[t][i] = number
                a.extend([(t, i)] * number)
                # Oldest native packets are eligible first; the two directions alternate the odd packet.
                for j, n in (((i - 1) % G, L[t][i]), ((i + 1) % G, R[t][i])):
                    outgoing[j].extend(a.popleft() for _ in range(n))
            else:
                if t != horizon and not (a or b):
                    continue
            drops = 0
            for queue in (a, b):
                while len(queue) > BUFFER:
                    s, j = queue.pop()
                    loss[s][j] += 1
                    drops += 1
            capacity = service[t][i] if active else CAP
            count = min(capacity, len(a) + len(b))
            for _ in range(count):
                s, j = (b if b else a).popleft()
                delay = t - s + 1
                latency[s][j] += delay
                if delay <= DEADLINE:
                    success[s][j] += 1
                else:
                    late[s][j] += 1
            if active:
                assert count == served[t][i] and drops == dropped[t][i]
        incoming = outgoing
        if active:
            for i in range(G):
                assert len(native[i]) + len(relay[i]) + len(incoming[i]) == waiting[t][i]
        elif not any(native) and not any(relay) and not any(incoming):
            break
    result = tuple(np.array(x, dtype=np.int32) for x in (born, success, late, loss, latency))
    assert np.array_equal(result[0], result[1] + result[2] + result[3])
    return result


def confirmation(n, k, level=LEVEL, window=WINDOW, deadline=DEADLINE):
    """Inputs are [cohort, 2] (affected region and whole system) strictly inside the outage.
    Return confirmation time, or None if no two consecutive windows qualify before the repair.
    A window's last deadline must expire before confirmation, even if service was early.
    """
    def rolling(x):
        c = np.pad(np.cumsum(x, axis=0), ((1, 0), (0, 0)))
        return c[window:] - c[:-window]
    generated = rolling(n)
    ok = ((generated > 0) & (100 * rolling(k) >= level * generated)).all(axis=1)
    pairs = np.flatnonzero(ok[:-window] & ok[window:])
    return None if len(pairs) == 0 else int(pairs[0] + 2 * window + deadline - 1)


def pct(x, n):
    return 100 * float(x) / max(1, float(n))


def summarize(tr, flows, e):
    born, timely, late, loss, latency = packets(tr, flows, e)
    first = int(tr.start[e])
    area = int(tr.failed[e])
    duration = tr.duration
    end = first + duration
    # Cohorts born during the last DEADLINE-1 fault slots are excluded from SLA metrics,
    # so that a physical repair can never count as a successful recovery.
    stop = end - DEADLINE + 1
    outage = slice(first, stop)
    def subset(z):
        return np.column_stack((z[outage, area], z[outage].sum(1)))
    n, k = subset(born), subset(timely)
    confirm = confirmation(n, k)
    full = slice(first, end)
    offered = int(born[full].sum())
    region = int(born[full, area].sum())
    count = int(loss[full].sum())
    sent = int(flows['sent'][:, e].sum()) * 2
    total = int(born.sum())
    alarms = np.flatnonzero(flows['sent'][full, e, area])
    # Count transfers sent AFTER the fault begins and arriving BEFORE repair.
    # The first transfer that arrived from the last healthy slot is not controllable here.
    handoffs = slice(first, end - 1)
    to_failed = int(flows['right'][handoffs, e, (area - 1) % G].sum() +
                  flows['left'][handoffs, e, (area + 1) % G].sum())
    # Joint success across all eligible cohorts, distinct from crossing the rolling threshold once.
    joint = ((n.sum(0) > 0) & (100 * k.sum(0) >= LEVEL * n.sum(0))).all()
    # One hop to notify neighbours; a second hop to observe their assistance.
    # The opposite gateway receives the same pair, in the opposite order.
    first_help = both_help = ''
    if 'help_left' in flows:
        left = flows['help_left'][full, e, area]
        right = flows['help_right'][full, e, area]
        firsts = np.flatnonzero(left | right)
        both = np.flatnonzero(left & right)
        first_help = int(firsts[0]) if len(firsts) > 0 else ''
        both_help = int(both[0]) if len(both) > 0 else ''
    vals = {'first_help_slots':first_help, 'both_help_slots':both_help,
          'notice_slots':1 + int(alarms[0]) if len(alarms) else '', 'failed_gw':area, 'fault_slot':first,
          'joint90_pct':100 * int(joint), 'to_failed_packets':to_failed,
          'sla_packets':int(n[:, 1].sum()), 'sla_delivered':int(k[:, 1].sum()),
          'affected_sla_packets':int(n[:, 0].sum()), 'affected_sla_delivered':int(k[:, 0].sum()),
          'on_time_pct':pct(k[:, 1].sum(), n[:, 1].sum()), 'affected_pct':pct(k[:, 0].sum(), n[:, 0].sum()),
          'others_pct':pct(k[:, 1].sum() - k[:, 0].sum(), n[:, 1].sum() - n[:, 0].sum()),
          'first12_pct':pct(k[:12, 0].sum(), n[:12, 0].sum()),
          'pre_pct':pct(timely[first - PRE:first - DEADLINE + 1].sum(), born[first - PRE:first - DEADLINE + 1].sum()),
          'fault_packets':offered, 'affected_packets':region, 'lost':count, 'loss_pct':pct(count, offered),
          'mean_delay_slots':float(latency[full].sum()) / max(1, offered - count),
          'recovered_pct':100 * int(confirm is not None),
          'confirm_slot':confirm if confirm is not None else '',
          'capped_slots':confirm if confirm is not None else duration,
          'by16_pct':100 * int(confirm is not None and confirm <= 16),
          'control_packets':sent, 'bytes_per_slot':sent * BYTES / len(born),
          'relayed_pct':pct((flows['left'][:, e] + flows['right'][:, e]).sum(), total)}
    for level in (85, 95):
        alt = confirmation(n, k, level)
        vals['capped_'+str(level)] = alt if alt is not None else duration
    # Diagnostic cohort rates at each relative birth slot. No mixing with the repaired period.
    selection = slice(first - PRE, end + POST)
    trace = np.column_stack((born[selection, area], timely[selection, area],
                           born[selection].sum(1), timely[selection].sum(1),
                           flows['waiting'][selection, e].sum(1)))
    return vals, trace

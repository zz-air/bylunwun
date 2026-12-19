"""Four gateway agents. Run with Python 3.9+; no packages, training or input files."""
import csv
from dataclasses import dataclass, field
from pathlib import Path
from random import Random
from statistics import mean, stdev
from math import sqrt
import argparse

SLOTS, DOWN = 144, 64
RUNS = 1000
METHODS = ("ack_only", "periodic", "on_change")
# P(available -> busy), P(busy -> available). Both regimes have 75% steady availability.
RATES = {"slow": (.04, .12), "fast": (.20, .60)}
SEED = 820100
PEERS = ("C", "D")


@dataclass
class SenderA:
    """Can see only its own direct link, received status messages and B's receipts."""
    preferred: str
    reports: dict = field(default_factory=dict)
    waiting: dict = field(default_factory=dict)
    received: set = field(default_factory=set)

    def choose(self, slot, direct, inbox):
        for kind, actor, item in inbox:
            if kind == "report":
                self.reports[actor] = item
            elif kind == "ack":
                self.received.add(item)
        # A relay path and its return receipt each take two one-hop transmissions.
        previous = self.waiting.pop(slot-4, None)
        if previous == self.preferred and slot-4 not in self.received:
            self.preferred = "D" if previous == "C" else "C"
        if direct:
            return "B"
        positive = [r for r in PEERS if self.reports.get(r, False)]
        # No feedback or a tie: use the common ACK-based fallback in every method.
        if len(positive) == 1:
            self.preferred = positive[0]
        self.waiting[slot] = self.preferred
        return self.preferred


@dataclass
class Relay:
    name: str
    last: object = None

    def publish(self, policy, slot, available):
        due = ((policy == "periodic" and slot % 4 == 0) or
               (policy == "on_change" and self.last != available))
        if due:
            self.last = available
            return ("report", self.name, available)

    def forward(self, available):
        # Busy relays cannot buffer a time-sensitive update.
        return available


@dataclass
class ReceiverB:
    arrivals: dict = field(default_factory=dict)

    def accept(self, slot, seq):
        assert seq not in self.arrivals
        self.arrivals[seq] = slot
        return ("ack", "B", seq)


def traffic(regime, seed):
    rng = Random(seed)
    start, fallback = rng.randrange(32,48), rng.choice(PEERS)
    off, on = RATES[regime]
    states = {}
    for name in PEERS:
        ready = rng.random() < .75
        path = []
        for _ in range(SLOTS):
            path.append(ready)
            if rng.random() < (off if ready else on):
                ready = not ready
        states[name] = tuple(path)
    return start, fallback, states


def run(scenario, method, record=False):
    assert method in METHODS
    start, fallback, states = scenario
    end = start + DOWN
    a, b = SenderA(fallback), ReceiverB()
    relays = {r:Relay(r) for r in PEERS}
    inbox = [[] for _ in range(SLOTS+5)]
    data = [[] for _ in range(SLOTS+5)]
    pending, routes, log = {}, {}, []
    status_count = ack_hops = 0
    for t in range(SLOTS+4):
        arrived = []
        for seq, via in data[t]:
            ack = b.accept(t,seq)
            arrived.append(seq)
            if via == "B":
                inbox[t+1].append(ack)
                ack_hops += 1
            else:
                inbox[t+2].append(ack)
                ack_hops += 2
        if t >= SLOTS:
            continue
        route = a.choose(t, not (start <= t < end), inbox[t])
        routes[t] = route
        if route == "B":
            data[t+1].append((t,"B"))
        else:
            pending[t+1] = (t,route)
        result = ""
        if t in pending:
            seq, agent = pending.pop(t)
            ready = relays[agent].forward(states[agent][t])
            if ready:
                data[t+1].append((seq,agent))
            result = f"{agent} {'accept' if ready else 'busy'} #{seq}"
        published = []
        for r, relay in relays.items():
            msg = relay.publish(method,t,states[r][t])
            if msg:
                inbox[t+1].append(msg)
                status_count += 1
                published.append(f"{r}={int(msg[2])}")
        if record:
            log.append(dict(method=method,slot=t,AB_up=int(t<start or t>=end),
                C_available=int(states["C"][t]),D_available=int(states["D"][t]),
                sent_to_A=" ".join(published),
                A_knows=" ".join(f"{r}={int(v)}" for r,v in a.reports.items()),
                ack_at_A=" ".join(str(v) for k,r,v in inbox[t] if k=="ack"),
                timeout_at_A=t-4 if (t-4 in routes and routes[t-4]!="B" and t-4 not in a.received) else "",
                A_to=route,relay_outcome=result,B_received=" ".join(map(str,arrived))))
    # Only frames born during the outage and due strictly BEFORE repair can count.
    success = [i in b.arrivals and b.arrivals[i]<end for i in range(start,end-2)]
    first = next((i+2 for i,x in enumerate(success) if x), None)
    three = next((i+4 for i in range(len(success)-2) if all(success[i:i+3])), None)
    assert all(b.arrivals[i]-i == (1 if routes[i]=="B" else 2) for i in b.arrivals)
    assert all(routes[i]!="B" for i in range(start,end))
    assert all(i in b.arrivals for i in range(SLOTS) if i<start or i>=end)
    result = dict(first_slots=first if first is not None else DOWN,
        three_slots=three if three is not None else DOWN,unconfirmed=int(three is None),
        eligible=len(success),delivered=sum(success),delivery_pct=100*sum(success)/len(success),
        reports=status_count,ack_hops=ack_hops,control_hops=status_count+ack_hops)
    return result, log


def save(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def demo():
    """A constructed dialogue for inspection, kept out of all statistical results."""
    return 10,"C",{"C":tuple(t<9 or t>=25 for t in range(SLOTS)),
                   "D":tuple(t<25 or t>=39 for t in range(SLOTS))}


def experiment(folder):
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("Please use a new output directory")
    folder.mkdir(parents=True,exist_ok=True)
    logs, rows, summary, paired = [], [], [], []
    keys=("first_slots","three_slots","delivery_pct","reports","ack_hops","control_hops")
    for method in METHODS:
        logs.extend(run(demo(),method,True)[1])
    for idx,regime in enumerate(RATES):
        groups = {m:[] for m in METHODS}
        for i in range(RUNS):
            seed = SEED+idx*10000+i
            tr = traffic(regime,seed)
            for m in METHODS:
                r,_ = run(tr,m)
                row=dict(regime=regime,method=m,seed=seed,down_slot=tr[0],first_choice=tr[1],**r)
                rows.append(row)
                groups[m].append(row)
        for m, records in groups.items():
            row=dict(regime=regime,method=m,trials=RUNS,
                     unconfirmed=sum(x["unconfirmed"] for x in records),
                     **{k:mean(x[k] for x in records) for k in keys})
            print(regime,m,*[round(row[k],3) for k in keys])
            summary.append(row)
            if m=="on_change":
                continue
            for k in keys:
                diff = [a[k]-b[k] for a,b in zip(groups["on_change"],records)]
                d = mean(diff)
                half = 1.96*stdev(diff)/sqrt(RUNS)
                paired.append(dict(regime=regime,reference=m,metric=k,change_minus_ref=d,
                                   low=d-half,high=d+half))
    for name,table in [("trials",rows),("summary",summary),("paired",paired),("dialogue",logs)]:
        save(folder/(name+".csv"),table)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent/"replication")
    experiment(parser.parse_args().out)

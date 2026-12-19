"""Four-gateway uplink failover. Discrete slots and packets; no real-time calibration."""
from dataclasses import dataclass
import numpy as np

G = 4
N = 25             # Bernoulli sources per region
CAP = 8            # packets per healthy uplink and slot
BUFFER = 16        # waiting room incl. service, per queue (two queues per gateway)
FRAME = 4
BYTES = 8          # logical payload per neighbour, unicast, excluding headers
HORIZON = 160
OUTAGE = 64
OBS = 13
KEEP, LEFT, RIGHT, SPLIT, BIG_L, BIG_R = range(6)
MOVES = np.array([0, 3, 3, 6, 6, 6], dtype=np.int16)
# Controller schedules. The heuristic reads the same event-triggered messages as the learner.
PROTOCOLS = ('silent', 'periodic', 'event', 'full')
METHODS = ('local', 'split', 'silent_fit', 'silent', 'periodic', 'event', 'full', 'rule')
SCENARIOS = ('balanced', 'hotspot', 'switch', 'stress')
TRAIN_STEPS = 96

@ dataclass
class Traces:
    arrivals: np.ndarray       # [slot, episode, gateway]
    service: np.ndarray
    start: np.ndarray          # [episode], first failed slot
    failed: np.ndarray
    duration: int

    @ property
    def size(self):
        return self.start.size


def generate(rng, size, scenario='train', fault=True):
    """Draw exogenous randomness once. The policy cannot see the trace, phase or failure ID."""
    training = scenario == 'train'
    if not training and scenario not in SCENARIOS:
        raise ValueError(scenario)
    T, duration = (TRAIN_STEPS, 44) if training else (HORIZON, OUTAGE)
    # Uniform phase relative to the four-slot budget. The training fault has its own duration.
    start = rng.integers(24, 40, size) if training else rng.integers(48, 64, size)
    failed = rng.integers(G, size=size)
    ccw = (failed - 1) % G
    cw = (failed + 1) % G
    sign = rng.choice([-1, 1], size=size)
    if training:
        amplitude = rng.choice([0., .08, .12], p=[.25, .25, .5], size=size)
    else:
        amplitude = np.full(size, 0. if scenario == 'balanced' else .12)
    t = np.arange(T)[:, None]
    # In the unseen switching test, hot/cool neighbours swap after each 16 slots, including pre-fault.
    change = (-1.) ** (t // 16) if scenario in ('switch', 'stress') else np.ones_like(t)
    rates = np.full((T, size, G), .22 if scenario == 'stress' else .18)
    rates[:, np.arange(size), ccw] += change * amplitude * sign
    rates[:, np.arange(size), cw]  -= change * amplitude * sign
    arrivals = rng.binomial(N, rates).astype(np.int16)
    service = np.full_like(arrivals, CAP)
    active = (t >= start) & (t < start + duration)
    if fault:
        service[:, np.arange(size), failed] = np.where(active, 0, CAP)
    return Traces(arrivals, service, start, failed, duration)


def neighbours(x):
    # Receiver i gets i-1's right transfer and i+1's left transfer.
    return x[:, (3, 0, 1, 2)], x[:, (1, 2, 3, 0)]


def transfers(action, ready, t):
    """A packet may be relayed once. Split an odd packet alternately left/right."""
    n = np.minimum(MOVES[action], ready)
    left = np.where((action == LEFT) | (action == BIG_L), n,
                    np.where(action == SPLIT, (n + t % 2) // 2, 0)).astype(np.int16)
    return left, n - left


class Ring:
    """Batched queue simulation. Column i is the full state at gateway i only."""
    def __init__(self, traces, protocol):
        self.tr = traces
        self.t = 0
        self.mode = np.broadcast_to(np.asarray(protocol), (traces.size,))[:, None]
        if not np.all(np.isin(self.mode, PROTOCOLS)):
            raise ValueError(protocol)
        self.local = np.zeros((traces.size, G), dtype=np.int16)
        self.inbox = np.zeros_like(self.local)
        self.relay = np.zeros_like(self.local)
        self.last = np.full_like(self.local, -1)
        self.last_failed = np.zeros_like(self.local, dtype=bool)
        self.last_pressure = np.zeros_like(self.local)
        self.rate = np.full(self.local.shape, 4.5, dtype=np.float32)
        self._observe()

    def _observe(self):
        t = self.t
        self.a = self.tr.arrivals[t]
        self.c = self.tr.service[t]
        self.rate = .75 * self.rate + .25 * self.a
        self.ready = self.local + self.a
        self.relay_ready = self.relay + self.inbox
        backlog = self.local + self.relay_ready
        self.pressure = np.rint(backlog + self.rate - self.c).astype(np.int16)
        # All agents act simultaneously using only previously RECEIVED messages.
        # last == -1 is a missing message; age 0 is reserved exclusively for this case.
        advertised = np.stack((self.last_pressure / 12, self.last_failed,
                               np.where(self.last < 0, 0, np.minimum(t - self.last, 8) / 8)), axis=2)
        L, R = neighbours(advertised)
        local = np.stack((self.local / BUFFER, self.relay_ready / BUFFER, self.a / 10,
                          self.c / CAP, self.rate / 8, self.pressure / 12, self.ready / 12), axis=2)
        self.obs = np.concatenate((local, L, R), axis=2).astype(np.float32)

    def _publish(self):
        # Only one message per sender per four-slot frame for 'event' AND 'periodic'.
        # Messages prepared at t affect decisions at t+1 at the earliest.
        t = self.t
        failed = self.c == 0
        changed = (np.abs(self.pressure - self.last_pressure) >= 3) | (failed != self.last_failed)
        available = self.last < (t // FRAME) * FRAME
        event = available & (changed | (t == 0) | (t % FRAME == FRAME - 1))
        sent = ((self.mode == 'event') & event) | ((self.mode == 'periodic') & (t % FRAME == 0)) | (self.mode == 'full')
        sent = np.broadcast_to(sent, self.local.shape)
        self.last = np.where(sent, t, self.last)
        self.last_pressure = np.where(sent, self.pressure, self.last_pressure)
        self.last_failed = np.where(sent, failed, self.last_failed)
        return sent

    def step(self, actions):
        """Returns team reward and conservation data. FIFO details are replayed independently in metrics.py."""
        L, R = transfers(actions, self.ready, self.t)
        forwarded = L + R
        native = self.ready - forwarded
        relayed = self.relay_ready
        d0, d1 = np.maximum(native - BUFFER, 0), np.maximum(relayed - BUFFER, 0)
        # Drop the newest packets on overflow; serve inbound packets first. No second handoff.
        s1 = np.minimum(relayed - d1, self.c)
        s0 = np.minimum(native - d0, self.c - s1)
        sent = self._publish()
        self.local = native - d0 - s0
        self.relay = relayed - d1 - s1
        self.inbox = R[:, (3, 0, 1, 2)] + L[:, (1, 2, 3, 0)]
        self.t += 1
        cost = self.local + self.relay + forwarded + 8 * (d0 + d1)
        reward = -cost.sum(axis=1).astype(np.float32) / 16
        info = dict(left=L, right=R, drop=d0 + d1, served=s0 + s1, sent=sent,
                    waiting=self.local + self.relay + self.inbox)
        if self.t < self.tr.arrivals.shape[0]:
            self._observe()
        return reward, info


def pressure_rule(env):
    """Non-learning baseline. Avoid known failed exits, dispatch to least-loaded neighbour."""
    x = env.obs
    L = x[:, :, 7] * 12 + x[:, :, 8] * 50
    R = x[:, :, 10] * 12 + x[:, :, 11] * 50
    # Preserve local capacity. Consider offload only when own pressure exceeds spare service.
    excess = env.ready + env.relay_ready - env.c
    small = np.where(L < R, LEFT, RIGHT)
    big = np.where(np.abs(L - R) < 3, SPLIT, np.where(L < R, BIG_L, BIG_R))
    return np.where((excess <= 0) | (env.ready == 0), KEEP, np.where(excess <= 3, small, big))

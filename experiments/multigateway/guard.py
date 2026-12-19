"""Local action restrictions for the follow-up study. No simulator state or future input."""
import numpy as np
from environment import LEFT, RIGHT, SPLIT, BIG_L, BIG_R, MOVES

# Label -> (base policy, evacuate on own failure, exclude announced failed neighbours).
# The silent-fit control can evacuate but never receives neighbour announcements.
FOLLOW_UP = {
    'split':             ('split',      False, False),
    'silent_fit':        ('silent_fit', False, False),
    'silent_fit_guard':  ('silent_fit', True,  True),
    'silent_guard':      ('silent',     True,  True),
    'periodic':          ('periodic',   False, False),
    'periodic_guard':    ('periodic',   True,  True),
    'event':             ('event',      False, False),
    'event_evacuate':    ('event',      True,  False),
    'event_avoid':       ('event',      False, True),
    'event_guard':       ('event',      True,  True),
    'full_guard':        ('full',       True,  True),
}


def select_action(obs, q, evacuate, avoid, reservations=None, soft=False):
    """Restrict the Q argmax, using only local status and previously received reports."""
    if not (evacuate or avoid or reservations is not None):
        return q.argmax(axis=-1)
    allowed = np.ones(q.shape, dtype=bool)
    ready = np.rint(obs[..., 6] * 12).astype(np.int16)
    if avoid or reservations is not None:
        left_live = obs[..., 8] == 0 if avoid else np.ones(obs.shape[:-1], dtype=bool)
        right_live = obs[..., 11] == 0 if avoid else np.ones(obs.shape[:-1], dtype=bool)
        if reservations is not None and not soft:
            # The disabled source may use reserved capacity. Other sources yield to it.
            healthy = obs[..., 3] > 0
            left_live &= ~(healthy & reservations[0])
            right_live &= ~(healthy & reservations[1])
        allowed[..., LEFT] = allowed[..., BIG_L] = left_live
        allowed[..., RIGHT] = allowed[..., BIG_R] = right_live
        allowed[..., SPLIT] = left_live & right_live
    if reservations is not None and soft:
        # Each healthy gateway may send at most three packets to a helping neighbour.
        # SPLIT already dispatches <=3 to either side.
        limit = (obs[..., 3] > 0) & (ready > 3)
        allowed[..., BIG_L] &= ~(limit & reservations[0])
        allowed[..., BIG_R] &= ~(limit & reservations[1])
    if evacuate:
        # When fewer than 4 packets wait, the small actions can also evacuate all of them.
        can_send = np.where(allowed, np.minimum(ready[..., None], MOVES), -1)
        best_volume = can_send.max(axis=-1, keepdims=True)
        failed = obs[..., 3:4] == 0
        allowed &= ~failed | (can_send == best_volume)
    return np.where(allowed, q, -np.inf).argmax(axis=-1)

# A second, distinct test set for the one-bit relay reservation. No further training.
# The final field enables the extra flag, piggybacked on the same control payload.
RESERVATION = {
    'split':             ('split',      False, False, None),
    'silent_fit_guard':  ('silent_fit', True,  True,  None),
    'silent_guard':      ('silent',     True,  True,  None),
    'periodic_guard':    ('periodic',   True,  True,  None),
    'periodic_reserve':  ('periodic',   True,  True,  'hard'),
    'event_guard':       ('event',      True,  True,  None),
    'event_reserve':     ('event',      True,  True,  'hard'),
    'full_reserve':      ('full',       True,  True,  'hard'),
}


def assisting(obs):
    """Send a reservation iff healthy and already informed of an adjacent outage."""
    return (obs[..., 3] > 0) & ((obs[..., 8] > 0) | (obs[..., 11] > 0))


# Locked before the final evaluation. Each output is compared on identical fresh traces.
VALIDATION = {
    'local':             ('local',      False, False, None),
    'split':             ('split',      False, False, None),
    'rule':              ('rule',       False, False, None),
    'silent_fit_guard':  ('silent_fit', True,  True,  None),
    'silent_guard':      ('silent',     True,  True,  None),
    'event':             ('event',      False, False, None),
    'periodic_guard':    ('periodic',   True,  True,  None),
    'event_guard':       ('event',      True,  True,  None),
    'event_reserve':     ('event',      True,  True,  'hard'),
    'periodic_soft':     ('periodic',   True,  True,  'soft'),
    'event_soft':        ('event',      True,  True,  'soft'),
    'full_soft':         ('full',       True,  True,  'soft'),
}

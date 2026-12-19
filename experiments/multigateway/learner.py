"""Small, parameter-shared dueling Double DQN with a value-decomposition (VDN) team loss.
Only NumPy is required. Each gateway executes the same network on its own 13 inputs.
"""
import numpy as np
from environment import G, OBS, MOVES, TRAIN_STEPS, PROTOCOLS, generate, Ring

WIDTH, ACTIONS = 32, len(MOVES)
BATCH, PARALLEL, REPLAY = 64, 32, 32768
GAMMA, LR, TARGET_INTERVAL = .93, .0008, 160
BLOCKS = 80
TRAIN_BASE = 19400


def initialize(rng):
    params = {}
    for name, n_in, n_out in [('h1', OBS, WIDTH), ('h2', WIDTH, WIDTH), ('out', WIDTH, ACTIONS + 1)]:
        scale = np.sqrt(2 / n_in) if name != 'out' else .06
        params[name] = rng.normal(0, scale, (n_in, n_out)).astype(np.float32)
        params[name + '_b'] = np.zeros(n_out, dtype=np.float32)
    return params


def forward(x, p, cache=False):
    a = x.reshape(-1, OBS)
    u = np.maximum(0, a @ p['h1'] + p['h1_b'])
    v = np.maximum(0, u @ p['h2'] + p['h2_b'])
    y = v @ p['out'] + p['out_b']
    q = y[:, :1] + y[:, 1:] - y[:, 1:].mean(1, keepdims=True)
    q = q.reshape(*x.shape[:-1], ACTIONS)
    return (q, (a, u, v)) if cache else q


def team_value(q, actions):
    return np.take_along_axis(q, actions[..., None], axis=-1)[..., 0].sum(axis=1)


def loss_grad(x, act, target, p):
    q, (a, u, v) = forward(x, p, cache=True)
    delta = team_value(q, act) - target
    d = np.clip(delta, -1, 1)
    loss = (d * (delta - .5 * d)).mean()
    # q_i = value_i + advantage_i[a] - mean_action(advantage_i).
    mult = np.repeat(d / len(x), G)
    g = np.empty((len(mult), 1 + ACTIONS), dtype=q.dtype)
    g[:, 0] = mult
    g[:, 1:] = -mult[:, None] / ACTIONS
    g[np.arange(len(mult)), 1 + act.ravel()] += mult
    dv = (g @ p['out'].T) * (v > 0)
    du = (dv @ p['h2'].T) * (u > 0)
    grads = {'out':v.T @ g, 'out_b':g.sum(0), 'h2':u.T @ dv, 'h2_b':dv.sum(0),
           'h1':a.T @ du, 'h1_b':du.sum(0)}
    return float(loss), grads


def train(seed, blocks=BLOCKS, verbose=False, local_only=False):
    rng = np.random.default_rng(seed)
    p = initialize(rng)
    frozen = {k:v.copy() for k, v in p.items()}
    m = {k:np.zeros_like(v) for k, v in p.items()}
    s = {k:np.zeros_like(v) for k, v in p.items()}
    x = np.empty((REPLAY, G, OBS), np.float32)
    nxt = np.zeros_like(x)
    acts = np.empty((REPLAY, G), np.int16)
    rewards = np.empty(REPLAY, np.float32)
    disc = np.empty(REPLAY, np.float32)
    pos = count = updates = 0
    log = []
    for b in range(blocks):
        tr = generate(rng, PARALLEL)
        # Train the same agent on all information regimes. No mode ID or future state is supplied.
        mode = rng.choice(PROTOCOLS, size=PARALLEL)
        env = Ring(tr, "silent" if local_only else mode)
        eps = max(.035, 1 - .965 * b / (.72 * blocks))
        block_reward = block_loss = 0.
        for t in range(TRAIN_STEPS):
            a = forward(env.obs, p).argmax(2)
            a = np.where(rng.random(a.shape) < eps, rng.integers(ACTIONS, size=a.shape), a)
            sl = slice(pos, pos + PARALLEL)
            x[sl] = env.obs
            acts[sl] = a
            r, _ = env.step(a)
            rewards[sl] = r
            block_reward += float(r.mean())
            disc[sl] = GAMMA if t + 1 < TRAIN_STEPS else 0
            nxt[sl] = env.obs if t + 1 < TRAIN_STEPS else 0
            pos = (pos + PARALLEL) % REPLAY
            count = min(REPLAY, count + PARALLEL)
            if count < 1024:
                continue
            ids = rng.integers(count, size=BATCH)
            xn = nxt[ids]
            # Double Q: current policy selects local actions, frozen policy evaluates.
            best = forward(xn, p).argmax(2)
            target = rewards[ids] + disc[ids] * team_value(forward(xn, frozen), best)
            loss, grads = loss_grad(x[ids], acts[ids], target, p)
            block_loss += loss
            updates += 1
            # Adam. Fixed training horizon, no validation on the evaluation set.
            step = LR * np.sqrt(1 - .999**updates) / (1 - .9**updates)
            for k, v in p.items():
                grad = grads[k]
                m[k] = .9 * m[k] + .1 * grad
                s[k] = .999 * s[k] + .001 * grad * grad
                v -= step * m[k] / (np.sqrt(s[k]) + 1e-8)
            if updates % TARGET_INTERVAL == 0:
                frozen = {k:v.copy() for k, v in p.items()}
        log.append(dict(train_seed=seed, block=b + 1, epsilon=eps, updates=updates,
                        reward_per_slot=block_reward / TRAIN_STEPS, loss_per_slot=block_loss / TRAIN_STEPS))
        if not np.isfinite(block_loss):
            raise FloatingPointError(f'non-finite loss at seed {seed}, block {b}')
        if verbose and (b + 1) % 10 == 0:
            print(seed, b + 1, round(log[-1]['reward_per_slot'], 3), round(log[-1]['loss_per_slot'], 4), flush=True)
    return p, log

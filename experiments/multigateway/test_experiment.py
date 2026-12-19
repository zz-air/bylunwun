"""Run with python -m unittest -v. Checks do not require a GPU or downloads."""
import unittest
import numpy as np
from environment import (Ring, G, OBS, CAP, BUFFER, LEFT, BIG_R, KEEP, PROTOCOLS, SCENARIOS,
                         generate, Traces, FRAME, HORIZON, OUTAGE, MOVES)
from learner import initialize, loss_grad
from guard import select_action
from environment import BIG_L, SPLIT
from metrics import packets, execute, summarize, confirmation


class Checks(unittest.TestCase):
    def test_delivery_time_and_blocked_link(self):
        a = np.zeros((8, 1, G), np.int16)
        a[0, 0, 0] = 7
        c = np.full_like(a, CAP)
        c[:4, 0, 0] = 0
        tr = Traces(a, c, np.array([0]), np.array([0]), 4)
        env = Ring(tr, 'event')
        actions = np.zeros((1, G), np.int16)
        record = []
        for t in range(8):
            actions[0, 0] = BIG_R if t == 0 else KEEP
            _, f = env.step(actions)
            record.append(f)
        flows = {k:np.stack([f[k] for f in record]) for k in record[0]}
        self.assertEqual(flows['served'][1, 0, 1], 6)
        self.assertEqual(flows['served'][4, 0, 0], 1)
        n, ok, late, lost, delay = packets(tr, flows, 0)
        self.assertEqual((n.sum(), ok.sum(), late.sum(), lost.sum(), delay.sum()), (7, 6, 1, 0, 17))

    def test_budget_one_step_delay_and_no_leakage(self):
        tr = generate(np.random.default_rng(8), 12, 'stress')
        for mode in PROTOCOLS:
            env = Ring(tr, mode)
            sent = []
            prev_failure = np.zeros_like(env.c, dtype=bool)
            for t in range(HORIZON):
                np.testing.assert_array_equal(env.obs[:, :, 8], np.roll(prev_failure, 1, axis=1))
                np.testing.assert_array_equal(env.obs[:, :, 11], np.roll(prev_failure, -1, axis=1))
                if mode == 'silent':
                    self.assertFalse(env.obs[:, :, 7:].any())
                _, f = env.step(np.zeros_like(env.a))
                prev_failure = np.where(f['sent'], tr.service[t] == 0, prev_failure)
                sent.append(f['sent'])
            expected = {'silent':0, 'periodic':1, 'event':1, 'full':FRAME}[mode]
            self.assertTrue((np.array(sent).reshape(-1, FRAME, tr.size, G).sum(1) == expected).all())

    def test_conservation_and_bounds(self):
        rng = np.random.default_rng(12)
        for scenario in SCENARIOS:
            tr = generate(rng, 8, scenario)
            e = Ring(tr, 'event')
            before = np.zeros(tr.size, dtype=int)
            for t in range(HORIZON):
                _, f = e.step(rng.integers(len(MOVES), size=e.a.shape))
                incoming = tr.arrivals[t].sum(1)
                after = f['waiting'].sum(1)
                np.testing.assert_array_equal(before + incoming, after + (f['served'] + f['drop']).sum(1))
                self.assertTrue(np.all((e.local >= 0) & (e.local <= BUFFER) & (e.relay >= 0) & (e.relay <= BUFFER)))
                self.assertTrue(np.all(f['served'] <= tr.service[t]))
                before = after

    def test_detection_threshold_and_censoring(self):
        n = np.full((OUTAGE - 2, 2), 10)
        good = n - 1
        self.assertEqual(confirmation(n, good), 10)
        good[:3, 1] = 0
        self.assertEqual(confirmation(n, good), 13)
        good[:, 0] = 0
        self.assertIsNone(confirmation(n, good))
        good[-8:] = n[-8:]
        self.assertEqual(confirmation(n, good), OUTAGE)
        self.assertIsNone(confirmation(n, np.zeros_like(n)))

    def test_repair_cannot_count_as_recovery(self):
        tr = generate(np.random.default_rng(5), 3, 'balanced')
        f = execute(tr, 'local', {})
        for i in range(tr.size):
            summary, _ = summarize(tr, f, i)
            self.assertEqual(summary['affected_sla_delivered'], 0)
            self.assertEqual(summary['capped_slots'], OUTAGE)
            self.assertEqual(summary['recovered_pct'], 0)

    def test_no_future_information(self):
        a = generate(np.random.default_rng(18), 4, 'switch')
        b = generate(np.random.default_rng(18), 4, 'switch')
        b.arrivals[68:] = 0
        b.service[68:] = CAP
        p = initialize(np.random.default_rng(20))
        f1, f2 = execute(a, 'event', p), execute(b, 'event', p)
        for key in f1:
            np.testing.assert_array_equal(f1[key][:68], f2[key][:68])

    def test_action_filters(self):
        x = np.zeros((1, G, OBS))
        x[:, :, 3] = 1
        x[:, :, 6] = 7 / 12
        q = np.zeros((1, G, len(MOVES)))
        q[..., BIG_L] = 20
        q[..., LEFT] = 10
        q[..., SPLIT] = 8
        q[..., KEEP] = 6
        x[0, 0, 3] = 0   # disabled; may still use helpers
        x[0, 1, 8] = 1   # left neighbour known to be down
        x[0, 3, 6] = 2 / 12
        heard = (np.ones((1, G), bool), np.zeros((1, G), bool))
        hard = select_action(x, q, True, True, heard)
        soft = select_action(x, q, True, True, heard, soft=True)
        self.assertEqual(hard.tolist(), [[BIG_L, KEEP, KEEP, KEEP]])
        self.assertEqual(soft.tolist(), [[BIG_L, KEEP, LEFT, BIG_L]])
        x[0, 0, 8] = x[0, 0, 11] = 1
        self.assertEqual(select_action(x, q, True, True)[0, 0], KEEP)
        # No failure and no signal must reproduce the ungated policy.
        self.assertTrue(np.array_equal(select_action(x, q, False, False), q.argmax(-1)))

    def test_interaction_latency_and_release(self):
        # Under full messaging it takes one slot for a request and two for helper notices.
        a = np.full((12, 1, G), 5, np.int16)
        c = np.full_like(a, CAP)
        c[2:7, 0, 0] = 0
        tr = Traces(a, c, np.array([2]), np.array([0]), 5)
        p = initialize(np.random.default_rng(91))
        f = execute(tr, 'full', p, True, True, 'soft')
        self.assertFalse(f['ask_left'][:3].any())
        self.assertTrue(f['ask_left'][3:8, 0, 1].all())
        self.assertFalse(f['ask_left'][8:].any())
        self.assertFalse(f['help_left'][:4].any())
        self.assertTrue(f['help_left'][4:9, 0, 2].all())
        self.assertTrue(f['help_right'][4:9, 0, 2].all())
        self.assertFalse(f['help_left'][9:].any())
        self.assertFalse(f['left'][3:8, 0, 1].any())
        self.assertFalse(f['right'][3:8, 0, 3].any())
        self.assertTrue((f['left'][4:9, 0, 2] <= 3).all())
        self.assertTrue((f['right'][4:9, 0, 2] <= 3).all())

    def test_budget_and_priority(self):
        tr = generate(np.random.default_rng(19), 6, 'stress')
        p = initialize(np.random.default_rng(25))
        for mode in ('event', 'periodic', 'full'):
            for flag in (None, 'hard', 'soft'):
                f = execute(tr, mode, p, True, True, flag)
                budget = FRAME if mode == 'full' else 1
                self.assertTrue((f['sent'].reshape(-1, FRAME, tr.size, G).sum(1) == budget).all())
                down = tr.service == 0
                carried = f['left'] + f['right']
                self.assertTrue((carried[down] >= np.minimum(6, tr.arrivals[down])).all())
                if flag:
                    self.assertFalse((f['help_sent'] & ~f['sent']).any())
                    for side in ['left', 'right']:
                        self.assertFalse(f[side][f['ask_'+side]].any())
                        busy = f['help_'+side] & ~down
                        self.assertTrue((f[side][busy] <= (3 if flag == 'soft' else 0)).all())

    def test_gradient_finite_difference(self):
        rng = np.random.default_rng(2)
        p = {k:v.astype(float) for k, v in initialize(rng).items()}
        x = rng.normal(size=(6, G, OBS)); ac = rng.integers(len(MOVES), size=(6, G)); y = rng.normal(size=6)
        _, g = loss_grad(x, ac, y, p)
        for name, arr in p.items():
            idx = np.unravel_index(np.argmax(np.abs(g[name])), arr.shape)
            h = 1.e-6
            arr[idx] += h
            a = loss_grad(x, ac, y, p)[0]
            arr[idx] -= 2 * h
            b = loss_grad(x, ac, y, p)[0]
            arr[idx] += h
            self.assertAlmostEqual((a - b) / (2 * h), g[name][idx], places=5)


if __name__ == '__main__':
    unittest.main()

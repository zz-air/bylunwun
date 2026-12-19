import unittest
from agents import SLOTS, DOWN, METHODS, PEERS, run, traffic, demo


class Tests(unittest.TestCase):
    def test_receipt_and_timeout(self):
        _, h = run(demo(), "on_change", True)
        self.assertEqual(h[9]["sent_to_A"], "C=0")
        self.assertEqual(h[9]["A_knows"], "C=1 D=1")
        self.assertEqual(h[10]["A_knows"], "C=0 D=1")
        self.assertEqual(h[10]["A_to"], "D")
        self.assertEqual(h[11]["relay_outcome"], "D accept #10")
        self.assertEqual(h[12]["B_received"], "10")
        self.assertEqual(h[14]["ack_at_A"], "10")
        _, h = run(demo(), "ack_only", True)
        self.assertEqual(h[13]["A_to"], "C")
        self.assertEqual(h[14]["timeout_at_A"], 10)
        self.assertEqual(h[14]["A_to"], "D")
        self.assertEqual(h[16]["B_received"], "14")

    def test_all_open(self):
        tr = (33,"D",{k:(True,)*SLOTS for k in PEERS})
        for m in METHODS:
            r,_ = run(tr,m)
            self.assertEqual(r["first_slots"],2)
            self.assertEqual(r["three_slots"],4)
            self.assertEqual(r["delivery_pct"],100)
            self.assertEqual(r["reports"],{"ack_only":0,"periodic":72,"on_change":2}[m])
            self.assertEqual(r["ack_hops"],SLOTS + DOWN)

    def test_both_busy_never_recovers_before_repair(self):
        tr = (35,"C",{k:(False,)*SLOTS for k in PEERS})
        for m in METHODS:
            r,_ = run(tr,m)
            self.assertEqual(r["delivery_pct"],0)
            self.assertEqual(r["unconfirmed"],1)
            self.assertEqual(r["three_slots"],DOWN)
            self.assertEqual(r["ack_hops"],SLOTS - DOWN)

    def test_no_future_state_used_by_a(self):
        tr = traffic("slow",37)
        changed = {k:tuple(not v if i>=50 else v for i,v in enumerate(seq))
                   for k,seq in tr[2].items()}
        for m in METHODS:
            _, before = run(tr,m,True)
            _, after = run((*tr[:2],changed),m,True)
            for i in range(51):
                self.assertEqual(before[i]["A_to"],after[i]["A_to"])
                self.assertEqual(before[i]["A_knows"],after[i]["A_knows"])

    def test_same_trace_and_only_eligible_arrivals(self):
        for region in ("slow","fast"):
            tr = traffic(region,123)
            for m in METHODS:
                stats,h = run(tr,m,True)
                first = tr[0]
                limit = first+DOWN
                seq = {int(row["B_received"]) for row in h[:limit] if row["B_received"]!=""}
                self.assertEqual(stats["delivered"],len(set(range(first,limit-2)) & seq))
                self.assertEqual(stats["eligible"],62)
                self.assertEqual(stats["control_hops"],stats["reports"]+stats["ack_hops"])
                self.assertEqual(tr,traffic(region,123))


if __name__ == "__main__":
    unittest.main()

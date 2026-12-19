"""Refresh the offline demonstration from the first validation episode. No server needed."""
from pathlib import Path
import csv
import json
import numpy as np
from environment import Traces, OUTAGE
from metrics import packets, confirmation, WINDOW, DEADLINE

HERE = Path(__file__).resolve().parent
DATA = HERE / 'results' / 'validation'
HTML = HERE / 'replay.html'
METHODS = ('event_soft', 'periodic_soft', 'event_reserve')
KEYS = ('arrivals', 'capacity', 'left', 'right', 'sent', 'waiting', 'served', 'drop',
        'ask_left', 'ask_right', 'help_left', 'help_right', 'help_sent')


def read_csv(name):
    with (DATA / name).open(encoding='utf-8', newline='') as fp:
        yield from csv.DictReader(fp)


def window_rates(records, sample):
    """Compute on-time rates from the recorded transfers, without reading future policy state."""
    source = np.asarray(records, dtype=np.int32).reshape(160, 1, 4, len(KEYS))
    column = {k: source[..., j] for j, k in enumerate(KEYS)}
    start, area = sample['fault_slot'], sample['failed_gw']
    tr = Traces(column['arrivals'], column['capacity'], np.array([start]), np.array([area]), OUTAGE)
    born, timely, *_ = packets(tr, column, 0)
    def eligible(x):
        x = x[start:start + OUTAGE - DEADLINE + 1, :]
        return np.column_stack((x[:, area], x.sum(axis=1)))
    n, ok = eligible(born), eligible(timely)
    assert confirmation(n, ok) == sample['confirm_slot']
    return [[int(ok[j:j+WINDOW, i].sum()), int(n[j:j+WINDOW, i].sum())]
            for j in range(len(n) - WINDOW + 1) for i in range(2)]


def build():
    data = {'fields': KEYS, 'sample': {}, 'runs': {m: [] for m in METHODS}}
    for row in read_csv('episodes.csv'):
        if (row['scenario'] == 'stress' and row['method'] in METHODS
                and row['train_seed'] == '19400' and row['episode'] == '0'):
            data['sample'][row['method']] = {
                k: int(row[k]) for k in ('fault_slot', 'failed_gw', 'notice_slots',
                                         'first_help_slots', 'both_help_slots', 'confirm_slot')
            }
            assert row['test_seed'] == '1064000' and row['failed_gw'] == '0'
    for row in read_csv('example.csv'):
        if row['method'] not in METHODS:
            continue
        rec = data['runs'][row['method']]
        assert len(rec) == 4 * int(row['slot']) + int(row['gw'])
        rec.append([int(row[k]) for k in KEYS])
    assert len(data['sample']) == 3
    assert all(len(data['runs'][k]) == 160 * 4 for k in METHODS)
    assert all(data['sample'][k]['fault_slot'] == 54 for k in METHODS)
    data['windows'] = {k: window_rates(data['runs'][k], data['sample'][k]) for k in METHODS}
    html = HTML.read_text(encoding='utf-8')
    begin = '<script id="trace" type="application/json">'
    before, rest = html.split(begin, 1)
    _, after = rest.split('</script>', 1)
    payload = json.dumps(data, separators=(',', ':'), ensure_ascii=True)
    HTML.write_text(before + begin + payload + '</script>' + after, encoding='utf-8')


if __name__ == '__main__':
    build()

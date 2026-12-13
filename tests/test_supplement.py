import csv
import json
import math
import statistics
from pathlib import Path

import supplement


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'


def rows(name):
    with (RESULTS / name).open(encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def test_supplement_scores_and_inputs():
    cases = supplement.prepare()
    metrics = json.loads((RESULTS / 'supplement/metrics.json').read_text())
    exports = json.loads((ROOT / 'astrf/configs/manifests/supplement_weights.json').read_text())
    stages = rows('supplement/training.csv')
    runs = rows('supplement/per_seed.csv')
    assert len(stages) == 27 and len(metrics) == len(runs) == 30
    assert len(exports) == 18
    names = {'ASTRF-L': 'lite', 'EDSR': 'edsr', 'Ridge-Linear': 'ridge'}
    for row in runs:
        f, seed = int(row['train_pct']), int(row['seed'])
        method = names[row['method']]
        key = f'{method}_f{f:03d}_s{seed}'
        record = metrics[key]
        _, prior, case = cases[f, seed]
        assert record['split'] == 'test'
        assert record['indices_sha256'] == case.indices_sha256
        assert record['sha256'] == row['sha256']
        if method == 'ridge':
            assert prior.stem == record['sha256']
        else:
            assert exports[key]['original_sha256'] == record['sha256']
            assert any(s['run'] == key and s['checkpoint_sha256'] == record['sha256'] for s in stages)
        for column, tag in [('overall_db', 'overall'), ('anchors_db', 'pilot_anchor_aggregate'),
                            ('interpolation_db', 'interpolation_q1_q2'),
                            ('extrapolation_db', 'extrapolation_q4_q5')]:
            metric = record['metrics'][tag]
            assert metric['sample_count'] == 9000
            assert math.isclose(10 * math.log10(metric['nmse_linear']), float(row[column]), abs_tol=1e-10)


def test_combined_table():
    table = rows('training_fraction_all.csv')
    runs = rows('supplement/per_seed.csv')
    assert len(table) == 24
    assert {(row['method'], int(row['train_pct'])) for row in table} == {
        (m, f) for m in ('ASTRF-D','ASTRF-P','ASTRF-L','EDSR','LPAN','Ridge-Linear')
        for f in (10,25,50,100)}
    for row in table:
        values = [r for r in runs if (r['method'], r['train_pct']) == (row['method'], row['train_pct'])]
        if values:
            assert len(values) == 3 and {r['seed'] for r in values} == {'123','456','789'}
            scores = [float(r['overall_db']) for r in values]
            assert abs(statistics.mean(scores) - float(row['mean_db'])) < 1e-12
            assert abs(statistics.stdev(scores) - float(row['sample_sd_db'])) < 1e-12
        else:
            matches = [r for r in rows(row['source']) if r['method'] == row['method']
                       and r.get('train_pct','100') == row['train_pct'] and r.get('metric','Overall') == 'Overall']
            assert len(matches) == 1
            source = matches[0]
            assert source.get('mean_db', source.get('mean_nmse_db')) == row['mean_db']
            assert source['sample_sd_db'] == row['sample_sd_db']

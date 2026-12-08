"""Recompute global Moran statistics from the released province counts and graph edges."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyproj
from pyproj import Geod

SEED, B, BLOCK = 20261201, 99_999, 512
MATRICES = ('K3', 'K4', 'K6', 'ID4', 'IDall')
METRICS = ('records', 'links', 'links_minus_records')
NAMES = ('spatial_province_weights.csv', 'spatial_graph_edges.csv', 'spatial_counting_metrics.csv')


def read_inputs(source):
    if source.is_dir():
        data = {n: (source/n).read_bytes() for n in NAMES}
    else:
        with ZipFile(source) as archive:
            data = {n: archive.read(n) for n in NAMES}
    rows = [list(csv.DictReader(io.StringIO(data[n].decode('utf-8-sig')))) for n in NAMES]
    return *rows, {n: hashlib.sha256(b).hexdigest() for n, b in data.items()}


def make_matrices(frame, edges):
    n = len(frame)
    ids = [r['province_code'] for r in frame]
    where = {code: i for i, code in enumerate(ids)}
    lon, lat = [np.array([float(r[key]) for r in frame]) for key in ('anchor_lon', 'anchor_lat')]
    _, _, metres = Geod(ellps='WGS84').inv(np.repeat(lon,n),np.repeat(lat,n),np.tile(lon,n),np.tile(lat,n))
    km = metres.reshape(n,n) / 1000
    np.fill_diagonal(km, np.inf)
    assert np.all(km > 0) and np.allclose(km, km.T)
    ws = []
    for k in (3, 4, 6):
        order = np.argsort(km, axis=1, kind='stable')[:, :k]
        adj = np.zeros((n,n), dtype=bool)
        adj[np.arange(n)[:,None], order] = True
        adj = adj | adj.T
        w = adj / adj.sum(axis=1, keepdims=True)
        archived = np.zeros_like(w)
        for edge in edges:
            if int(edge['k']) == k:
                i, j = where[edge['origin']], where[edge['destination']]
                assert abs(km[i,j] - float(edge['distance_km'])) < 1e-7
                archived[i,j] = float(edge['weight'])
        np.testing.assert_allclose(w, archived, atol=1e-14, rtol=0)
        ws.append(archived)
    inv = 1/km
    for raw in (inv * (ws[1] > 0), inv):
        ws.append(raw / raw.sum(axis=1, keepdims=True))
    assert all(np.allclose(w.sum(axis=1), 1) and not np.any(w.diagonal()) for w in ws)
    return ws, ids, km


def scores(deviations, w):
    return ((deviations @ w) * deviations).sum(axis=-1) / np.square(deviations).sum(axis=-1) * len(w)/w.sum()


def permutations(z, ws):
    n = z.shape[1]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED,n])))
    simulations = np.empty((B,len(ws),3))
    for first in range(0, B, BLOCK):
        last = min(first + BLOCK, B)
        perm = rng.permuted(np.broadcast_to(np.arange(n), (last-first,n)), axis=1)
        rows, links = z[0,perm], z[1,perm]
        for j, w in enumerate(ws):
            a, b = scores(rows,w), scores(links,w)
            simulations[first:last,j] = np.column_stack((a,b,b-a))
    return simulations


def components(support, observed, matrix_names):
    y = observed[:len(matrix_names), :2].T
    grand = y.mean()
    rule, matrix = y.mean(axis=1), y.mean(axis=0)
    ss = np.array([y.shape[1]*np.sum((rule-grand)**2), 2*np.sum((matrix-grand)**2),
                   np.sum((y-rule[:,None]-matrix[None,:]+grand)**2)])
    total = np.sum((y-grand)**2)
    np.testing.assert_allclose(total, ss.sum(), rtol=1e-12)
    out = dict(frame=support, matrices=' '.join(matrix_names), configurations=y.size, total_ss=total)
    for name, value in zip(('rule','matrix','interaction'), ss):
        out[name+'_ss'] = value
        out[name+'_pct'] = 100*value/total
    delta = y[1]-y[0]
    return dict(out, record_range=np.ptp(y[0]), link_range=np.ptp(y[1]), min_delta=delta.min(), max_delta=delta.max())


def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(source, out):
    provinces, edges, original, hashes = read_inputs(source)
    tests, decomposition, weight_edges = [], [], []
    for support, n in (('all_31',31),('represented_26',26)):
        frame = sorted((r for r in provinces if n == 31 or int(r['combined_subitems']) > 0),
                       key=lambda r: r['province_code'])
        counts = np.array([[int(r[key]) for r in frame] for key in ('added_subitems','added_links')])
        assert len(frame) == n and list(counts.sum(axis=1)) == [35,21]
        z = counts - counts.mean(axis=1,keepdims=True)
        ws, ids, km = make_matrices(frame, [e for e in edges if e['support'] == support])
        observed = np.array([scores(z,w) for w in ws])
        observed = np.column_stack((observed,observed[:,1]-observed[:,0]))
        baseline = next(r for r in original if (r['support'],r['scenario'],r['phase']) == (support,'weaving','added'))
        for j,k in enumerate((3,4,6)):
            expected = [float(baseline[f'I_{col}_k{k}']) for col in ('subitems','links','change')]
            np.testing.assert_allclose(observed[j],expected,atol=1e-12,rtol=0)
        sims = permutations(z,ws)
        centers = np.array([-1/(n-1),-1/(n-1),0.])
        for j,(matrix,w) in enumerate(zip(MATRICES,ws)):
            for i,l in zip(*np.nonzero(w)):
                weight_edges.append(dict(frame=support,matrix=matrix,origin=ids[i],destination=ids[l],
                                         distance_km=km[i,l],weight=w[i,l]))
            for m,metric in enumerate(METRICS):
                v, vals, e = observed[j,m], sims[:,j,m], centers[m]
                exceedances = int(np.count_nonzero(np.abs(vals-e) >= abs(v-e)-1e-12))
                p = (1+exceedances)/(B+1)
                qlo,qhi = np.quantile(vals,[.025,.975])
                tests.append(dict(frame=support,n=n,matrix=matrix,undirected_edges=np.count_nonzero(w)//2,
                                  statistic=metric,observed=v,null_expectation=e,null_mean=vals.mean(),
                                  null_q025=qlo,null_q975=qhi,permutations=B,exceedances=exceedances,
                                  p_two_sided=p,mc_se=np.sqrt(p*(1-p)/B)))
        decomposition.extend(components(support,observed,names) for names in (MATRICES[:3],MATRICES))
    ranked = sorted(tests,key=lambda r:r['p_two_sided'])
    bound = 0.
    for rank,row in enumerate(ranked):
        bound = max(bound,min(1.,(len(ranked)-rank)*row['p_two_sided']))
        row['p_holm_30'] = bound
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'moran_permutation_tests.csv',tests)
    write_csv(out/'moran_weight_edges.csv',weight_edges)
    write_csv(out/'moran_design_decomposition.csv',decomposition)
    info = dict(input_sha256=hashes, numpy=np.__version__, pyproj=pyproj.__version__, seed=SEED,
                generator='PCG64(SeedSequence([seed, frame size]))', permutations=B, batch_size=BLOCK,
                phase='weaving, added', column_order=list(METRICS), matrices=list(MATRICES),
                randomization='Permute paired provincial count vectors across labels within each fixed frame; reuse permutations across matrices.',
                two_sided='(1 + count(abs(simulation - expectation) >= abs(observed - expectation) - 1e-12)) / (B+1)',
                adjustment='Holm step-down across all 30 two-sided tests; alpha = 0.05.',
                paired_contrast='Links minus records. Null is joint random placement of observed pairs; this is not a test of rule equivalence.',
                design='Equal weight per setting. Partition the sum of squared deviations of observed I on each fixed rule-by-matrix grid.',
                original_12_individual_I_reproduced=True)
    (out/'moran_randomization_settings.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    for row in tests:
        if row['frame']=='all_31' and row['matrix']=='K4':
            print(row['statistic'], row['observed'], row['p_two_sided'], row['p_holm_30'])
    print('Tests:',len(tests),'p range:',min(r['p_two_sided'] for r in tests),max(r['p_two_sided'] for r in tests))
    for r in decomposition:
        print(r['frame'],r['matrices'],*[round(r[k],5) for k in ('rule_pct','matrix_pct','interaction_pct','min_delta','max_delta')])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Supplementary_Data.zip or the extracted directory')
    parser.add_argument('--out', type=Path, required=True, help='Output directory for the permutation results')
    args = parser.parse_args()
    analyze(args.source,args.out)

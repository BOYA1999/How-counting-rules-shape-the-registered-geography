"""Check record-to-link assignments and replay permutation tails by summing graph edges."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def verify(source, output):
    def read_input(name):
        if source.is_dir():
            raw = (source/name).read_bytes()
        else:
            with ZipFile(source) as z:
                raw = z.read(name)
        return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))

    def read_results(name):
        with (output/name).open(encoding='utf-8') as f:
            return list(csv.DictReader(f))

    candidates = read_input('national_coded_candidates.csv')
    assert len(candidates) == len({r['record_id'] for r in candidates})
    retained = [r for r in candidates if r['study_class'] != 'excluded']
    key = lambda r: (r['code'],r['province'])
    baseline = {key(r) for r in retained if r['entry_type']=='new'}
    extension = sorted((r for r in retained if r['entry_type']=='extension'),
                       key=lambda r: (int(r['year']), r['record_id']))
    multiplicity = Counter(key(r) for r in extension)
    provinces = sorted(read_input('spatial_province_weights.csv'),key=lambda r:r['province_code'])
    codes = {r['province']:r['province_code'] for r in provinces}
    seen, ledger = set(), []
    for r in extension:
        pair = key(r)
        status = ('original_pair' if pair in baseline else
                  'repeat_on_new_pair' if pair in seen else 'first_on_new_pair')
        ledger.append(dict(record_id=r['record_id'],project_code=r['code'],year=r['year'],batch=r['batch'],
                           province=r['province'],province_code=codes[r['province']],
                           extension_rows_on_pair=multiplicity[pair],accounting_status=status,
                           added_link_credit=int(status=='first_on_new_pair'),official_detail_url=r['official_detail_url']))
        seen.add(pair)
    flags = Counter(r['accounting_status'] for r in ledger)
    assert len(retained)==86 and len(ledger)==35 and flags==dict(original_pair=8,first_on_new_pair=21,repeat_on_new_pair=6)
    with (output/'extension_link_audit.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(ledger[0]))
        writer.writeheader()
        writer.writerows(ledger)
    for r in provinces:
        records = [x for x in ledger if x['province_code']==r['province_code']]
        assert len(records)==int(r['added_subitems'])
        assert sum(x['accounting_status']!='original_pair' for x in records)==int(r['new_link_subitems'])
        assert sum(x['added_link_credit'] for x in records)==int(r['added_links'])

    tests = read_results('moran_permutation_tests.csv')
    edges = read_results('moran_weight_edges.csv')
    settings = json.loads((output/'moran_randomization_settings.json').read_text('utf-8'))
    b = settings['permutations']
    for label,n in (('all_31',31),('represented_26',26)):
        data = [r for r in provinces if n == 31 or int(r['combined_subitems'])>0]
        idx = {r['province_code']:i for i,r in enumerate(data)}
        array = np.array([[int(r[col]) for r in data] for col in ('added_subitems','added_links')],dtype=float)
        array -= array.mean(axis=1,keepdims=True)
        denominators = (array**2).sum(axis=1)
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([settings['seed'],n])))
        order = rng.permuted(np.broadcast_to(np.arange(n),(b,n)),axis=1)
        for matrix in settings['matrices']:
            directed = {(idx[r['origin']],idx[r['destination']]):float(r['weight']) for r in edges
                        if r['frame']==label and r['matrix']==matrix}
            pairs = [(i,j,weight+directed[j,i]) for (i,j),weight in directed.items() if i<j]
            i,j,w = (np.array(column) for column in zip(*pairs))
            assert np.isclose(w.sum(),n)
            def edge_sums(ordering):
                a, c = [((attr[ordering[:,i]]*attr[ordering[:,j]]) @ w)/den for attr,den in zip(array,denominators)]
                return np.column_stack((a,c,c-a))
            obs = edge_sums(np.arange(n)[None,:])[0]
            expected = np.array([-1/(n-1),-1/(n-1),0.])
            tails = np.zeros(3,dtype=int)
            for start in range(0,b,512):
                val = edge_sums(order[start:start+512])
                tails += (abs(val-expected) >= abs(obs-expected)-1e-12).sum(axis=0)
            rows = [r for r in tests if r['frame']==label and r['matrix']==matrix]
            assert [r['statistic'] for r in rows]==['records','links','links_minus_records']
            np.testing.assert_allclose(obs,[float(r['observed']) for r in rows],atol=1e-12,rtol=0)
            np.testing.assert_array_equal(tails,[int(r['exceedances']) for r in rows])
            np.testing.assert_allclose((tails+1)/(b+1),[float(r['p_two_sided']) for r in rows],rtol=0,atol=1e-14)
    ranked = sorted(tests,key=lambda r:float(r['p_two_sided']))
    holm = np.minimum(1.,np.maximum.accumulate([float(r['p_two_sided'])*(len(ranked)-i) for i,r in enumerate(ranked)]))
    np.testing.assert_allclose(holm,[float(r['p_holm_30']) for r in ranked],rtol=0,atol=1e-14)
    for row in read_results('moran_design_decomposition.csv'):
        codes = row['matrices'].split()
        y = np.array([[float(next(r['observed'] for r in tests if r['frame']==row['frame'] and
                                  r['matrix']==m and r['statistic']==s)) for m in codes] for s in ('records','links')])
        # Orthogonal least-squares projections supply an independent decomposition.
        rule = np.repeat([0.,1.],len(codes))
        dummies = np.tile(np.eye(len(codes)),(2,1))
        def residual(design):
            coef = np.linalg.lstsq(design,y.ravel(),rcond=None)[0]
            return np.square(y.ravel()-design@coef).sum()
        tss = np.square(y-y.mean()).sum()
        components = [tss-residual(np.c_[np.ones(y.size),rule]),tss-residual(dummies),
                      residual(np.column_stack([dummies,rule]))]
        np.testing.assert_allclose(100*np.array(components)/tss,
                                  [float(row[k+'_pct']) for k in ('rule','matrix','interaction')],atol=1e-8,rtol=0)
    print(f'{len(retained)} retained IDs, {len(ledger)} extensions, {dict(flags)}, 31 province profiles verified.')
    print(f'All 30 observed statistics, {b} random allocations per frame, tail counts, adjusted p-values and four design partitions verified.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Supplementary_Data.zip or the extracted directory')
    parser.add_argument('--out', type=Path, required=True, help='Result directory first populated by moran_randomization.py')
    args=parser.parse_args()
    verify(args.source,args.out)

"""Recount the weaving cohort using only the candidate rows and province anchors
from Supplementary_Data.zip. Rebuild the three neighbour graphs on each frame.
"""
import argparse
import csv
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from analyze_spatial_weights import EA, PHASES, compare, graph, profiles


def read_rows(source, name):
    if source.is_dir():
        data = (source / name).read_bytes()
    else:
        with ZipFile(source) as archive:
            data = archive.read(name)
    return list(csv.DictReader(StringIO(data.decode('utf-8-sig'))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Supplementary_Data.zip or the extracted directory')
    parser.add_argument('--out', type=Path, required=True, help='Directory for weaving_spatial_metrics.csv')
    args = parser.parse_args()
    candidates = read_rows(args.source, 'national_coded_candidates.csv')
    retained = [r for r in candidates if r['study_class'] != 'excluded']
    frame = []
    for row in read_rows(args.source, 'spatial_province_weights.csv'):
        frame.append(dict(province_code=row['province_code'], province=row['province'],
                          anchor_lon=float(row['anchor_lon']), anchor_lat=float(row['anchor_lat'])))
    counts = profiles(retained, frame)
    active = {row['province_code'] for row in counts if row['combined_subitems']}
    results = []
    for name, units in [('all_31', frame),
                        ('represented_26', [r for r in frame if r['province_code'] in active])]:
        codes = {r['province_code'] for r in units}
        rows = [row for row in counts if row['province_code'] in codes]
        networks = {k: graph(units, k)[0] for k in (3, 4, 6)}
        centres = np.array([EA.transform(r['anchor_lon'], r['anchor_lat']) for r in units])
        for phase in PHASES:
            results.append(compare('weaving', phase, rows, centres, networks, name))

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'weaving_spatial_metrics.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)


if __name__ == '__main__':
    main()

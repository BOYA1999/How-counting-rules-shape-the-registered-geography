"""Match extension records to applicant points and compare weighted kernel densities.

Supply Supplementary_Data.zip (or its extracted tables), the Guo et al. point
shapefile with its sidecars (DOI 10.3974/geodb.2021.12.01.V1), and qgis_process.
The calculation uses QGIS 3.44.15's scaled quartic kernel on a 10 km grid.
"""
import argparse
import csv
import math
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import unicodedata
from zipfile import ZipFile

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS
import rasterio


PROJECTION = CRS.from_proj4(
    '+proj=aea +lat_0=0 +lat_1=25 +lat_2=47 +lon_0=105 +datum=WGS84 +units=m +type=crs'
)
CELL_M = 10_000


def canonical(text):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', str(text))).upper()


def join_keys(table, fields):
    return list(zip(*(table[field].map(canonical) for field in fields)))


def read_table(source, name):
    if source.is_dir():
        return pd.read_csv(source / name)
    with ZipFile(source) as archive, archive.open(name) as stream:
        return pd.read_csv(stream)


def weighted_points(source, point_path):
    counts = read_table(source, 'spatial_province_weights.csv')
    candidates = read_table(source, 'national_coded_candidates.csv')
    retained = candidates[candidates.study_class.ne('excluded')].copy()
    initial = retained[retained.entry_type.eq('new')]
    original = set(zip(initial.code, initial.province))
    records = retained[retained.entry_type.eq('extension')].reset_index(drop=True)
    records['key'] = join_keys(records, ('code', 'year', 'project_name', 'applicant'))

    locations = gpd.read_file(point_path)
    assert len(locations) == 3610 and locations.crs.to_epsg() == 4024
    locations['source_row'] = locations.index
    locations['Time'] = locations.Time.astype(int)
    locations = locations[locations.Type_CN.eq('扩展项目')].copy()
    locations['key'] = join_keys(locations, ('Proj_num', 'Time', 'Name_CN', 'Place_CN'))
    locations = locations[locations.key.isin(records.key)]
    found = records.merge(locations[['key', 'source_row', 'geometry']], on='key', how='left',
                          validate='one_to_one')
    assert len(retained) == 86 and len(found) == 35 and found.geometry.notna().all()
    assert found.source_row.is_unique
    found = gpd.GeoDataFrame(found, geometry='geometry', crs=locations.crs)
    found['new_link'] = [(code, place) not in original for code, place in zip(found.code, found.province)]
    new = found[found.new_link]
    multiplicity = new.groupby(['code', 'province']).record_id.transform('size')
    link_count = len(new.drop_duplicates(['code', 'province']))
    assert link_count == 21 and len(new) == 27
    found['link_size'] = 0
    found.loc[new.index, 'link_size'] = multiplicity
    found['w_rows'] = 100.0 / len(found)
    found['w_links'] = 0.0
    found.loc[new.index, 'w_links'] = 100.0 / (link_count * multiplicity)
    observed = found.groupby('province').w_rows.sum().reindex(counts.province, fill_value=0)
    assert np.allclose(observed, counts.added_subitems_share_pct)
    observed = found.groupby('province').w_links.sum().reindex(counts.province, fill_value=0)
    assert np.allclose(observed, counts.added_links_share_pct)

    points = found.to_crs(PROJECTION)
    xy = np.column_stack((points.geometry.x, points.geometry.y))
    distance = np.linalg.norm(xy - xy.mean(axis=0), axis=1)
    rule = 0.9 * min(np.sqrt(np.mean(distance**2)), np.median(distance) / np.sqrt(np.log(2)))
    radius_m = round(rule * len(points)**(-0.2) / 1000) * 1000
    radii = {name: round(radius_m * factor / 1000) * 1000
             for name, factor in [('narrow', 0.75), ('main', 1), ('wide', 1.25)]}

    return points, radii


AREA_M2 = 100_000 * 1_000_000


def heatmap(qgis, points, field, radius, cell, output):
    cmd = [str(qgis), 'run', 'qgis:heatmapkerneldensityestimation',
           f'--INPUT={points}', f'--WEIGHT_FIELD={field}', f'--RADIUS={radius}',
           f'--PIXEL_SIZE={cell}', '--KERNEL=0', '--OUTPUT_VALUE=1', f'--OUTPUT={output}']
    result = subprocess.run(cmd, capture_output=True, encoding='utf-8', errors='replace')
    if result.returncode:
        raise RuntimeError(f'QGIS failed for {field} (radius {radius} m)\n{result.stdout}\n{result.stderr}')
    with rasterio.open(output) as dataset:
        return dataset.read(1, masked=True).filled(0).astype(float) * AREA_M2, dataset.profile


def reference_density(points, shape, affine, radius):
    x = affine.c + affine.a * (np.arange(shape[1])[None, :] + 0.5)
    y = affine.f + affine.e * (np.arange(shape[0])[:, None] + 0.5)
    surface = np.zeros((2, *shape))
    for row in points.itertuples():
        r2 = ((x - row.geometry.x)**2 + (y - row.geometry.y)**2) / radius**2
        kernel = np.maximum(1 - r2, 0)**2 * (3 * AREA_M2 / (math.pi * radius**2))
        surface[0] += row.w_rows * kernel
        surface[1] += row.w_links * kernel
    return surface


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Supplementary_Data.zip or its extracted tables')
    parser.add_argument('--points', type=Path, required=True, help='IhChina_2006-2021.shp with its sidecars')
    parser.add_argument('--qgis', required=True, help='QGIS processing executable or launcher')
    parser.add_argument('--out', type=Path, required=True, help='Directory for the bandwidth sensitivity table')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    matched, radii = weighted_points(args.source, args.points)
    metrics = []
    cell = CELL_M
    with TemporaryDirectory(prefix='kde_', dir=args.out) as tmp:
        point_path = Path(tmp) / 'extension_points.shp'
        matched[['record_id', 'w_rows', 'w_links', 'geometry']].to_file(point_path)
        points = gpd.read_file(point_path)
        for scenario, radius in radii.items():
            a, profile = heatmap(args.qgis, point_path, 'w_rows', radius, cell, Path(tmp) / 'a.tif')
            b, other = heatmap(args.qgis, point_path, 'w_links', radius, cell, Path(tmp) / 'b.tif')
            assert a.shape == b.shape and profile['transform'] == other['transform']
            assert profile['crs'] == other['crs'] and np.all(a >= 0) and np.all(b >= 0)
            integrated = np.array([a.sum(), b.sum()]) * cell**2 / AREA_M2
            assert np.allclose(integrated, 100, atol=0.10), integrated
            exact = reference_density(points, a.shape, profile['transform'], radius)
            change = b - a
            area = cell**2 / AREA_M2
            metrics.append(dict(scenario=scenario, radius_km=radius / 1000,
                                mass_rows_pct=integrated[0], mass_links_pct=integrated[1],
                                density_tv_pct=0.5 * np.abs(change).sum() * area,
                                reference_tv_pct=0.5 * np.abs(exact[1] - exact[0]).sum() * area,
                                max_rows=float(a.max()), max_links=float(b.max()),
                                min_change=float(change.min()), max_change=float(change.max()),
                                rows_rmse=float(np.sqrt(np.mean((a - exact[0])**2))),
                                links_rmse=float(np.sqrt(np.mean((b - exact[1])**2)))))
    with (args.out / 'kde_bandwidth_sensitivity.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    for row in metrics:
        print('{scenario} {radius_km:g} km: density TV {density_tv_pct:.2f}% '
              '(cell-centre reference {reference_tv_pct:.2f}%)'.format(**row))


if __name__ == '__main__':
    main()

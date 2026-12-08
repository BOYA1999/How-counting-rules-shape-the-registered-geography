"""Measure the sensitivity of spatial statistics to province boundary geometry.

Use the primary raw inputs and output of run_registry.py, the geoBoundaries CHN
ADM1 GeoJSON used for the sensitivity analysis, and the Guo et al. points.
An optional original masked grid enables the pixel support comparison.
"""
import argparse
import json
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from shapely.ops import transform

from kde_sensitivity import weighted_points


def token(value):
    if value.startswith('Inner Mongolia'):
        return 'InnerMongolia'
    if value.startswith('Hong Kong'):
        return 'HongKong'
    return value.split()[0]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True, help='Curated primary study input directory')
    parser.add_argument('--counts', type=Path, required=True, help='Output directory from run_registry.py')
    parser.add_argument('--boundaries', type=Path, required=True, help='Alternative province polygon GeoJSON')
    parser.add_argument('--points', type=Path, required=True, help='IhChina_2006-2021.shp with its sidecars')
    parser.add_argument('--mask-raster', type=Path, help='Original masked extension-row grid to compare')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    os.environ['WEAVING_INPUT_DIR'] = str(args.raw.resolve())
    os.environ['WEAVING_OUTPUT_DIR'] = str(args.counts.resolve())
    import analyze_spatial_weights as spatial

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    raw = gpd.read_file(args.boundaries)
    old = gpd.read_file(args.raw / 'cartographic_reference.geojson')
    old = old[old.layer.eq('province')].copy()
    old['code'] = old.code.astype(str)
    old = old.set_index('code')
    names = dict(zip('Beijing Tianjin Hebei Shanxi InnerMongolia Liaoning Jilin Heilongjiang Shanghai Jiangsu Zhejiang Anhui Fujian Jiangxi Shandong Henan Hubei Hunan Guangzhou Guangxi Hainan Chongqing Sichuan Guizhou Yunnan Tibet Shaanxi Gansu Qinghai Ningxia Xinjiang Taiwan HongKong Macau'.split(), '110000 120000 130000 140000 150000 210000 220000 230000 310000 320000 330000 340000 350000 360000 370000 410000 420000 430000 440000 450000 460000 500000 510000 520000 530000 540000 610000 620000 630000 640000 650000 710000 810000 820000'.split()))
    raw['province_code'] = raw.shapeName.map(lambda s: names[token(s)])
    assert raw.province_code.nunique() == len(raw) == 34
    raw['province'] = raw.province_code.map(old.name)
    assert raw.province.notna().all()
    crs = '+proj=aea +lat_1=25 +lat_2=47 +lat_0=35 +lon_0=105 +datum=WGS84 +units=m'
    old_projected = old.to_crs(crs)
    new_projected = raw.to_crs(crs)
    crosswalk = []
    for r in new_projected.itertuples():
        overlaps = old_projected.geometry.map(lambda g: r.geometry.intersection(g).area)
        top = overlaps.idxmax()
        assert top == r.province_code, (r.shapeName, top, r.province_code)
        crosswalk.append(dict(shapeName=r.shapeName, shapeID=r.shapeID, province_code=r.province_code, province=r.province, old_maximum_overlap_code=top, overlap_fraction_new_area=overlaps[top]/r.geometry.area, geometry_area_km2=r.geometry.area/1e6))
    pd.DataFrame(crosswalk).to_csv(out / 'licensed_province_crosswalk_audit.csv', index=False, encoding='utf-8-sig')
    weights = pd.read_csv(args.counts / 'spatial_province_weights.csv', dtype={'province_code': str})
    new = raw.set_index('province_code').loc[weights.province_code].copy()
    assert len(new) == 31
    matched, _ = weighted_points(args.counts, args.points)
    projected_points = matched.set_index('record_id')
    points = projected_points.to_crs(raw.crs)
    ledger = matched
    point_checks = []
    for r in ledger.itertuples():
        p = points.loc[r.record_id].geometry
        unit = new[new.province.eq(r.province)].iloc[0]
        covers = bool(unit.geometry.covers(p))
        point_checks.append(dict(record_id=r.record_id, source_row=r.source_row, province=r.province, original_match_unchanged=True, licensed_polygon_covers=covers, covering_provinces=';'.join(raw[raw.geometry.covers(p)].province.tolist())))
    checks = pd.DataFrame(point_checks)
    checks['distance_to_recorded_province_km'] = 0.0
    for idx, row in checks[~checks.licensed_polygon_covers].iterrows():
        geom = raw[raw.province.eq(row.province)].to_crs(projected_points.crs).geometry.iloc[0]
        checks.loc[idx, 'distance_to_recorded_province_km'] = projected_points.loc[row.record_id].geometry.distance(geom) / 1000
    checks.to_csv(out / 'licensed_point_province_checks.csv', index=False, encoding='utf-8-sig')
    old_frame = spatial.provinces()
    new_frame = []
    anchor_checks = []
    for r in old_frame:
        geo = transform(spatial.EA.transform, new.loc[r['province_code']].geometry)
        land = max(geo.geoms, key=lambda g:g.area) if geo.geom_type == 'MultiPolygon' else geo
        center = land.centroid
        lon, lat = spatial.EA.transform(center.x, center.y, direction='INVERSE')
        new_frame.append(dict(province_code=r['province_code'], province=r['province'], anchor_lon=lon, anchor_lat=lat, easting=center.x, northing=center.y))
        _, _, distance = spatial.GEOD.inv(r['anchor_lon'], r['anchor_lat'], lon, lat)
        anchor_checks.append(dict(province_code=r['province_code'], province=r['province'], old_lon=r['anchor_lon'], old_lat=r['anchor_lat'], licensed_lon=lon, licensed_lat=lat, shift_km=distance/1000))
    pd.DataFrame(anchor_checks).to_csv(out / 'licensed_anchor_sensitivity.csv', index=False, encoding='utf-8-sig')
    retained = spatial.read_coded()
    alt = [r for r in spatial.alternate_rows() if r['decision'] in {'paper_weaving','associated_weaving'}]
    by_case = {
        'weaving': spatial.profiles(retained, new_frame),
        'without_bamboo': spatial.profiles([r for r in retained if r['code'] != 'VII-51'], new_frame),
        'without_cotton': spatial.profiles([r for r in retained if r['code'] != 'VIII-100'], new_frame),
        'without_both': spatial.profiles([r for r in retained if r['code'] not in {'VII-51','VIII-100'}], new_frame),
        'unmixed': spatial.profiles([r for r in retained if r['study_class'] != 'mixed textile'], new_frame),
        'broad': spatial.profiles(retained+alt, new_frame),
    }
    old_metrics = pd.read_csv(args.counts / 'spatial_counting_metrics.csv')
    active = {r['province_code'] for r in by_case['weaving'] if r['combined_subitems']}
    metrics, graph_checks, edge_changes = [], [], []
    for support, codes in [('all_31', {r['province_code'] for r in old_frame}), ('represented_26', active)]:
        old_locs = [r for r in old_frame if r['province_code'] in codes]
        locs = [r for r in new_frame if r['province_code'] in codes]
        graphs = {}
        for k in (3,4,6):
            old_w, _ = spatial.graph(old_locs, k)
            graphs[k], _ = spatial.graph(locs, k)
            a, b = old_w > 0, graphs[k] > 0
            if k == 4:
                for change,mask in [('removed',(a) & (~b)),('added',(~a) & (b))]:
                    for i,j in zip(*np.nonzero(np.triu(mask,1))):
                        edge_changes.append(dict(support=support,k=4,change=change,origin_code=old_locs[i]['province_code'],origin_name=old_locs[i]['province'],destination_code=old_locs[j]['province_code'],destination_name=old_locs[j]['province']))
            graph_checks.append(dict(support=support, k=k, old_directed_edges=int(a.sum()), licensed_directed_edges=int(b.sum()), removed_directed_edges=int((a & ~b).sum()), added_directed_edges=int((b & ~a).sum())))
        centers = np.array([(r['easting'],r['northing']) for r in locs])
        for case, rows in by_case.items():
            lookup = {r['province_code']:r for r in rows}
            fitted = [lookup[r['province_code']] for r in locs]
            for phase in spatial.PHASES if case == 'weaving' else ('added',):
                result = spatial.compare(case, phase, fitted, centers, graphs, support)
                original = old_metrics[(old_metrics.scenario.eq(case)) & (old_metrics.phase.eq(phase)) & (old_metrics.support.eq(support))].iloc[0]
                for key in ('share_tv', 'center_separation_km') + tuple(f'I_{unit}_k{k}' for unit in ('subitems','links','change') for k in (3,4,6)):
                    result['original_'+key] = float(original[key])
                    result['delta_'+key] = float(result[key] - original[key])
                assert abs(result['delta_share_tv']) < 1e-14
                metrics.append(result)
    pd.DataFrame(metrics).to_csv(out / 'licensed_boundary_spatial_sensitivity.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(graph_checks).to_csv(out / 'licensed_boundary_graph_sensitivity.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(edge_changes).to_csv(out / 'licensed_boundary_changed_edges.csv', index=False, encoding='utf-8-sig')
    sensitivity = pd.read_csv(out / 'licensed_boundary_spatial_sensitivity.csv')
    main=sensitivity[(sensitivity.scenario=='weaving') & (sensitivity.phase=='added')]
    summary=[]
    for row in main.itertuples():
        values=row._asdict()
        for k in (3,4,6):
            old_a,old_b=values[f'original_I_subitems_k{k}'],values[f'original_I_links_k{k}']
            new_a,new_b=values[f'I_subitems_k{k}'],values[f'I_links_k{k}']
            summary.append(dict(frame=row.support,k=k,original_moran_subitems=old_a,licensed_moran_subitems=new_a,original_moran_links=old_b,licensed_moran_links=new_b,original_moran_difference=old_b-old_a,licensed_moran_difference=new_b-new_a,subitem_sign_unchanged=bool(np.sign(old_a)==np.sign(new_a)),link_sign_unchanged=bool(np.sign(old_b)==np.sign(new_b)),difference_sign_unchanged=bool(np.sign(old_b-old_a)==np.sign(new_b-new_a))))
    pd.DataFrame(summary).to_csv(out / 'licensed_boundary_moran_summary.csv',index=False,encoding='utf-8-sig')
    if args.mask_raster:
        with rasterio.open(args.mask_raster) as ds:
            old_mask = ds.read_masks(1) > 0
            new_frame_geo = gpd.GeoSeries([new.geometry.union_all()], crs=new.crs).to_crs(ds.crs)
            new_mask = geometry_mask(new_frame_geo, ds.shape, ds.transform, invert=True)
            mask_info = dict(shape=ds.shape, transform=list(ds.transform), old_valid=int(old_mask.sum()), licensed_valid=int(new_mask.sum()), intersection=int((old_mask & new_mask).sum()), removed=int((old_mask & ~new_mask).sum()), added=int((~old_mask & new_mask).sum()), changed=int((old_mask ^ new_mask).sum()), removed_share_old_pct=float((old_mask & ~new_mask).sum()/old_mask.sum()*100), added_share_old_pct=float((~old_mask & new_mask).sum()/old_mask.sum()*100))
        (out / 'mask_support.json').write_text(json.dumps(mask_info, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

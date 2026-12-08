"""Compare geographic patterns while holding the province frame fixed."""
from collections import Counter
import json

import numpy as np
from pyproj import Geod, Transformer
from shapely.geometry import shape
from shapely.ops import transform

from analyze_registry import OUT, RAW, alternate_rows, read, write
from compare_registry import read_coded

PHASES = ('initial','combined','added')
GEOD = Geod(ellps='WGS84')
EA = Transformer.from_crs('EPSG:4326',
    '+proj=aea +lat_1=25 +lat_2=47 +lat_0=35 +lon_0=105 +datum=WGS84 +units=m',
    always_xy=True)


def provinces():
    atlas = json.loads((RAW/'cartographic_reference.geojson').read_text('utf-8'))
    data = []
    for feature in atlas['features']:
        meta = feature['properties']
        if meta['layer'] != 'province' or meta['code'] in {'710000','810000','820000'}:
            continue
        geo = transform(EA.transform,shape(feature['geometry']))
        land = max(geo.geoms,key=lambda g:g.area) if geo.geom_type=='MultiPolygon' else geo
        center = land.centroid
        lon,lat = EA.transform(center.x,center.y,direction='INVERSE')
        data.append(dict(province_code=meta['code'],province=meta['name'],
                         anchor_lon=lon,anchor_lat=lat,easting=center.x,northing=center.y))
    assert len(data)==len({r['province'] for r in data})==31
    return sorted(data,key=lambda r:r['province_code'])


def count_by_province(items):
    first = [r for r in items if r['entry_type']=='new']
    all_links = {(r['code'],r['province']) for r in items}
    first_links = {(r['code'],r['province']) for r in first}
    counts = {phase:dict(subitems=Counter(r['province'] for r in rs),
                         links=Counter(p for _,p in ls))
              for phase,rs,ls in [('initial',first,first_links),('combined',items,all_links),
                                  ('added',[r for r in items if r['entry_type']=='extension'],all_links-first_links)]}
    return counts


def profiles(items, frame):
    counts = count_by_province(items)
    assert {r['province'] for r in items} <= {r['province'] for r in frame}
    rows = []
    for r in frame:
        cells = {f'{phase}_{unit}': counts[phase][unit][r['province']]
                 for phase in PHASES for unit in ('subitems','links')}
        rows.append(dict(province_code=r['province_code'],province=r['province'],**cells))
    return rows


def graph(frame, k):
    lon, lat = (np.array([r[key] for r in frame]) for key in ('anchor_lon','anchor_lat'))
    n = len(frame)
    _,_,distance = GEOD.inv(np.repeat(lon,n),np.repeat(lat,n),np.tile(lon,n),np.tile(lat,n))
    d = distance.reshape(n,n)
    np.fill_diagonal(d,np.inf)
    order = np.argsort(d,axis=1,kind='stable')[:,:k]
    adj = np.zeros((n,n),dtype=bool)
    adj[np.arange(n)[:,None],order] = True
    adj |= adj.T
    weights = adj / adj.sum(axis=1,keepdims=True)
    assert np.all(adj.sum(axis=1)>=k) and not adj.trace() and np.allclose(weights.sum(axis=1),1)
    return weights,d


def moran(counts, weights):
    dev = counts-counts.mean()
    return float(len(counts)/weights.sum() * (dev@weights@dev)/(dev@dev))


def compare(scenario, period, rows, anchors, networks, support):
    sub, links = (np.array([int(r[period+'_'+unit]) for r in rows]) for unit in ('subitems','links'))
    assert np.all(sub>=links) and sub.sum()>0 and links.sum()>0
    a,b=sub/sub.sum(),links/links.sum()
    ax,ay=a@anchors
    bx,by=b@anchors
    a_lon,a_lat=EA.transform(ax,ay,direction='INVERSE')
    b_lon,b_lat=EA.transform(bx,by,direction='INVERSE')
    _,_,km=GEOD.inv(a_lon,a_lat,b_lon,b_lat)
    result=dict(scenario=scenario, phase=period, support=support, provinces=len(rows),
                subitems=int(sub.sum()), links=int(links.sum()), subitem_positive=int(np.count_nonzero(sub)),
                link_positive=int(np.count_nonzero(links)), share_tv=float(.5*np.abs(a-b).sum()),
                effective_provinces_subitems=float(1/(a@a)), effective_provinces_links=float(1/(b@b)),
                subitem_center_lon=a_lon,subitem_center_lat=a_lat,link_center_lon=b_lon,link_center_lat=b_lat,
                center_separation_km=km/1000)
    for k, weights in networks.items():
        i,j=moran(sub,weights),moran(links,weights)
        result.update({f'I_subitems_k{k}':i,f'I_links_k{k}':j,f'I_change_k{k}':j-i})
    return result


def main():
    retained=read_coded()
    other=read('other_arts_skills_province_counts.csv')
    alt=[r for r in alternate_rows() if r['decision'] in {'paper_weaving','associated_weaving'}]
    frame=provinces()
    by_case = {
        'weaving': profiles(retained,frame),
        'without_bamboo': profiles([r for r in retained if r['code']!='VII-51'],frame),
        'without_cotton': profiles([r for r in retained if r['code']!='VIII-100'],frame),
        'without_both': profiles([r for r in retained if r['code'] not in {'VII-51','VIII-100'}],frame),
        'unmixed': profiles([r for r in retained if r['study_class']!='mixed textile'],frame),
        'broad': profiles(retained+alt,frame),
    }
    other_by_name = {r['province']:r for r in other}
    by_case['other_arts_skills'] = [other_by_name[r['province']] for r in frame]
    main_profile = by_case['weaving']
    assert len(retained)==sum(r['combined_subitems'] for r in main_profile)
    for case, rows in by_case.items():
        for r in rows:
            for unit in ('subitems','links'):
                assert int(r['combined_'+unit])==int(r['initial_'+unit])+int(r['added_'+unit]),(case,r)
    initial_keys={(r['code'],r['province']) for r in retained if r['entry_type']=='new'}
    novel_rows=Counter(r['province'] for r in retained if r['entry_type']=='extension'
                       and (r['code'],r['province']) not in initial_keys)
    intermediate=[dict(r,added_subitems=novel_rows[r['province']]) for r in main_profile]
    metrics, edges, steps = [], [], []
    common_active={r['province_code'] for r in main_profile if r['combined_subitems']}
    # The reduced frame is fixed to the provinces reached by the full focal corpus.
    for support, locs in [('all_31',frame),('represented_26',[r for r in frame if r['province_code'] in common_active])]:
        weights={}
        for k in (3,4,6):
            weights[k],dist=graph(locs,k)
            for i,j in zip(*np.nonzero(weights[k])):
                edges.append(dict(support=support,k=k,origin=locs[i]['province_code'],
                                  destination=locs[j]['province_code'],distance_km=dist[i,j]/1000,weight=weights[k][i,j]))
        centers = np.array([(r['easting'],r['northing']) for r in locs])
        for case,rows in by_case.items():
            if case=='other_arts_skills' and support=='represented_26':
                continue
            lookup={r['province_code']:r for r in rows}
            fitted=[lookup[r['province_code']] for r in locs]
            for period in PHASES if case in {'weaving','other_arts_skills'} else ('added',):
                metrics.append(compare(case,period,fitted,centers,weights,support))
        if support=='all_31':
            first_step=[dict(r,added_links=m['added_subitems']) for r,m in zip(main_profile,intermediate)]
            steps=[compare('Remove extensions in original links','added',first_step,centers,weights,support),
                   compare('Collapse repeats within newly added links','added',intermediate,centers,weights,support)]
    write('spatial_graph_edges.csv',edges)
    write('spatial_counting_metrics.csv',metrics)
    write('extension_weight_decomposition.csv',steps)
    totals_sub=sum(r['added_subitems'] for r in main_profile)
    totals_link=sum(r['added_links'] for r in main_profile)
    shares=[]
    for coords,r in zip(frame,main_profile):
        assert coords['province_code']==r['province_code']
        sub,link=r['added_subitems']/totals_sub,r['added_links']/totals_link
        shares.append(dict(**r,anchor_lon=coords['anchor_lon'],anchor_lat=coords['anchor_lat'],
                           added_subitems_share_pct=100*sub,added_links_share_pct=100*link,
                           share_change_points=100*(link-sub),
                           new_link_subitems=novel_rows[r['province']],
                           rows_in_original_links=r['added_subitems']-novel_rows[r['province']],
                           repeat_rows_in_new_links=novel_rows[r['province']]-r['added_links']))
    write('spatial_province_weights.csv',shares)
    summary=dict(main=[r for r in metrics if r['scenario']=='weaving' and r['support']=='all_31'],
                 reference=[r for r in metrics if r['scenario']=='other_arts_skills'],decomposition=steps,
                 abs_share_shift_top=sorted(shares,key=lambda r:-abs(r['share_change_points']))[:5])
    (OUT/'spatial_weight_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n','utf-8')
    for r in metrics:
        print(r['support'],r['scenario'],r['phase'],r['subitems'],r['links'],
              f"TV {r['share_tv']:.4f}, separation {r['center_separation_km']:.1f} km, "
              +", ".join(f"k{k} {r[f'I_subitems_k{k}']:.4f} to {r[f'I_links_k{k}']:.4f}" for k in (3,4,6)))
    for r in steps:
        print(r['scenario'],r['subitems'],r['links'],f"TV {r['share_tv']:.4f}, separation {r['center_separation_km']:.1f} km")


if __name__=='__main__':
    main()

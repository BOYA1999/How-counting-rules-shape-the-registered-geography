from pathlib import Path
import argparse
import json
import os
import sys
from hashlib import sha256
from lxml import etree
from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from records import CATEGORIES, REGIONS, ENGLISH, YEARS, read_rows, groups
from density import coords, nearest

def checks(source_dir, output, raw, independent_register):
    def text(node):return ' '.join(' '.join(node.itertext()).split())
    def table(paper,idx):
        xml=etree.parse(str(source_dir/(paper+'.xml')))
        table=xml.xpath('//table-wrap')[idx]
        return [[text(c) for c in row.xpath('td|th')] for row in table.xpath('.//tr')]
    raw=read_rows(raw,independent_register)
    rank=pd.read_csv(output/'province_rankings.csv')
    nearest_tab=pd.read_csv(output/'nearest_neighbour.csv').set_index('sample')
    kde=pd.read_csv(output/'kernel_hotspots.csv')
    ans=[]
    def check(study,label,reported,found,unit,kind='exact',tol=0):
        ans.append(dict(study=study,target=label,reported=reported,recomputed=found,unit=unit,comparison=kind,
                        agreement=abs(reported-found)<=tol,tolerance=tol))
    # The source paper prints two parallel halves of each row.
    html=BeautifulSoup((source_dir/'guo.html').read_bytes(),'html.parser')
    for row in html.select('table')[2].select('tr')[1:]:
        cells=[c.get_text('',strip=True).replace(',','') for c in row.select('td,th')]
        for j in (0,7):
            if not cells[j] or cells[j] in ('台湾','合计'):continue
            n=raw[raw.gprov==cells[j]]
            for col,yr in enumerate(YEARS):
                check('Guo 2022',ENGLISH[cells[j]]+' '+str(yr),int(cells[j+col+1]),sum(n.year==yr),'records')
            check('Guo 2022',ENGLISH[cells[j]]+' total',int(cells[j+6]),len(n),'records')
    check('Guo 2022','five-batch total in text',3610,len(raw),'records')
    for line in table('national',0)[1:]:
        year=int(line[1])
        check('Ge 2026','Table 1 '+str(year)+' subitems',int(line[-1]),sum(raw.year==year),'records')
    check('Ge 2026','national total in Methods',3610,len(raw),'records')
    primary=kde[kde.primary].set_index('sample')
    check('Ge 2026','Figure 2 peak at 120 km and 1 km',116.903,primary.at['national','peak_records_per_10000km2'],'records / 10000 sq km','numeric proximity',.02)
    # Directly compare Table 5's observed component; the original study window for its null is unavailable.
    for line in table('national',4)[1:6]:
        yr=int(line[0][-5:-1])
        check('Ge 2026','Table 5 observed distance '+str(yr),float(line[1]),nearest(coords(raw[raw.year==yr])),'km','original rounded to kilometres',.5)
    fine=raw[raw.cat=='传统美术']
    check('Cai 2024','national total in text',417,len(fine),'records')
    for prov,n in [('广东',32),('江苏',31),('浙江',30)]:
        check('Cai 2024',ENGLISH[prov]+' total',n,int((fine.gprov==prov).sum()),'records')
    check('Cai 2024','mean nearest neighbour observed',38.6,nearest_tab.at['fine','raw_mean_nn_km'],'km','numeric proximity',.1)
    check('Cai 2024','province Moran I reported; matrix unavailable',-.02152,float(pd.read_csv(output/'moran_permutation.csv').query('sample=="fine" and basis=="point_province" and k==4 and statistic=="records"').I.iloc[0]),'I','different support and matrix',0)
    central=raw[raw.gprov.isin(['湖北','河南','湖南'])]
    for row in table('central',0)[1:-1]:
        province_name=next(n for n in ('湖北','河南','湖南') if ENGLISH[n]==row[0])
        ns=central[central.gprov==province_name]
        for cname,n in zip(CATEGORIES,row[1:11],strict=True):
            check('Kuang 2023',row[0]+' / '+cname,int(n),sum(ns.cat==cname),'records')
        check('Kuang 2023',row[0]+' total',int(row[-1].split('/')[0]),len(ns),'records')
    check('Kuang 2023','Table 1 total',407,len(central),'records')
    bench=pd.DataFrame(ans)
    bench.to_csv(output/'published_benchmarks.csv',index=False,encoding='utf-8',float_format='%.10g')
    # A second implementation of the spatial join key uses native sets.
    for name,dataset in groups(raw).items():
        for prov,rows in dataset.groupby('gprov'):
            rec=rank[(rank['sample']==name)&(rank.basis=='point_province')&(rank.province==ENGLISH[prov])].iloc[0]
            assert rec.records==len(rows) and rec.links==len(set(rows.code))
            old=set(rows.loc[rows.kind=='new','code']); ext=set(rows.loc[rows.kind=='extension','code']);assert rec.new_links==len(ext-old)
    print(bench.groupby(['study','comparison']).agreement.agg(['sum','size']).to_string())
    print(bench[~bench.agreement].to_string(index=False))
    return bench

if __name__=='__main__':
    args=argparse.ArgumentParser()
    for name in ('sources','out','points','register'):args.add_argument('--'+name,required=True,type=Path)
    p=args.parse_args();checks(p.sources,p.out,p.points,p.register)

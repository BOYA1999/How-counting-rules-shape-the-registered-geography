from collections import Counter
from pathlib import Path
import argparse
import json
import unicodedata

import geopandas as gpd
import numpy as np
import pandas as pd

REGIONS = ['北京','天津','河北','山西','内蒙古','辽宁','吉林','黑龙江','上海','江苏','浙江','安徽','福建','江西','山东','河南','湖北','湖南','广东','广西','海南','重庆','四川','贵州','云南','西藏','陕西','甘肃','青海','宁夏','新疆']
EN = ['Beijing','Tianjin','Hebei','Shanxi','Inner Mongolia','Liaoning','Jilin','Heilongjiang','Shanghai','Jiangsu','Zhejiang','Anhui','Fujian','Jiangxi','Shandong','Henan','Hubei','Hunan','Guangdong','Guangxi','Hainan','Chongqing','Sichuan','Guizhou','Yunnan','Tibet','Shaanxi','Gansu','Qinghai','Ningxia','Xinjiang']
ENGLISH = dict(zip(REGIONS+['香港','澳门','中直单位','新疆生产建设兵团'],EN+['Hong Kong','Macao','Central institutions','Xinjiang Production and Construction Corps'],strict=True))
DOMAINS = {'national': REGIONS+['香港','澳门'], 'fine': REGIONS+['澳门'], 'central':['河南','湖北','湖南']}
CATEGORIES=['民间文学','传统音乐','传统舞蹈','传统戏剧','曲艺','传统体育、游艺与杂技','传统美术','传统技艺','传统医药','民俗']
YEARS=[2006,2008,2011,2014,2021]

def normal(v):
    return ''.join(unicodedata.normalize('NFKC',str(v)).split()).replace('—','-').replace('–','-')

def province(v):
    if v in ('中直单位','新疆生产建设兵团'): return v
    return next(n for n in REGIONS+['香港','澳门'] if v.startswith(n))

def read_rows(shapefile, register):
    source = gpd.read_file(shapefile)
    assert len(source)==3610 and np.allclose(source.X,source.geometry.x) and np.allclose(source.Y,source.geometry.y)
    assert source.crs.to_epsg()==4024
    src=pd.DataFrame({'year':source.Time.astype(int),'cat':source.CategoryCN,'kind':source.Type_CN.map({'新增项目':'new','扩展项目':'extension'}),
        'name':source.Name_CN,'place':source.Place_CN,'unit':source.Unit_CN,'code':source.Proj_num})
    reg=pd.read_json(register)
    dst=reg[['publish_year','category','entry_type','project_name','region_raw','protection_unit','project_code']].copy()
    dst.columns=src.columns
    for f in (src,dst):
        for c in ('name','place','unit','code'): f[c]=f[c].map(normal)
    assert len(reg)==reg.subitem_id.nunique()==3610 and reg.project_code.nunique()==1557
    match={}
    def link(fields,tag):
        a=src.loc[~src.index.isin(match)].reset_index(names='i')
        b=dst.loc[~dst.index.isin([v[0] for v in match.values()])].reset_index(names='j')
        a=a[~a.duplicated(fields,keep=False)]
        b=b[~b.duplicated(fields,keep=False)]
        hits=a.merge(b,on=fields,validate='one_to_one')
        for i,j in zip(hits.i,hits.j):match[i]=(j,tag)
    for attrs in [('code','name','place','unit'),('code','name','place'),('name','place','unit'),('code','name','unit'),('code','place','unit'),('code','name'),('name','place'),('name','unit'),('place','unit'),('code','unit'),('code','place')]:
        link(['year','cat','kind',*attrs],'+'.join(attrs))
    left=src.loc[~src.index.isin(match)]
    right=reg.loc[~reg.index.isin([v[0] for v in match.values()])]
    assert len(left)==len(right)==1 and right.iloc[0].subitem_id=='subitem_23573'
    assert left.iloc[0]['code']==right.iloc[0].project_code=='VIII-260'
    assert left.iloc[0]['place']=='故官博物院' and right.iloc[0].region_raw=='故宫博物院'
    match[left.index[0]]=(right.index[0],'verified Palace Museum entry 23573')
    assert len(match)==len({v[0] for v in match.values()})==3610
    ordered=reg.loc[[match[i][0] for i in source.index]].reset_index(drop=True)
    global_rows=pd.DataFrame({'source_row':source.index,'registry_id':ordered.subitem_id,'code':ordered.project_code,
        'raw_code':source.Proj_num,'cat':source.CategoryCN,'year':source.Time.astype(int),'kind':src.kind,
        'gprov':source.ProvinceCN,'aprov':ordered.province.map(province),'x':source.X,'y':source.Y,
        'match_rule':[match[i][1] for i in source.index]})
    assert all(src['year'].values==ordered.publish_year) and all(src['kind'].values==ordered.entry_type)
    assert all(src['cat'].values==ordered.category)
    return global_rows

def groups(rows):
    return {'national':rows.copy(),'fine':rows[rows['cat']=='传统美术'].copy(),
            'central':rows[rows['gprov'].isin(DOMAINS['central'])].copy()}

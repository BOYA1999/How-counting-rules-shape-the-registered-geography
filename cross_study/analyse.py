import argparse
from pathlib import Path
import json
import os
for thread_variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[thread_variable]='1'

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from records import REGIONS, ENGLISH, DOMAINS, YEARS, groups, read_rows, province
from density import analyse_kde, coords, nearest, neighbour_test, read_shapes

def tabulate(df,prov,frame):
    data=df[df[prov].isin(frame)]
    vals=pd.DataFrame(index=frame)
    bases=data[data.kind=='new']
    for label,frame_data in [('records',data),('original_records',bases),('extension_records',data[data.kind=='extension'])]:
        vals[label]=frame_data.groupby(prov).size().reindex(frame,fill_value=0)
    for label,frame_data in [('links',data),('original_links',bases)]:
        vals[label]=frame_data.groupby(prov).code.nunique().reindex(frame,fill_value=0)
    vals['new_links']=vals.links-vals.original_links
    assert vals.new_links.ge(0).all() and vals.extension_records.ge(vals.new_links).all()
    for col in ['records','links']:
        vals[col+'_rank']=vals[col].rank(ascending=False,method='min').astype(int)
        vals[col+'_share']=vals[col]/vals[col].sum()
    vals.index.name='province'
    return vals

def results(df,domain,basis,prov,frame):
    t=tabulate(df,prov,frame)
    c,l=t.records,t.links
    # Opposite, strictly ordered pairs only; tied pairs have no direction.
    i,j=np.triu_indices(len(t),1)
    ra=c.to_numpy()[i]-c.to_numpy()[j];rb=l.to_numpy()[i]-l.to_numpy()[j]
    meta=dict(sample=domain,basis=basis,n_regions=len(t),records=int(c.sum()),links=int(l.sum()),original_records=int(t.original_records.sum()),
        original_links=int(t.original_links.sum()),extension_records=int(t.extension_records.sum()),new_links=int(t.new_links.sum()),
        total_variation_pct=50*abs(t.records_share-t.links_share).sum(),rank_spearman=float(spearmanr(c,l).statistic),
        strict_reversals=int(np.sum(ra*rb<0)),strictly_ordered_both=int(np.sum(ra*rb!=0)),all_pairs=len(ra),
        changed_ranks=int((t.records_rank!=t.links_rank).sum()))
    return t.reset_index().assign(sample=domain,basis=basis),meta

def moran(df,weights,anchors,domain,basis):
    t=tabulate(df,'gprov' if basis=='point_province' else 'aprov',REGIONS)
    a=pd.read_csv(anchors,dtype={'province_code':str});order=a.sort_values('province_code')
    provinces=[province(x) for x in order.province]
    assert set(provinces)==set(REGIONS)
    codes=order.province_code.tolist()
    values=t.loc[provinces,['records','links']].to_numpy(float).T
    z=values-values.mean(axis=1,keepdims=True); s2=(z*z).sum(axis=1)
    rows=[]; simulations=[]
    allw=pd.read_csv(weights,dtype={'origin':str,'destination':str})
    mats=[]
    for tag in ('K3','K4','K6'):
        e=allw[(allw.frame=='all_31')&(allw.matrix==tag)]
        w=e.pivot(index='origin',columns='destination',values='weight').reindex(index=codes,columns=codes).fillna(0).to_numpy()
        assert np.allclose(w.sum(axis=1),1) and not np.any(w.diagonal())
        mats.append(w)
    def scores(y,w):
        v=np.sum((y@w)*y,axis=-1)/s2
        return np.stack([v[...,0],v[...,1],v[...,1]-v[...,0]],axis=-1)
    observed=np.stack([scores(z,w) for w in mats])
    rng=np.random.default_rng(20261202);centre=np.array([-1/30,-1/30,0]);hits=np.zeros_like(observed,dtype=int)
    for start in range(0,99999,512):
        n=min(512,99999-start)
        draws=rng.permuted(np.tile(np.arange(31),(n,1)),axis=1)
        shuf=z[:,draws].transpose(1,0,2)
        for h,w in enumerate(mats):
            st=scores(shuf,w)
            hits[h]+=np.sum(abs(st-centre)>=abs(observed[h]-centre)-1e-12,axis=0)
    for j,k in enumerate([3,4,6]):
        for m,stat in enumerate(['records','links','paired_change']):
            rows.append(dict(sample=domain,basis=basis,units=31,k=k,undirected_edges=int(np.count_nonzero(mats[j])//2),
                statistic=stat,I=observed[j,m],null_value=centre[m],permutations=99999,exceedances=int(hits[j,m]),p_two_sided=(hits[j,m]+1)/100000))
    return rows

def holm(rows,indices):
    ids=sorted(indices,key=lambda i:rows[i]['p_two_sided'])
    bound=0.
    for j,idx in enumerate(ids):
        bound=max(bound,min(1.,rows[idx]['p_two_sided']*(len(ids)-j)))
        rows[idx]['p_holm_family']=bound
        rows[idx]['family_size']=len(ids)

def main(args):
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    data=read_rows(args.points,args.register)
    shapes=read_shapes(args.mask,args.mask_lookup)
    cities=pd.read_csv(args.centres).set_index('id')
    breakdown=[]; meta=[]; mor=[]; kde=[]; zones=[]; nn=[]; discrepancies=[]; batches=[]; classcounts=[]
    for name,df in groups(data).items():
        print('Computing',name,flush=True)
        df=df.reset_index(drop=True)
        df['credit']=1/df.groupby(['code','gprov']).code.transform('size')
        assert np.isclose(df.credit.sum(),df[['code','gprov']].drop_duplicates().shape[0])
        for basis,key,frame in [('point_province','gprov',DOMAINS[name]),('applicant_province','aprov',DOMAINS[name])]:
            tt,summary=results(df,name,basis,key,frame)
            breakdown.append(tt);meta.append(summary)
            if name!='central': mor+=moran(df,args.weights,args.anchors,name,basis)
        for (p,q),part in df.groupby(['gprov','aprov']):
            if p!=q:discrepancies.append(dict(sample=name,point_province=ENGLISH[p],applicant_province=ENGLISH[q],records=len(part)))
        for (reg,cat),part in df.groupby(['gprov','cat']):
            classcounts.append(dict(sample=name,province=ENGLISH[reg],category=cat,records=len(part),links=part.code.nunique()))
        for (year,province_name),chunk in df.groupby(['year','gprov']):
            batches.append(dict(sample=name,year=year,province=ENGLISH[province_name],records=len(chunk),within_batch_links=chunk.code.nunique()))
        kd,zz=analyse_kde(name,df,shapes,cities)
        kde+=kd;zones+=zz
        nn.append(neighbour_test(name,df,shapes))
    for basis in ('point_province','applicant_province'):
        holm(mor,[i for i,v in enumerate(mor) if v['basis']==basis])
    for nm,frame in [('province_rankings',pd.concat(breakdown).assign(province=lambda f:f.province.map(ENGLISH))),('counts_and_rank_summary',pd.DataFrame(meta)),('moran_permutation',pd.DataFrame(mor)),
            ('kernel_hotspots',pd.DataFrame(kde)),('named_hotspot_peaks',pd.DataFrame(zones)),('nearest_neighbour',pd.DataFrame(nn)),('province_attribution_differences',pd.DataFrame(discrepancies)),
            ('by_year_and_province',pd.DataFrame(batches)),('category_controls',pd.DataFrame(classcounts))]:
        frame.to_csv(out/(nm+'.csv'),index=False,encoding='utf-8',float_format='%.10g')
    print('Complete',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for arg in ('points','register','mask','centres','weights','anchors','out'):parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--mask-lookup',type=Path)
    main(parser.parse_args())

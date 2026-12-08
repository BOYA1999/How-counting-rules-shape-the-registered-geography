import numpy as np
import pandas as pd
import geopandas as gpd
from affine import Affine
from pyproj import CRS, Transformer
from rasterio.features import rasterize
from scipy.spatial import cKDTree

from records import DOMAINS, province

AEA=CRS.from_proj4('+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 +datum=WGS84 +units=m +no_defs')
ZONES = {
 'national':{'Beijing-Tianjin-Hebei':['Beijing','Tianjin','Shijiazhuang'],'Yangtze River Delta':['Shanghai','Suzhou','Hangzhou','Nanjing'],'Pearl River Delta':['Guangzhou','Foshan','Shenzhen'],'Sichuan-Chongqing and Guanzhong':['Chengdu','Chongqing',"Xi'an"],'Shanxi-Hebei-Shandong-Henan junction':['Changzhi','Handan','Liaocheng','Anyang']},
 'fine':{'Beijing-Tianjin-Hebei':['Beijing','Tianjin','Shijiazhuang'],'Yangtze River Delta':['Shanghai','Suzhou','Hangzhou','Nanjing'],'Pearl River Delta':['Guangzhou','Foshan','Shenzhen'],'Chengdu-Chongqing':['Chengdu','Chongqing']},
 'central':{'Wuhan':['Wuhan'],'Zhengzhou-Jiaozuo':['Zhengzhou','Jiaozuo'],'Yichang':['Yichang'],'Changsha-Zhuzhou-Xiangtan':['Changsha','Zhuzhou','Xiangtan'],'Greater Xiangxi':['Jishou','Zhangjiajie','Huaihua']}}
CENTRE_IDS={'Beijing':1816670,'Tianjin':1792947,'Shijiazhuang':1795270,'Shanghai':1796236,'Suzhou':1886760,'Hangzhou':1808926,'Nanjing':1799962,'Guangzhou':1809858,'Foshan':1811103,'Shenzhen':1795565,'Chengdu':1815286,'Chongqing':1814906,"Xi'an":1790630,'Changzhi':1808956,'Handan':1808963,'Liaocheng':1803834,'Anyang':1785294,'Wuhan':1791247,'Zhengzhou':1784658,'Jiaozuo':1805987,'Yichang':1786764,'Changsha':1815577,'Zhuzhou':1783763,'Xiangtan':1790492,'Jishou':1805270,'Zhangjiajie':1813171,'Huaihua':1807689}
def coords(df):
    trans=Transformer.from_crs(4024,AEA,always_xy=True)
    return np.column_stack(trans.transform(df.x.to_numpy(),df.y.to_numpy()))/1000

def read_shapes(path,lookup=None):
    shapes=gpd.read_file(path)
    if 'name' not in shapes:
        names=pd.read_csv(lookup,dtype={'shapeID':str})
        shapes=shapes.merge(names,on='shapeID',validate='one_to_one')
    shapes=shapes.to_crs(AEA)
    shapes['area_name']=shapes['name'].map(lambda v: '台湾' if v.startswith('台湾') else province(v))
    return shapes

def grid(shapes,domain,step):
    use=shapes[shapes.area_name.isin(DOMAINS[domain])]
    assert len(use)==len(DOMAINS[domain])
    lo,bo,hi,to=use.total_bounds/1000
    left=np.floor(lo/step)*step
    top=np.ceil(to/step)*step
    nx=int(np.ceil((hi-left)/step)); ny=int(np.ceil((top-bo)/step))
    transform=Affine(1000*step,0,left*1000,0,-1000*step,top*1000)
    mask=rasterize([(g,1) for g in use.geometry],out_shape=(ny,nx),transform=transform,dtype='uint8').astype(bool)
    return mask,left+(np.arange(nx)+.5)*step,top-(np.arange(ny)+.5)*step

def raw_bandwidth(xy):
    d=np.linalg.norm(xy-xy.mean(axis=0),axis=1)
    return .9 * min(np.sqrt(np.mean(d*d)),np.median(d)/np.sqrt(np.log(2))) * len(d)**(-.2)

def surfaces(xy,credits,mask,x,y,step,h):
    out=np.zeros((2,len(y),len(x)),dtype=np.float32)
    for (px,py),weight in zip(xy,credits,strict=True):
        xi0=max(0,int(np.ceil((px-h-x[0])/step))); xi1=min(len(x),int(np.floor((px+h-x[0])/step))+1)
        yi0=max(0,int(np.ceil((y[0]-py-h)/step))); yi1=min(len(y),int(np.floor((y[0]-py+h)/step))+1)
        if xi0>=xi1 or yi0>=yi1: continue
        d2=(y[yi0:yi1,None]-py)**2 + (x[None,xi0:xi1]-px)**2
        k=(3/(np.pi*h*h)*np.maximum(1-d2/(h*h),0)**2).astype(np.float32)
        out[0,yi0:yi1,xi0:xi1]+=k
        out[1,yi0:yi1,xi0:xi1]+=weight*k
    out[:,~mask]=0
    return out

def analyse_kde(domain,df,shapes,cities):
    xy=coords(df)
    default=120 if domain=='national' else raw_bandwidth(xy)
    primary_step=1 if domain=='national' else 2
    settings=[(factor*default,primary_step) for factor in (.75,1,1.25)]
    metrics,regions=[],[]
    trans=Transformer.from_crs(4326,AEA,always_xy=True)
    inverse=Transformer.from_crs(AEA,4326,always_xy=True)
    centres={s:np.array(trans.transform(cities.loc[i,'lon'],cities.loc[i,'lat']))/1000 for s,i in CENTRE_IDS.items()}
    for h,step in settings:
        mask,x,y=grid(shapes,domain,step)
        data=surfaces(xy,df.credit.to_numpy(),mask,x,y,step,h)
        peaks=[]
        for v in data:
            iy,ix=np.unravel_index(np.argmax(v),v.shape)
            lon,lat=inverse.transform(x[ix]*1000,y[iy]*1000)
            peaks.append((x[ix],y[iy],lon,lat,float(v[iy,ix])*10000))
        cuts=[np.quantile(v[mask],.90) for v in data]
        assert min(cuts)>0
        hot=[(v>=q)&mask for v,q in zip(data,cuts)]
        sums=[v[mask].sum(dtype='float64') for v in data]
        dists=[v[mask].astype('float64')/s for v,s in zip(data,sums)]
        dist=np.linalg.norm(np.array(peaks[0][:2])-peaks[1][:2])
        metrics.append(dict(sample=domain,primary=h==default,bandwidth_km=h,pixel_km=step,land_cells=int(mask.sum()),
            peak_lon_records=peaks[0][2],peak_lat_records=peaks[0][3],peak_lon_links=peaks[1][2],peak_lat_links=peaks[1][3],
            peak_records_per_10000km2=peaks[0][4],peak_links_per_10000km2=peaks[1][4],peak_shift_km=dist,
            top_decile_jaccard=np.sum(hot[0]&hot[1])/np.sum(hot[0]|hot[1]),land_normalized_density_tv=.5*np.abs(dists[0]-dists[1]).sum()))
        for zone,names in ZONES[domain].items():
            peak=np.zeros(2)
            for name in names:
                cx,cy=centres[name]; xi=np.flatnonzero(abs(x-cx)<=75);yi=np.flatnonzero(abs(y-cy)<=75)
                if not len(xi) or not len(yi):continue
                nearby=(y[yi,None]-cy)**2+(x[None,xi]-cx)**2<=75**2
                local=data[:,yi[0]:yi[-1]+1,xi[0]:xi[-1]+1]
                peak=np.maximum(peak,local[:,nearby].max(axis=1))
            regions.append(dict(sample=domain,bandwidth_km=h,primary=h==default,zone=zone,radius_km=75,
                peak_records_per_10000km2=peak[0]*10000,peak_links_per_10000km2=peak[1]*10000,
                fraction_of_national_or_regional_peak_records=peak[0]*10000/peaks[0][4],fraction_of_national_or_regional_peak_links=peak[1]*10000/peaks[1][4]))
    return metrics,regions

def nearest(xy):
    return cKDTree(xy).query(xy,k=2,workers=1)[0][:,1].mean()

def neighbour_test(domain,df,shapes):
    xy=coords(df)
    keys=list(df.groupby(['code','gprov'],sort=True).indices.values())
    mask,x,y=grid(shapes,domain,5)
    cells=np.flatnonzero(mask)
    area=len(cells)*25
    raw=nearest(xy)
    def simulated_means(n,seed):
        rng=np.random.default_rng(seed)
        out=[]
        for _ in range(999):
            yy,xx=np.unravel_index(rng.choice(cells,n,replace=True),mask.shape)
            points=np.column_stack((x[xx],y[yy]))+rng.uniform(-2.5,2.5,(n,2))
            out.append(nearest(points))
        return np.array(out)
    seq=20261202+list(DOMAINS).index(domain)*100
    null_raw=simulated_means(len(df),seq+1)
    null_links=simulated_means(len(keys),seq+2)
    rng=np.random.default_rng(seq)
    ix=np.concatenate(keys);sizes=np.array([len(v) for v in keys]);starts=np.r_[0,np.cumsum(sizes)[:-1]]
    samples=np.array([nearest(xy[ix[starts+rng.integers(sizes)]]) for _ in range(999)])
    q=np.quantile(samples,[.025,.5,.975]);expected=.5*np.sqrt(area/len(keys))
    return dict(sample=domain,land_area_km2=area,draws=999,records=len(df),links=len(keys),raw_mean_nn_km=raw,
        raw_R=raw/(.5*np.sqrt(area/len(df))),raw_csr_p=(1+np.sum(null_raw<=raw))/1000,
        link_mean_nn_low=q[0],link_mean_nn_median=q[1],link_mean_nn_high=q[2],link_R_low=q[0]/expected,link_R_median=q[1]/expected,link_R_high=q[2]/expected,
        largest_conditional_link_csr_p=(1+np.sum(null_links<=samples.max()))/1000)

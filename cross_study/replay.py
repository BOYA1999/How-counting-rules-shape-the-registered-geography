"""Recount three published study populations from separate source data.

Supply the inputs directory from External_Reanalysis_Data.zip and the Guo et al.
point dataset (DOI 10.3974/geodb.2021.12.01.V1). The register and article
benchmarks can be supplied locally. The pinned register and point components
are checked by SHA-256 before the comparisons run.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import requests

PUB={
    'national.xml':'https://mdpi-res.com/d_attachment/urbansci/urbansci-10-00595/article_deploy/urbansci-10-00595.xml',
    'fine.xml':'https://mdpi-res.com/d_attachment/sustainability/sustainability-16-04488/article_deploy/sustainability-16-04488.xml',
    'central.xml':'https://mdpi-res.com/d_attachment/sustainability/sustainability-15-05751/article_deploy/sustainability-15-05751.xml',
    'guo.html':'https://www.geodoi.ac.cn/DOIPaper/HTML/2022139402/202202139412.html'
}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs', type=Path, required=True, help='Extracted inputs folder from External_Reanalysis_Data.zip')
    ap.add_argument('--points',type=Path,required=True,help='Path to the published IhChina_2006-2021.shp, with its sidecars.')
    ap.add_argument('--register',type=Path,help='Pinned raw subitems JSON. Without a path it is fetched from GitHub.')
    ap.add_argument('--sources',type=Path,help='Offline copies of the four articles for the published checks. Defaults to fetching them.')
    ap.add_argument('--out',type=Path,required=True)
    a = ap.parse_args()
    inputs = a.inputs
    methods = Path(__file__).resolve().parent
    facts = json.loads((inputs / 'source_fingerprints.json').read_bytes())
    a.out.mkdir(parents=True,exist_ok=True)
    for name,h in facts['files'].items():
        actual=a.points.with_suffix(Path(name).suffix)
        if hashlib.sha256(actual.read_bytes()).hexdigest()!=h:raise ValueError(f'Input differs from the original release: {actual.name}')
    cache=a.out/'downloaded'
    if not a.register or not a.sources:cache.mkdir(exist_ok=True)
    if a.register:register=a.register
    else:
        r=requests.get('https://api.github.com/repos/lgchuns-ctrl/ich-star-map-web/git/blobs/'+facts['register_git_blob'],timeout=45)
        r.raise_for_status();register=cache/'subitems.json';register.write_bytes(base64.b64decode(r.json()['content']))
    if hashlib.sha256(register.read_bytes()).hexdigest()!=facts['register_json_sha256']:raise ValueError('The register file differs from the fixed version.')
    sources=a.sources or cache
    if not a.sources:
        for name,url in PUB.items():
            r=requests.get(url,timeout=50);r.raise_for_status();(sources/name).write_bytes(r.content)
    shared=['--points',str(a.points),'--register',str(register),'--out',str(a.out)]
    subprocess.run([sys.executable,'-B',str(methods/'analyse.py'),*shared,'--mask',str(inputs/'land_mask.geojson'),
                    '--centres',str(inputs/'centres.csv'),'--weights',str(inputs/'graphs.csv'),'--anchors',str(inputs/'regions.csv')],check=True)
    subprocess.run([sys.executable,'-B',str(methods/'benchmarks.py'),*shared,'--sources',str(sources)],check=True)

if __name__=='__main__':main()

#!/home/kumar-gaurav-patel/venv/bin/python
"""Verify official HUST v3 archive and extracted MATLAB record integrity."""
from pathlib import Path
import hashlib, json, re
import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=ROOT/'data/external/hust_bearing/raw/hust_bearing_v3.zip'
EXTRACT=ROOT/'data/external/hust_bearing/extracted'
EXPECTED_SIZE=696_985_660
EXPECTED_SHA='e39f0cdb0d85fbf0e96aa3a3d88c9a9a7ffd1ea7a3e8b09ac3e9b3ef3d97beeb'

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
      for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def main():
    if ARCHIVE.stat().st_size!=EXPECTED_SIZE: raise AssertionError('archive size mismatch')
    if sha(ARCHIVE)!=EXPECTED_SHA: raise AssertionError('archive checksum mismatch')
    files=sorted(EXTRACT.rglob('*.mat'))
    if len(files)!=99: raise AssertionError(f'expected 99 .mat files, found {len(files)}')
    rows=[]
    for p in files:
        m=re.fullmatch(r'(IO|IB|OB|N|I|O|B)([4-8])(00|02|04)\.mat',p.name)
        if not m: raise AssertionError(f'unrecognized filename {p.name}')
        label,size,load=m.groups(); d=loadmat(p,variable_names=['data','fs'])
        x=np.asarray(d['data']).reshape(-1); shaft=float(np.asarray(d['fs']).squeeze())
        if len(x)<4096 or not np.isfinite(x).all(): raise AssertionError(f'invalid vibration data {p.name}')
        if not 10<=shaft<=60: raise AssertionError(f'implausible shaft frequency field {p.name}: {shaft}')
        rows.append({'file':p.name,'sha256':sha(p),'label':label,'bearing_type':f'620{size}',
          'load':{'00':'0W','02':'200W','04':'400W'}[load],'samples':len(x),'shaft_frequency_hz':shaft})
    df=pd.DataFrame(rows)
    expected={f'620{i}' for i in range(4,9)}
    if set(df.bearing_type)!=expected: raise AssertionError('bearing type coverage mismatch')
    if set(df.load)!={'0W','200W','400W'}: raise AssertionError('load coverage mismatch')
    manifest={'dataset':'HUST bearing: a practical dataset for ball bearing fault diagnosis',
      'version':'Mendeley Data v3, DOI 10.17632/cbv7jyx4p9.3','source':'https://data.mendeley.com/datasets/cbv7jyx4p9/3',
      'article':'https://doi.org/10.1186/s13104-023-06400-4','license':'CC BY 4.0 (attribute dataset authors/source)',
      'archive_path':str(ARCHIVE.relative_to(ROOT)),'archive_bytes':ARCHIVE.stat().st_size,'archive_sha256':EXPECTED_SHA,
      'mat_file_count':len(df),'vibration_sampling_rate_hz':51200,'signals_loaded':'MATLAB variable data',
      'fs_variable_interpretation':'shaft frequency in Hz, not vibration sample rate',
      'grouping':'outer evaluation groups by bearing type (6204–6208); repeated loads for each class/type remain together',
      'actual_length_min':int(df.samples.min()),'actual_length_max':int(df.samples.max()),
      'variable_length_files':df.loc[df.samples!=512000,'file'].tolist(),
      'class_counts':df.label.value_counts().sort_index().to_dict(),
      'files':rows}
    out=ROOT/'data/external/hust_bearing/manifest_v3.json'; out.write_text(json.dumps(manifest,indent=2))
    print(json.dumps({'status':'PASS','archive_bytes':manifest['archive_bytes'],'mat_files':len(df),
      'length_range':[manifest['actual_length_min'],manifest['actual_length_max']],
      'class_counts':manifest['class_counts'],'manifest':str(out.relative_to(ROOT))},indent=2))

if __name__=='__main__': main()

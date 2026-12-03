"""Vectorized batch scoring with strict input contract and record-level IDs."""
import argparse, logging, time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

LOG=logging.getLogger('churn_batch')

def score(input_file,output_file,artifact='artifacts/churn_pipeline.joblib'):
    start=time.perf_counter()
    obj=joblib.load(artifact)
    p=Path(input_file)
    frame=pd.read_excel(p,engine='xlrd') if p.suffix.lower()=='.xls' else pd.read_csv(p)
    if 'customerID' not in frame.columns:raise ValueError('Missing customerID')
    if frame['customerID'].isna().any() or frame['customerID'].duplicated().any():raise ValueError('IDs must be unique and non-null')
    missing=set(obj['columns'])-set(frame.columns)
    if missing:raise ValueError('Missing required feature columns: '+', '.join(sorted(missing)))
    X=frame[obj['columns']].copy()
    for col in obj['numeric_columns']:
        X[col]=pd.to_numeric(X[col],errors='coerce')
        X[col]=X[col].replace([np.inf,-np.inf],np.nan)
    for col in obj['categorical_columns']:
        X[col]=X[col].replace(r'^\s*$',np.nan,regex=True)
    prob=obj['pipeline'].predict_proba(X)[:,1]
    result=pd.DataFrame({'customerID':frame['customerID'],'churn_probability':prob,
                         'predicted_churn':np.where(prob>=obj['threshold'],'Yes','No')})
    out=Path(output_file);out.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(out,index=False)
    elapsed=time.perf_counter()-start
    LOG.info('Scored %d records in %.4fs (%.1f rows/sec)',len(frame),elapsed,len(frame)/max(elapsed,1e-9))
    return result,elapsed

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--artifact',default='artifacts/churn_pipeline.joblib');a=p.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(levelname)s %(message)s')
    score(a.input,a.output,a.artifact)

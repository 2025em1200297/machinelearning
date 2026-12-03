import numpy as np
import pandas as pd
import pytest
from src.data_pipeline import load_data,split_data,features
from serving.predict_batch import score

@pytest.fixture(scope='module')
def setup():
    return 'data/Telco_Cust_Churn.xls','artifacts/churn_pipeline.joblib'

def test_splits_disjoint(setup):
    a,b,c=split_data(load_data(setup[0])); assert not (set(a.customerID)&set(b.customerID));assert not(set(a.customerID)&set(c.customerID));assert len(a)+len(b)+len(c)==7043

def test_batch_predictions(tmp_path,setup):
    d=features(load_data(setup[0]).head(3));d.insert(0,'customerID',['a','b','c']);p=tmp_path/'in.csv';d.to_csv(p,index=False)
    out,_=score(p,tmp_path/'out.csv',setup[1]);assert len(out)==3;assert out.churn_probability.between(0,1).all()

def test_unknown_category_missing_and_outlier(tmp_path,setup):
    d=features(load_data(setup[0]).head(2));d.insert(0,'customerID',['a','b']);d.loc[d.index[0],'InternetService']='unseen provider';d.loc[d.index[1],'TotalCharges']=np.nan;d.loc[d.index[0],'MonthlyCharges']=1e8
    p=tmp_path/'edge.csv';d.to_csv(p,index=False);out,_=score(p,tmp_path/'out.csv',setup[1]);assert np.isfinite(out.churn_probability).all()

def test_missing_column_rejected(tmp_path,setup):
    d=features(load_data(setup[0]).head(2));d.insert(0,'customerID',['a','b']);d=d.drop(columns='Contract');p=tmp_path/'bad.csv';d.to_csv(p,index=False)
    with pytest.raises(ValueError,match='Missing required'):score(p,tmp_path/'out.csv',setup[1])

def test_duplicate_ids_rejected(tmp_path,setup):
    d=features(load_data(setup[0]).head(2));d.insert(0,'customerID',['a','a']);p=tmp_path/'bad.csv';d.to_csv(p,index=False)
    with pytest.raises(ValueError,match='unique'):score(p,tmp_path/'out.csv',setup[1])

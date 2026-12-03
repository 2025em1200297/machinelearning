"""Train-only fit, validation-only selection, untouched test evaluation."""
import argparse, json
from pathlib import Path
import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.data_pipeline import load_data, split_data, features, NUMERIC, TARGET
from src.evaluate import metrics

def preprocessing(X):
    nums = [c for c in NUMERIC if c in X.columns]
    cats = [c for c in X.columns if c not in nums]
    return ColumnTransformer([
        ('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),nums),
        ('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),cats)
    ],remainder='drop')

def run(data, out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    df=load_data(data); tr,va,te=split_data(df)
    xtr,xva,xte=map(features,(tr,va,te))
    ytr,yva,yte=[(d[TARGET]=='Yes').astype(int) for d in (tr,va,te)]
    baseline=Pipeline([('prep',preprocessing(xtr)),('model',DummyClassifier(strategy='prior'))])
    baseline.fit(xtr,ytr)
    model=Pipeline([('prep',preprocessing(xtr)),('model',LogisticRegression(class_weight='balanced',max_iter=1500,random_state=42))])
    model.fit(xtr,ytr)
    valprob=model.predict_proba(xva)[:,1]
    thresholds=np.arange(.20,.801,.02)
    # Pick threshold solely on validation F1-macro; no test tuning.
    threshold=float(max(thresholds,key=lambda t:metrics(yva,valprob,float(t))['f1_macro']))
    testprob=model.predict_proba(xte)[:,1]
    baseprob=baseline.predict_proba(xte)[:,1]
    summary={
      'dataset_rows':len(df),'train_rows':len(tr),'validation_rows':len(va),'test_rows':len(te),
      'overall_churn_rate':float((df[TARGET]=='Yes').mean()),
      'train_churn_rate':float(ytr.mean()),'validation_churn_rate':float(yva.mean()),'test_churn_rate':float(yte.mean()),
      'missing_totalcharges':int(df['TotalCharges'].isna().sum()),
      'split_strategy':'Stratified random 60/20/20; no event timestamp available; temporal leakage cannot be audited.',
      'selected_threshold':threshold,'threshold_selection':'Maximum validation F1-macro on grid 0.20 to 0.80 (step 0.02)',
      'validation_model':metrics(yva,valprob,threshold),
      'test_model':metrics(yte,testprob,threshold),
      'test_baseline':metrics(yte,baseprob,.5),
      'input_columns':xtr.columns.tolist(),
      'numeric_columns':[c for c in NUMERIC if c in xtr.columns],
      'categorical_columns':[c for c in xtr.columns if c not in NUMERIC]
    }
    joblib.dump({'pipeline':model,'threshold':threshold,'columns':xtr.columns.tolist(),
                 'numeric_columns':summary['numeric_columns'],'categorical_columns':summary['categorical_columns'],
                 'training_prior':float(ytr.mean())},out/'churn_pipeline.joblib')
    (out/'metrics.json').write_text(json.dumps(summary,indent=2))
    te[['customerID','Churn']].to_csv(out/'test_labels.csv',index=False)
    features(te).assign(customerID=te['customerID'].values).to_csv(out/'test_unseen.csv',index=False)
    print(json.dumps(summary,indent=2))
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',default='data/Telco_Cust_Churn.xls');p.add_argument('--out',default='artifacts');a=p.parse_args();run(a.data,a.out)

"""Repeated measured batch scoring including file I/O and artifact loading."""
import argparse,json,numpy as np
from serving.predict_batch import score

def run(input_file,artifact,output,repeats=10):
    timings=[];count=0
    for _ in range(repeats):
        result,elapsed=score(input_file,output,artifact);count=len(result);timings.append(elapsed)
    out={'records_per_run':count,'runs':repeats,'elapsed_seconds_p50':float(np.percentile(timings,50)),
         'elapsed_seconds_p95':float(np.percentile(timings,95)),
         'throughput_records_per_second_median':float(np.median([count/t for t in timings]))}
    print(json.dumps(out,indent=2));return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',default='artifacts/test_unseen.csv');p.add_argument('--artifact',default='artifacts/churn_pipeline.joblib');p.add_argument('--output',default='results/benchmark_predictions.csv');p.add_argument('--runs',type=int,default=10);a=p.parse_args()
    run(a.input,a.artifact,a.output,a.runs)

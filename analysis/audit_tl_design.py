"""Read-only TL audit: result differences, DGP signal variation and split sizes.

Uses the project's existing dgp.py; does not fit a model or change any cache.
The recorded run seed is preferable. A CSV-only snapshot needs --master-seed.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path
import numpy as np


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError('Cannot import '+str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write_csv(path, rows):
    if not rows: return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',required=True)
    p.add_argument('--output',default='diagnostics/tl_design')
    p.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--dgp-file',type=Path,help='Optional explicit dgp.py path')
    p.add_argument('--master-seed',type=int)
    p.add_argument('--noise-std',type=float)
    p.add_argument('--mc-size',type=int,default=50000)
    p.add_argument('--from-d',type=int,default=100)
    p.add_argument('--to-d',type=int,default=150)
    a=p.parse_args()
    if a.mc_size<1000:p.error('--mc-size must be >=1000')
    plot_path=Path(__file__).resolve().parents[1]/'plot'/'plot_formal_results_v2.py'
    plotting=import_file('tl_plot_reader',plot_path)
    plan,data=plotting.read_results(a.results)
    cfg=plan['settings']
    if a.master_seed is None and 'master_seed' not in cfg:
        p.error('CSV snapshot has no frozen seed: pass --master-seed from the real run plan.')
    if a.master_seed is not None and 'master_seed' in cfg and a.master_seed!=cfg['master_seed']:
        p.error('--master-seed differs from the frozen plan; use its recorded seed for this audit.')
    if a.noise_std is not None and 'noise_std' in cfg and a.noise_std!=cfg['noise_std']:
        p.error('--noise-std differs from the frozen plan; use its recorded value for this audit.')
    master=cfg.get('master_seed') if a.master_seed is None else a.master_seed
    sigma=cfg.get('noise_std',.2) if a.noise_std is None else a.noise_std
    dgp_path=(a.dgp_file or a.project_root/'dgp.py').resolve()
    dgp_hash=hashlib.sha256(dgp_path.read_bytes()).hexdigest()
    frozen_dgp_hash=plan.get('source_hashes',{}).get('dgp.py')
    if frozen_dgp_hash is not None and frozen_dgp_hash!=dgp_hash:
        p.error('Current dgp.py differs from the frozen run plan; restore the matching DGP before replay.')
    env_module=import_file('audit_project_dgp',dgp_path)
    if not hasattr(env_module,'Environment') or not hasattr(env_module,'split_sizes'):
        p.error('Expected the project Environment/split_sizes DGP interface')
    if getattr(env_module,'DGP_VERSION',None)!='matched_g_602020_v2':
        p.error('This diagnostic is specific to matched_g_602020_v2; inspect any changed DGP before use.')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    differences=[]
    for setting in plotting.DGPS:
        for method in plan['methods'].get('TL',[]):
            pairs=[(r,float(data['TL/vary_d',setting,a.from_d,method,r]['rmse']),
                     float(data['TL/vary_d',setting,a.to_d,method,r]['rmse']))
                    for r in range(cfg['repeats']) if ('TL/vary_d',setting,a.from_d,method,r) in data
                    and ('TL/vary_d',setting,a.to_d,method,r) in data]
            if len(pairs)<2:continue
            delta=[b-v for _,v,b in pairs]
            differences.append(dict(setting=setting,method=method,from_d=a.from_d,to_d=a.to_d,
                paired_repeats=len(pairs),mean_from=statistics.mean(v for _,v,b in pairs),
                mean_to=statistics.mean(b for _,v,b in pairs),mean_change=statistics.mean(delta),
                sd_change=statistics.stdev(delta),se_change=statistics.stdev(delta)/math.sqrt(len(delta)),
                number_of_decreases=sum(v<0 for v in delta)))
    write_csv(out/'dimension_changes.csv',differences)
    signal_rows,repeat_rows,design_checks=[],[],[]
    for setting in plotting.DGPS:
        for d in sorted(plan['grids'].get('TL/vary_d',[])):
            rr=[r for (exp,s,v,m,rep),r in data.items() if exp=='TL/vary_d' and s==setting and v==d]
            if not rr:continue
            n_targets={int(r['n_target']) for r in rr}
            if len(n_targets)!=1:raise ValueError('Mixed n_target at fixed d')
            n_target=n_targets.pop()
            env=env_module.Environment(setting,d,master,sigma)
            params=env.task_parameters(0)
            # Independent diagnostic RNG; formal data streams are unchanged.
            rng=np.random.default_rng(env_module.keyed_seed(master,99,d))
            signals,zs=[],[]
            remaining=a.mc_size
            while remaining:
                count=min(5000,remaining)
                if setting=='homogeneous':x=rng.uniform(0,1,(count,d))
                else:
                    shift=.1*(env.W@params['theta'])/env.m
                    x=rng.uniform(.3+shift,.7+shift,(count,d))
                signals.append(env.regression(x,0).ravel());zs.append(env.phi(x));remaining-=count
            f=np.concatenate(signals).astype(float);z=np.concatenate(zs).astype(float)
            signal_rows.append(dict(setting=setting,d=d,mc_size=a.mc_size,m=float(env.m),
                signal_mean=float(f.mean()),signal_sd=float(f.std(ddof=1)),signal_variance=float(f.var(ddof=1)),
                constant_oracle_rmse=math.sqrt(float(f.var(ddof=1))+sigma**2),
                phi1_sd=float(z[:,0].std(ddof=1)),phi2_sd=float(z[:,1].std(ddof=1)),phi3_sd=float(z[:,2].std(ddof=1))))
            reps=sorted({int(r['repeat']) for r in rr})
            W_before=env.W.copy()
            for rep in reps:
                td=env.generate_task(0,n_target,rep)
                tx,ty=td.test
                truth=env.regression(tx,0)
                constant=float(td.train[1].mean())
                repeat_rows.append(dict(setting=setting,d=d,repeat=rep,n_train=len(td.train[0]),
                    n_val=len(td.val[0]),n_test=len(tx),test_true_function_mse=float(np.mean((ty-truth)**2)),
                    test_true_function_rmse=float(np.sqrt(np.mean((ty-truth)**2))),
                    training_mean_predictor_rmse=float(np.sqrt(np.mean((ty-constant)**2))),
                    test_signal_variance=float(truth.var())))
            other=env_module.Environment('heterogeneous' if setting=='homogeneous' else 'homogeneous',d,master,sigma)
            other_p=other.task_parameters(0)
            design_checks.append(dict(setting=setting,d=d,orthonormal_columns=bool(np.allclose(env.W.T@env.W,np.eye(3))),
                W_unchanged_by_repeats=bool(np.array_equal(W_before,env.W)),
                same_W_across_settings=bool(np.array_equal(other.W,env.W)),
                same_g_across_settings=bool(all(np.array_equal(params[k],other_p[k]) for k in ['v','a','b','c']))))
            print(f'AUDITED {setting}, d={d}, split={env_module.split_sizes(n_target)}, signal SD={f.std():.4f}',flush=True)
    write_csv(out/'signal_by_dimension.csv',signal_rows)
    write_csv(out/'recreated_test_diagnostics.csv',repeat_rows)
    write_csv(out/'design_checks.csv',design_checks)
    if not all(all(v for k,v in r.items() if k not in {'setting','d'}) for r in design_checks):
        raise AssertionError('A DGP consistency check failed')
    source_hashes={}
    for rel in ['config.py','dgp.py','benchmark.py','training.py','fit_cache.py','formal_engine.py',
                'dsnr_adapter.py','hmb_adapter.py','models/nets.py','run_exp/formal_settings_matched_g_v2.json']:
        path=a.project_root/rel
        if path.exists():source_hashes[rel]=hashlib.sha256(path.read_bytes()).hexdigest()
    metadata={'results':str(Path(a.results).resolve()),'read_mode':plan['_read_mode'],'master_seed':master,
        'noise_std':sigma,'dgp_file':str(dgp_path),'dgp_sha256':dgp_hash,
        'dgp_matches_frozen_plan':None if frozen_dgp_hash is None else frozen_dgp_hash==dgp_hash,
        'settings_in_plan':cfg,
        'source_sha256':source_hashes,'mc_size':a.mc_size,
        'caution':'Recreated diagnostics use the supplied code/seed, not saved predictions. CSV-only snapshots cannot independently authenticate the historical code/seed. Differences are conditional on the fixed DGPs; repeat IDs do not make the truth identical across d. No training or cache modification occurs.'}
    (out/'audit_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print('DONE '+str(out.resolve()),flush=True)


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Strict 2/2 V9 extension. Run, resume and verify use one frozen contract."""
import os
os.environ.setdefault('TF_DETERMINISTIC_OPS','1')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS','0')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse, contextlib, gc, hashlib, json, platform, shutil, signal, sys, time, traceback, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import cosine_similarity
import legacy_v9 as old
from training import fit_seen, Predictor, predict_batched

HERE=Path(__file__).resolve().parent
PACKAGE_ID='V9_STRICTZSL_EMA_COMPARISON_1'
LEGACY_HASH='3d3972837daf6993bc1885c341bdb712ab09525b6c1be6900cf859d5fefed172'
SEEDS=[42,43,44,45,46]
SETTINGS=dict(old.DEFAULT_SETTINGS,ema_decay=0.995,consistency_weight=0.1,consistency_ramp_epochs=5)
VARIANTS=list(old.NEURAL_ARMS)+['SMOTE_NoDB_Consistency']
LINEAR=['Ridge_Cosine','ESZSL','DEVISE_Linear']
PRIMARY_METRICS=['macro_recall','macro_f1','accuracy','worst_class_recall']
PROTOTYPES={k:np.array(v,np.float64) for k,v in old.HISTORICAL_PROTOTYPES_V7V8.items() if k!=5}
ALL_METRICS=['accuracy','balanced_accuracy','macro_f1','macro_precision','macro_recall','mcc','worst_class_recall']


def sha(path):
    return old.sha256_file(Path(path))


def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n')
    tmp.replace(path)


def versions():
    import sklearn,scipy,imblearn,keras
    return dict(python=platform.python_version(),tensorflow=tf.__version__,keras=keras.__version__,
                numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
                sklearn=sklearn.__version__,imblearn=imblearn.__version__,
                tensorflow_build=json.loads(json.dumps(tf.sysconfig.get_build_info())))


def configure_device(require_gpu=False):
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    gpus=tf.config.list_physical_devices('GPU')
    if require_gpu and not gpus:
        raise RuntimeError('GPU requested but TensorFlow sees no GPU. Check driver/setup; use --allow-cpu only intentionally.')
    for device in gpus:
        tf.config.experimental.set_memory_growth(device,True)
    tf.config.experimental.enable_op_determinism()
    # Exercise a real kernel before creating a long-running experiment.
    with tf.device('/GPU:0' if gpus else '/CPU:0'):
        test=tf.linalg.matmul(tf.ones((4,4)),tf.ones((4,4)))
        tf.debugging.assert_equal(test,tf.fill((4,4),4.))
    if require_gpu and 'GPU' not in test.device.upper():
        raise RuntimeError('GPU kernel silently fell back to CPU')
    return [tf.config.experimental.get_device_details(g).get('device_name',g.name) for g in gpus] or ['CPU']


def check_bundle():
    expected=json.loads((HERE/'bundle_hashes.json').read_text())
    for name,value in expected.items():
        if sha(HERE/name)!=value:
            raise RuntimeError('Changed/corrupt package file: '+name)
    if sha(HERE/'legacy_v9.py')!=LEGACY_HASH:
        raise RuntimeError('Legacy source identity mismatch')
    return expected


def make_contract(data_hash,parts,seeds,settings,source_hashes,devices,synthetic=False):
    return dict(package_id=PACKAGE_ID,synthetic=synthetic,dataset_sha256=data_hash,parts=parts,seeds=seeds,
                settings=settings,source_hashes=source_hashes,versions=versions(),devices=devices,
                training_variants=VARIANTS,linear_methods=LINEAR,
                prototypes={str(k):v.tolist() for k,v in PROTOTYPES.items()},
                prototype_status='historical_unvalidated_V7V8',
                main_comparison='SMOTE_NoDB_Consistency_teacher_vs_SMOTE_NoDB_EMA_teacher_Cosine',
                reference='SMOTE_NoDB_student_Cosine',
                evaluation='STRICT_ZSL_TWO_UNSEEN_CANDIDATES_ONLY',
                expected_primary_evaluations=len(parts)*len(seeds)*15,
                expected_training_jobs=len(parts)*len(seeds)*5,
                expected_job_groups=len(parts)*len(seeds)*6,
                benign='excluded',test_exposure='previously_inspected_exploratory_not_independent_confirmation')


def prepare_output(out,contract,resume=False):
    out=Path(out)
    if out.exists():
        if not resume:
            raise FileExistsError('Output exists; use a NEW folder or --resume for this package only')
        p=out/'contract.json'
        if not p.is_file() or json.loads(p.read_text())!=contract:
            raise RuntimeError('Resume contract mismatch. Old V9 outputs cannot be resumed by this extension.')
    else:
        if resume:
            raise FileNotFoundError('Resume directory does not exist')
        out.mkdir(parents=True,exist_ok=False)
        dump(out/'contract.json',contract)
    return out


@contextlib.contextmanager
def lock_run(out):
    import fcntl
    with (out/'.run.lock').open('a') as handle:
        try:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another process holds this run directory') from exc
        yield


def expected_evals(variant):
    if variant=='linear':
        return [(x,'native') for x in LINEAR]
    names=[variant+'_student'] if variant!='SMOTE_NoDB_Consistency' else [variant+'_teacher']
    if variant=='SMOTE_NoDB':
        names.append('SMOTE_NoDB_EMA_teacher')
    return [(n,s) for n in names for s in ['Cosine','SCST']]


def job_key(sid,seed,variant):
    return f'{sid}/seed{seed}/{variant}'


def commit_job(stage,target,contract_hash,key):
    checks={str(p.relative_to(stage)):sha(p) for p in stage.rglob('*') if p.is_file()}
    dump(stage/'complete.json',dict(contract_sha256=contract_hash,key=key,checksums=checks))
    stage.rename(target)


def verify_job(folder,contract_hash,key,expected):
    marker=folder/'complete.json'
    if not marker.is_file():
        raise RuntimeError('Incomplete job: '+str(folder))
    m=json.loads(marker.read_text())
    if m['contract_sha256']!=contract_hash or m['key']!=key:
        raise RuntimeError('Job identity mismatch: '+key)
    for name,digest in m['checksums'].items():
        p=folder/name
        if not p.is_file() or sha(p)!=digest:
            raise RuntimeError('Corrupt completed job; not reused: '+str(p))
    observed={(p.parent.parent.name,p.parent.name) for p in (folder/'eval').glob('*/*/predictions.csv')}
    if observed!=set(expected):
        raise RuntimeError('Wrong/missing model evaluations: '+key)
    return m


def write_split(folder,split,df,cols):
    target=folder
    folder=folder.with_name('.'+folder.name+'.partial')
    if folder.exists():shutil.rmtree(folder)
    folder.mkdir(parents=True,exist_ok=False)
    roles=np.full(len(df),'excluded_class',dtype=object)
    roles[np.isin(df.Class,split['seen'])]='excluded_seen_duplicate_or_conflict'
    for key,role in [('train_row_ids','seen_train'),('val_row_ids','seen_validation'),
                     ('seen_test_row_ids','seen_test_unused'),('test_row_ids','unseen_test')]:
        roles[split[key]]=role
    pd.DataFrame(dict(row_id=df._row_id,class_id=df.Class,role=roles)).to_csv(folder/'split_manifest.csv',index=False)
    np.savez_compressed(folder/'preprocessing.npz',mean=split['scaler'].mean_,scale=split['scaler'].scale_,features=np.array(cols))
    overlap=np.isin(split['test_hashes'],split['train_hashes'])
    pd.DataFrame(dict(row_id=split['test_row_ids'],matches_seen_training_hash=overlap)).to_csv(folder/'overlap.csv',index=False)
    dump(folder/'split_audit.json',split['audit'])
    dump(folder/'checksums.json',{p.name:sha(p) for p in folder.iterdir() if p.is_file()})
    folder.rename(target)


def validate_split(folder,split):
    for name,digest in json.loads((folder/'checksums.json').read_text()).items():
        if sha(folder/name)!=digest:
            raise RuntimeError('Corrupt saved split: '+str(folder))
    m=pd.read_csv(folder/'split_manifest.csv')
    for key,role in [('train_row_ids','seen_train'),('val_row_ids','seen_validation'),
                     ('seen_test_row_ids','seen_test_unused'),('test_row_ids','unseen_test')]:
        if set(m.loc[m.role==role,'row_id'])!=set(split[key]):
            raise RuntimeError('Split rows changed: '+role)
    if not m.loc[m.class_id==5,'role'].eq('excluded_class').all():
        raise RuntimeError('Benign entered this protocol')


def evaluate_save(folder,split,scores,method,scorer):
    if scores.shape!=(len(split['y_test']),2) or not np.isfinite(scores).all():
        raise RuntimeError('Invalid test scores')
    unseen=split['unseen'];pred=np.array(unseen)[scores.argmax(1)]
    overlap=np.isin(split['test_hashes'],split['train_hashes'])
    folder.mkdir(parents=True,exist_ok=False)
    pd.DataFrame(dict(row_id=split['test_row_ids'],true_class=split['y_test'],prediction=pred,
                      score_first=scores[:,0],score_second=scores[:,1],matches_seen_training_hash=overlap)
                 ).to_csv(folder/'predictions.csv',index=False)
    records=[];per=[]
    for subset,keep in [('primary',np.ones(len(pred),bool)),('no_train_hash_match',~overlap)]:
        if set(np.unique(split['y_test'][keep]))!=set(unseen):
            raise RuntimeError('Sensitivity subset lost a class')
        metrics,pc,cm=old.calculate_metrics(split['y_test'][keep],pred[keep],unseen)
        metrics['worst_class_recall']=float(pc.recall.min())
        records.append(dict(method=method,scorer=scorer,subset=subset,**metrics))
        pc['subset']=subset;per.append(pc)
        cm.to_csv(folder/f'confusion_{subset}.csv')
    dump(folder/'metrics.json',records)
    pd.concat(per).to_csv(folder/'per_class.csv',index=False)
    dump(folder/'candidate_classes.json',unseen)


def evaluate_neural(stage,split,model,name,settings):
    semantic=tf.keras.Model(model.inputs[0],model.get_layer('semantic_head').output)
    predictor=Predictor(semantic)
    cosine,z=old.cosine_inference(predictor,split['X_test'],split['unseen'],PROTOTYPES)
    evaluate_save(stage/'eval'/name/'Cosine',split,cosine,name,'Cosine')
    scst,z,weights,audit=old.scst_inference(predictor,split,settings,PROTOTYPES,old.ATTRIBUTE_NAMES_V7V8)
    weights.to_csv(stage/f'{name}_scst_weights.csv',index=False)
    dump(stage/f'{name}_scst_audit.json',audit)
    evaluate_save(stage/'eval'/name/'SCST',split,scst,name,'SCST')
    model.save_weights(stage/f'{name}.weights.h5')


def linear_job(stage,split,seed,settings):
    x=split['X_original'];y=split['y_original'];seen=split['seen']
    training_proto={c:PROTOTYPES[c] for c in seen}
    unseen_proto=old.prototype_matrix(PROTOTYPES,split['unseen'])
    ridge=Ridge(alpha=settings['ridge_alpha'],fit_intercept=True).fit(x,old.prototype_matrix(training_proto,y))
    es=old.fit_eszsl(x,y,seen,training_proto,settings['eszsl_gamma'],settings['eszsl_lambda'])
    rank,audit=old.fit_linear_ranking(x,y,split['X_val'],split['y_val'],seen,training_proto,'DEVISE_Linear',
                                    settings['ranking_regularization'],settings['ranking_margin'],settings['ranking_maxiter'],seed)
    if not audit['optimizer_success']:
        raise RuntimeError('Ranking optimizer failed')
    np.savez_compressed(stage/'linear_models.npz',ridge_coef=ridge.coef_,ridge_intercept=ridge.intercept_,eszsl=es,ranking=rank)
    dump(stage/'ranking_audit.json',audit)
    scores=[cosine_similarity(ridge.predict(split['X_test']),unseen_proto),split['X_test']@es@unseen_proto.T,
            split['X_test']@rank@unseen_proto.T]
    for method,score in zip(LINEAR,scores):
        evaluate_save(stage/'eval'/method/'native',split,score,method,'native')


def run_job(stage,split,seed,variant,settings,progress):
    stage.mkdir(parents=True,exist_ok=False)
    if variant=='linear':
        linear_job(stage,split,seed,settings);return
    variant_mode='consistency' if variant=='SMOTE_NoDB_Consistency' else 'baseline'
    arm='SMOTE_NoDB' if variant_mode=='consistency' else variant
    def epoch_callback(row):
        dump(stage/'last_epoch.json',row)
        if row['epoch']==1 or row['epoch']%5==0:
            print(f"{progress} epoch={row['epoch']} seen-val-loss={row['validation_loss']:.6f}",flush=True)
    student,teacher,history,audit=fit_seen(split['X_original'],split['y_original'],split['X_val'],split['y_val'],
        split['seen'],{c:PROTOTYPES[c] for c in split['seen']},seed,arm,settings,variant_mode,epoch_callback)
    history.to_csv(stage/'training_history.csv',index=False);dump(stage/'training_audit.json',audit)
    if variant_mode=='baseline':
        evaluate_neural(stage,split,student,variant+'_student',settings)
        if variant=='SMOTE_NoDB':
            evaluate_neural(stage,split,teacher,'SMOTE_NoDB_EMA_teacher',settings)
    else:
        evaluate_neural(stage,split,teacher,variant+'_teacher',settings)
        # Save student checkpoint for audit; not a test-selected extra candidate.
        student.save_weights(stage/'consistency_student_checkpoint.weights.h5')
    del student,teacher
    tf.keras.backend.clear_session();gc.collect()


def read_verified_evaluation(folder,unseen,manifest,overlap):
    if json.loads((folder/'candidate_classes.json').read_text())!=unseen:
        raise RuntimeError('Candidate labels mismatch')
    # Preserve adjacent IEEE-754 scores: the default parser can turn a strict
    # ordering into a tie and incorrectly disagree with the saved prediction.
    t=pd.read_csv(folder/'predictions.csv',float_precision='round_trip')
    expected=manifest.loc[manifest.role=='unseen_test',['row_id','class_id']]
    if not np.array_equal(t.row_id.to_numpy(),expected.row_id.to_numpy()) or not np.array_equal(t.true_class,expected.class_id):
        raise RuntimeError('Test identities/labels mismatch: '+str(folder))
    scores=t[['score_first','score_second']].to_numpy()
    if not np.isfinite(scores).all() or not np.array_equal(np.array(unseen)[scores.argmax(1)],t.prediction):
        raise RuntimeError('Scores and predictions disagree')
    if not np.array_equal(t.row_id,overlap.row_id) or not np.array_equal(t.matches_seen_training_hash,overlap.matches_seen_training_hash):
        raise RuntimeError('Sensitivity membership differs from frozen split')
    records=json.loads((folder/'metrics.json').read_text())
    if len(records)!=2 or {r['subset'] for r in records}!={'primary','no_train_hash_match'}:
        raise RuntimeError('Metric subsets missing')
    for r in records:
        keep=np.ones(len(t),bool) if r['subset']=='primary' else ~t.matches_seen_training_hash.to_numpy(bool)
        if set(t.true_class[keep])!=set(unseen):raise RuntimeError('A test subset lost a class')
        metrics,pc,cm=old.calculate_metrics(t.true_class[keep],t.prediction[keep],unseen)
        metrics['worst_class_recall']=float(pc.recall.min())
        for k in ALL_METRICS:
            if not np.isclose(metrics[k],r[k],rtol=0,atol=1e-10):
                raise RuntimeError('Metric recomputation failed: '+k)
        if metrics['prediction_collapse']!=r['prediction_collapse']:
            raise RuntimeError('Collapse diagnostic mismatch')
        saved_pc=pd.read_csv(folder/'per_class.csv')
        saved_pc=saved_pc[saved_pc.subset==r['subset']].drop(columns='subset').reset_index(drop=True)
        pd.testing.assert_frame_equal(pc,saved_pc,check_exact=False,atol=1e-10,rtol=0)
        saved_cm=pd.read_csv(folder/f'confusion_{r["subset"]}.csv',index_col=0)
        pd.testing.assert_frame_equal(cm,saved_cm)
    return records


def collect_verified(out,contract):
    ch=sha(out/'contract.json');rows=[];perclass=[]
    for part in contract['parts']:
        sid=part['split_id']
        for seed in contract['seeds']:
            sf=out/'splits'/sid/f'seed{seed}'
            for n,h in json.loads((sf/'checksums.json').read_text()).items():
                if sha(sf/n)!=h:raise RuntimeError('Split integrity failed')
            manifest=pd.read_csv(sf/'split_manifest.csv')
            overlap=pd.read_csv(sf/'overlap.csv')
            if manifest.row_id.duplicated().any():raise RuntimeError('Duplicate split row ID')
            if not manifest.loc[manifest.class_id==5,'role'].eq('excluded_class').all():raise RuntimeError('Benign found')
            for role in ['seen_train','seen_validation','seen_test_unused']:
                if set(manifest.loc[manifest.role==role,'class_id'])!=set(part['seen']):raise RuntimeError('Seen split label mismatch')
            if set(manifest.loc[manifest.role=='unseen_test','class_id'])!=set(part['unseen']):raise RuntimeError('Unseen split label mismatch')
            audits={}
            for variant in ['linear']+VARIANTS:
                key=job_key(sid,seed,variant);folder=out/'jobs'/key
                verify_job(folder,ch,key,expected_evals(variant))
                if variant in ['SMOTE_NoDB','SMOTE_NoDB_Consistency']:
                    audits[variant]=json.loads((folder/'training_audit.json').read_text())
                for method,scorer in expected_evals(variant):
                    ef=folder/'eval'/method/scorer
                    for r in read_verified_evaluation(ef,part['unseen'],manifest,overlap):
                        if r['method']!=method or r['scorer']!=scorer:raise RuntimeError('Method identity mismatch')
                        rows.append(dict(split=sid,seed=seed,**r))
                    pc=pd.read_csv(ef/'per_class.csv');pc['split']=sid;pc['seed']=seed;pc['method']=method;pc['scorer']=scorer
                    perclass.append(pc)
            if audits['SMOTE_NoDB']['initial_student_sha256']!=audits['SMOTE_NoDB_Consistency']['initial_student_sha256']:
                raise RuntimeError('Matched neural initialization differs')
    result=pd.DataFrame(rows)
    if result.duplicated(['split','seed','method','scorer','subset']).any():raise RuntimeError('Duplicate evaluation key')
    if len(result[result.subset=='primary'])!=contract['expected_primary_evaluations']:raise RuntimeError('Missing primary evaluations')
    return result,pd.concat(perclass,ignore_index=True)


def summaries(out,result,perclass,contract):
    result.to_csv(out/'all_metrics.csv',index=False);perclass.to_csv(out/'per_class_all.csv',index=False)
    group=['method','scorer','subset'];metrics=PRIMARY_METRICS
    splits=result.groupby(group+['split'])[metrics].mean().reset_index()
    splits.to_csv(out/'per_split_means.csv',index=False)
    seedmeans=result.groupby(group+['seed'])[metrics].mean().reset_index()
    seedmeans.to_csv(out/'per_seed_means.csv',index=False)
    summary=seedmeans.groupby(group)[metrics].agg(['mean','std']).reset_index()
    summary.columns=['_'.join(t).rstrip('_') if isinstance(t,tuple) else t for t in summary.columns]
    summary.to_csv(out/'paper_summary.csv',index=False)
    pairs=[]
    comparisons=[('SMOTE_NoDB_EMA_teacher','SMOTE_NoDB_student','EMA_minus_student'),
                 ('SMOTE_NoDB_Consistency_teacher','SMOTE_NoDB_EMA_teacher','consistency_minus_EMA'),
                 ('SMOTE_NoDB_Consistency_teacher','SMOTE_NoDB_student','consistency_minus_student')]
    for high,low,label in comparisons:
        a=result[result.method==high];b=result[result.method==low]
        joined=a.merge(b,on=['split','seed','scorer','subset'],suffixes=('_high','_low'),validate='one_to_one')
        for _,r in joined.iterrows():
            row={k:r[k] for k in ['split','seed','scorer','subset']};row['comparison']=label
            row.update({k+'_difference':r[k+'_high']-r[k+'_low'] for k in metrics});pairs.append(row)
    pd.DataFrame(pairs).to_csv(out/'paired_differences.csv',index=False)
    primary=summary[summary.subset=='primary']
    lines=['# Strict ZSL results — exploratory','',
           'Historical prototypes are unvalidated. All six pair splits were previously exposed.',
           'Mean and standard deviation below are across seed-level means, each averaged over all splits.',
           'Overlapping splits/seeds are not independent tasks; no automatic significance or novelty claim.','',
           '| Method | Scorer | Unseen macro recall % | Macro-F1 % |','|---|---|---:|---:|']
    for _,r in primary.iterrows():
        sd=r.macro_recall_std
        lines.append(f'| {r.method} | {r.scorer} | {100*r.macro_recall_mean:.2f} ± {100*sd:.2f} | {100*r.macro_f1_mean:.2f} |')
    lines+=['','65% is a user target, not a stopping, tuning or acceptance criterion.',
            'Computational completion does not imply a successful improvement or publication-ready novelty.']
    (out/'RESULTS_README.md').write_text('\n'.join(lines)+'\n')


def make_archive(out):
    # Portable analysis archive excludes large weight files; they remain on server.
    dest=out/'results.zip';tmp=out/'results.zip.tmp'
    members=[p for p in out.rglob('*') if p.is_file() and p.name not in ['results.zip','results.zip.tmp','SUCCESS.json','ISSUE.json','final_outputs_checksums.json','.run.lock'] and not p.name.endswith('.weights.h5') and '.staging' not in p.parts]
    hashes={str(p.relative_to(out)):sha(p) for p in members}
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in members:z.write(p,str(p.relative_to(out)))
        z.writestr('archive_checksums.json',json.dumps(hashes,indent=2))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:raise RuntimeError('Output ZIP integrity failure')
    tmp.replace(dest)
    return sha(dest)


def verify_final_outputs(out,contract):
    marker=json.loads((out/'SUCCESS.json').read_text())
    if marker['contract_sha256']!=sha(out/'contract.json') or marker['verified_primary_evaluations']!=contract['expected_primary_evaluations']:
        raise RuntimeError('Success marker does not match run')
    if marker['final_outputs_sha256']!=sha(out/'final_outputs_checksums.json'):
        raise RuntimeError('Final output manifest mismatch')
    for name,digest in json.loads((out/'final_outputs_checksums.json').read_text()).items():
        if sha(out/name)!=digest:raise RuntimeError('Changed/missing final output: '+name)
    if marker['results_zip_sha256'] is not None:
        if sha(out/'results.zip')!=marker['results_zip_sha256']:raise RuntimeError('Results archive checksum mismatch')
        with zipfile.ZipFile(out/'results.zip') as z:
            if z.testzip() is not None:raise RuntimeError('Results archive failed CRC check')


def execute(df,cols,out,contract,resume=False,package_results=True):
    out=prepare_output(out,contract,resume)
    with lock_run(out):
        # Existing success is never silently trusted: all jobs are rechecked.
        for marker in ['SUCCESS.json','ISSUE.json']:
            if (out/marker).exists():(out/marker).unlink()
        try:
            ch=sha(out/'contract.json');start=time.perf_counter();done=0
            if not (out/'environment.json').exists():
                import importlib.metadata as metadata
                installed={d.metadata['Name']:d.version for d in metadata.distributions() if d.metadata['Name']}
                dump(out/'environment.json',dict(platform=platform.platform(),machine=platform.machine(),
                    processor=platform.processor(),python=sys.version,installed_packages=dict(sorted(installed.items())),
                    cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES','not explicitly set'),
                    deterministic_ops=os.environ.get('TF_DETERMINISTIC_OPS'),
                    tensorflow_build=contract['versions']['tensorflow_build']))
            source=out/'source'
            if not source.exists():
                source.mkdir()
                for name in contract['source_hashes']:
                    (source/name).parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(HERE/name,source/name)
            for name,digest in contract['source_hashes'].items():
                if sha(source/name)!=digest:raise RuntimeError('Source snapshot changed')
            for part in contract['parts']:
                for seed in contract['seeds']:
                    split=old.prepare_split(df,cols,part,seed,contract['settings'])
                    sf=out/'splits'/part['split_id']/f'seed{seed}'
                    if sf.exists():validate_split(sf,split)
                    else:write_split(sf,split,df,cols)
                    for variant in ['linear']+VARIANTS:
                        key=job_key(part['split_id'],seed,variant);target=out/'jobs'/key
                        if target.exists():
                            verify_job(target,ch,key,expected_evals(variant))
                            print('VERIFIED REUSE',key,flush=True)
                        else:
                            stage=out/'.staging'/key
                            # Only this package's uncommitted staging job is restarted.
                            if stage.exists():shutil.rmtree(stage)
                            print('START',key,flush=True)
                            run_job(stage,split,seed,variant,contract['settings'],key)
                            target.parent.mkdir(parents=True,exist_ok=True)
                            commit_job(stage,target,ch,key)
                            verify_job(target,ch,key,expected_evals(variant))
                        done+=1
                        dump(out/'progress.json',dict(completed_job_groups=done,expected_job_groups=contract['expected_job_groups'],last_job=key,elapsed_this_invocation_seconds=time.perf_counter()-start))
                        print(f'JOB COMPLETE {done}/{contract["expected_job_groups"]}: {key}',flush=True)
            result,per=collect_verified(out,contract)
            summaries(out,result,per,contract)
            archive_hash=make_archive(out) if package_results else None
            final_names=['all_metrics.csv','per_class_all.csv','per_split_means.csv','per_seed_means.csv','paper_summary.csv','paired_differences.csv','RESULTS_README.md','environment.json']
            if package_results:final_names.append('results.zip')
            dump(out/'final_outputs_checksums.json',{n:sha(out/n) for n in final_names})
            dump(out/'SUCCESS.json',dict(status='SYNTHETIC_ENGINEERING_TEST_ONLY' if contract['synthetic'] else 'ALL_CODE_SUCCESSFULLY_RUN',synthetic=contract['synthetic'],
                verified_primary_evaluations=contract['expected_primary_evaluations'],
                verified_job_groups=contract['expected_job_groups'],
                contract_sha256=ch,results_zip_sha256=archive_hash,
                final_outputs_sha256=sha(out/'final_outputs_checksums.json'),
                scientific_status='EXPLORATORY_NOT_VALIDATED_NOVELTY',
                seconds_this_invocation=time.perf_counter()-start))
            verify_final_outputs(out,contract)
            print('SYNTHETIC SMOKE TEST SUCCESSFUL — NOT RESEARCH RESULTS' if contract['synthetic'] else 'ALL THE CODE SUCCESSFULLY RUN — ALL EXPECTED RESULTS VERIFIED',flush=True)
            print('Results directory:',out,flush=True)
            return result
        except BaseException as exc:
            (out/'SUCCESS.json').unlink(missing_ok=True)
            dump(out/'ISSUE.json',dict(status='ISSUE',error=repr(exc),traceback=traceback.format_exc()))
            raise


def synthetic_data():
    rng=np.random.default_rng(2511)
    x=rng.poisson(3,size=(120,12)).astype(float)
    df=pd.DataFrame(x,columns=[f'f{i}' for i in range(12)])
    df['Class']=np.repeat([1,2,3,4,5],24);df['_row_id']=np.arange(len(df))
    return df,[f'f{i}' for i in range(12)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv',default='/path/to/your/feature_vectors_syscallsbinders_frequency_5_Cat.csv')
    p.add_argument('--out',required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--allow-cpu',action='store_true',help='Otherwise fail if an NVIDIA GPU is not available')
    p.add_argument('--smoke',action='store_true',help='Synthetic one-split/one-seed two-epoch engineering test; NEVER research results')
    p.add_argument('--verify-only',action='store_true',help='Recompute every saved metric; no fitting')
    args=p.parse_args()
    bundle=check_bundle()
    if args.verify_only:
        out=Path(args.out).resolve();contract=json.loads((out/'contract.json').read_text())
        if contract['package_id']!=PACKAGE_ID:raise RuntimeError('Not a compatible run')
        if contract['source_hashes']!=bundle:raise RuntimeError('Package version differs from run')
        with lock_run(out):
            try:
                result,per=collect_verified(out,contract)
                verify_final_outputs(out,contract)
                print(f'VERIFICATION SUCCESSFUL: {len(result[result.subset=="primary"])} primary evaluations',flush=True)
            except BaseException as exc:
                (out/'SUCCESS.json').unlink(missing_ok=True)
                dump(out/'ISSUE.json',dict(status='ISSUE',error=repr(exc),traceback=traceback.format_exc()))
                raise
        return
    devices=configure_device(not args.allow_cpu and not args.smoke)
    settings=dict(SETTINGS);parts=old.build_partitions('primary');seeds=SEEDS
    if args.smoke:
        df,cols=synthetic_data();digest=hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
        parts=parts[:1];seeds=[42];settings.update(max_epochs=2,ranking_maxiter=2)
    else:
        df,cols,digest=old.load_and_validate_dataset(Path(args.csv))
    contract=make_contract(digest,parts,seeds,settings,bundle,devices,args.smoke)
    print('PROTOTYPE STATUS: HISTORICAL / UNVALIDATED. Target 65% is not guaranteed.',flush=True)
    execute(df,cols,Path(args.out).resolve(),contract,args.resume)


if __name__=='__main__':
    def interrupted(sig,frame):raise KeyboardInterrupt(f'Signal {sig}')
    signal.signal(signal.SIGTERM,interrupted)
    try:
        main()
    except BaseException as exc:
        if isinstance(exc,SystemExit) and exc.code==0:raise
        print('ISSUE HAI — RUN DID NOT COMPLETE SUCCESSFULLY:',str(exc),file=sys.stderr,flush=True)
        traceback.print_exc()
        sys.exit(130 if isinstance(exc,KeyboardInterrupt) else 1)

"""Train small LSTM/current-frame MLP, tune on validation, evaluate once on test."""
import argparse
import copy
import json
from pathlib import Path
import pickle
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import precision_recall_fscore_support, average_precision_score
from src.data.load_pie_annotations import load_config
from src.crossing.data import prepare, windows


class CrossingNet(nn.Module):
    def __init__(self, kind, features, hidden):
        super().__init__()
        self.kind = kind
        if kind == 'lstm':
            self.encoder = nn.LSTM(features, hidden, batch_first=True)
        elif kind == 'gru':
            self.encoder = nn.GRU(features, hidden, batch_first=True)
        else:
            self.encoder = nn.Sequential(nn.Linear(features,hidden),nn.ReLU())
        self.head = nn.Linear(hidden,1)

    def forward(self,x):
        if self.kind in ('lstm', 'gru'):
            z,_ = self.encoder(x); z = z[:,-1]
        else:
            z = self.encoder(x[:,-1])
        return self.head(z).squeeze(-1)


def probability(model,x,batch=1024):
    model.eval()
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(model(torch.from_numpy(x[i:i+batch]))).numpy()
                               for i in range(0,len(x),batch)])


def score(y,pred):
    p,r,f,_ = precision_recall_fscore_support(y,pred,average='binary',zero_division=0)
    return dict(precision=float(p),recall=float(r),f1=float(f))


def tune(y,p,candidates):
    rows = [dict(threshold=float(t),**score(y,p>=t)) for t in candidates]
    return max(rows,key=lambda r:(r['f1'],r['precision'],r['threshold'])),rows


def event_metrics(y,pred,meta,tracks,cfg):
    """Events require at least one eligible forecast window in the preceding second.

    Lead is earliest correct warning within that one-second horizon. False
    escalations count starts of contiguous false-positive runs, resetting at gaps.
    Exposure is pedestrian-window seconds, not driving time (tracks may overlap).
    """
    horizon = cfg['crossing']['horizon_s']*cfg['data']['fps']
    leads=[]; missed=0; eligible=0; false_runs=0
    for ti in np.unique(meta[:,0]):
        take = np.flatnonzero(meta[:,0]==ti)
        ix = meta[take,1]; t=tracks[ti]; f=t['frames'][ix]
        positive = y[take]>0
        if positive.any():
            eligible+=1
            hit=positive & pred[take]
            if hit.any():
                leads.append(float((t['onsets'][0]-f[hit][0])/cfg['data']['fps']))
            else:
                missed+=1
        false = pred[take] & ~positive
        previous=False; last=-np.inf
        for frame,flag in zip(f,false):
            if flag and (not previous or frame-last>cfg['crossing']['endpoint_stride_frames']):
                false_runs+=1
            previous=flag; last=frame
    return dict(eligible_crossings=eligible,missed_crossings=missed,detected_crossings=eligible-missed,
                mean_warning_lead_s=float(np.mean(leads)) if leads else None,
                median_warning_lead_s=float(np.median(leads)) if leads else None,
                false_escalations=false_runs,false_positive_windows=int((pred & (y==0)).sum()),
                evaluated_pedestrian_seconds=len(y)*cfg['crossing']['endpoint_stride_frames']/cfg['data']['fps'])


def fit_on_validation(kind,x,y,vx,vy,c,seed):
    """Select size, epoch and threshold using only training and validation windows."""
    candidates=[]
    winner=None
    for hidden in c['hidden_dims']:
        torch.manual_seed(seed)
        model=CrossingNet(kind,x.shape[-1],hidden)
        optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
        loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((y==0).sum()/max(1,y.sum()))))
        best_loss=np.inf; saved=None; bad=0; history=[]
        for epoch in range(c['epochs']):
            model.train(); order=np.random.default_rng(seed+epoch).permutation(len(y)); total=0
            for start in range(0,len(y),c['batch_size']):
                idx=order[start:start+c['batch_size']]
                optimizer.zero_grad(); loss=loss_fn(model(torch.from_numpy(x[idx])),torch.from_numpy(y[idx]))
                loss.backward(); optimizer.step(); total+=loss.item()*len(idx)
            vp=probability(model,vx)
            # Validation BCE chooses epoch; validation F1 chooses hidden size and threshold.
            clipped=np.clip(vp,1e-7,1-1e-7)
            val_loss=float(-(vy*np.log(clipped)+(1-vy)*np.log(1-clipped)).mean())
            history.append(dict(epoch=epoch+1,train_loss=total/len(y),val_bce=val_loss))
            if val_loss < best_loss:
                best_loss=val_loss; saved=copy.deepcopy(model.state_dict()); best_epoch=epoch+1; bad=0
            else:
                bad+=1
            print(f'{kind} hidden={hidden} epoch={epoch+1} val_bce={val_loss:.4f}',flush=True)
            if bad>=c['patience']:
                break
        model.load_state_dict(saved)
        chosen,thresholds=tune(vy,probability(model,vx),c['threshold_candidates'])
        row=dict(model=kind,hidden=hidden,best_epoch=best_epoch,validation=chosen,history=history,thresholds=thresholds)
        candidates.append(row)
        if winner is None or chosen['f1']>winner['validation']['f1']:
            winner=row; best_model=copy.deepcopy(model)
    return best_model,winner,candidates


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--rebuild',action='store_true'); args=parser.parse_args()
    cfg=load_config(); c=cfg['crossing']; seed=cfg['seed']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(c['cpu_threads']); torch.use_deterministic_algorithms(True)
    output=Path(c['report_dir']); output.mkdir(parents=True,exist_ok=True)
    modeldir=Path(c['models_dir']); modeldir.mkdir(parents=True,exist_ok=True)
    cache=Path(c['output_dir'])/'tracks.pkl'
    tracks=prepare(cfg) if args.rebuild or not cache.exists() else pickle.loads(cache.read_bytes())
    data={s:windows(t,cfg) for s,t in tracks.items()}
    counts={s:dict(windows=len(y),positives=int(y.sum()),negatives=int((y==0).sum())) for s,(_,y,_) in data.items()}
    (output/'counts.json').write_text(json.dumps(counts,indent=2)); print(counts,flush=True)
    # Fit normalization on training observations only; validation/test never fit preprocessing.
    train_x=data['train'][0]
    mean=train_x.reshape(-1,train_x.shape[-1]).mean(0)
    scale=train_x.reshape(-1,train_x.shape[-1]).std(0).clip(min=1e-6)
    data={s:(((x-mean)/scale).astype('float32'),y,m) for s,(x,y,m) in data.items()}
    x,y,_=data['train']; vx,vy,_=data['val']
    candidates=[]; best={}; predictions={}; results=[]
    for kind in ('mlp','lstm'):
        best_model,winner,trials=fit_on_validation(kind,x,y,vx,vy,c,seed)
        candidates.extend(trials)
        best[kind]=winner
        torch.save(dict(state_dict=best_model.state_dict(),kind=kind,hidden=winner['hidden'],
                        mean=mean.tolist(),scale=scale.tolist(),features=c['features'],
                        threshold=winner['validation']['threshold'],config=c,seed=seed),modeldir/f'{kind}.pt')
        testx,testy,meta=data['test']; p=probability(best_model,testx)
        predictions[kind]=p
        pred=p>=winner['validation']['threshold']
        results.append(dict(model=kind,threshold=winner['validation']['threshold'],**score(testy,pred),
                            average_precision=float(average_precision_score(testy,p)),
                            **event_metrics(testy,pred,meta,tracks['test'],cfg)))
    # Same held-out windows for all controllers; thresholds are chosen on validation only.
    for method,key in [('raw_ttc','ttc_raw'),('smoothed_ttc','ttc_smooth')]:
        _,valy,valmeta=data['val']
        valttc=np.array([tracks['val'][ti][key][i] for ti,i in valmeta])
        options=[dict(threshold=float(t),**score(valy,valttc<=t)) for t in c['ttc_threshold_candidates_s']]
        chosen=max(options,key=lambda r:(r['f1'],r['precision'])); best[method]=dict(validation=chosen,candidates=options)
        testttc=np.array([tracks['test'][ti][key][i] for ti,i in meta]); pred=testttc<=chosen['threshold']
        predictions[method]=pred.astype(float)
        results.append(dict(model=method,threshold=chosen['threshold'],**score(testy,pred),
                            **event_metrics(testy,pred,meta,tracks['test'],cfg)))
    # Crossing-aware controller escalates when the validation-tuned LSTM predicts onset.
    # Existing AVAS model supplies tone parameters separately; no fabricated risk ground truth.
    aware=copy.deepcopy(next(r for r in results if r['model']=='lstm')); aware['model']='crossing_aware'
    results.append(aware)
    pd.DataFrame(results).to_csv(output/'metrics.csv',index=False)
    audit=dict(seed=seed,counts=counts,selected=best,candidates=candidates,
               task='First observed 0->1 crossing onset in (t,t+1s], only currently non-crossing windows',
               features=c['features'],test_used_for_tuning=False)
    (output/'training.json').write_text(json.dumps(audit,indent=2))
    test_rows=[]
    for k,(ti,i) in enumerate(meta):
        t=tracks['test'][ti]
        test_rows.append(dict(recording=t['recording'],ped_id=t['ped_id'],frame=int(t['frames'][i]),label=int(testy[k]),
                              **{name:float(p[k]) for name,p in predictions.items()}))
    pd.DataFrame(test_rows).to_csv(output/'test_predictions.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    Path(cfg['models']['figures_dir']).mkdir(parents=True,exist_ok=True)
    plot=pd.DataFrame(results).set_index('model')[['precision','recall','f1']]
    plot.plot.bar(ylim=(0,1),rot=15,figsize=(9,4)); plt.ylabel('Held-out onset forecast metric'); plt.tight_layout()
    plt.savefig(Path(cfg['models']['figures_dir'])/'crossing_comparison.png'); plt.close()
    print(pd.DataFrame(results).to_string(index=False),flush=True)
    Path('reports/checkpoints/02-training.json').write_text(json.dumps(dict(stage='training_and_evaluation',counts=counts,results=results),indent=2))

if __name__=='__main__':
    main()

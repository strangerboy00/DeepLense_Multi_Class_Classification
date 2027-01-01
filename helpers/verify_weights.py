"""Reload all four trained models. Check predictions and one-pixel shift sensitivity."""
import argparse
from pathlib import Path
import json
import nbformat
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import deeplense_common as dl

BASE=Path(__file__).resolve().parents[1]
OUT=BASE/'results'
device=dl.setup(42)
views=dl.orientations(150,device)

def load_predictor(tag, saved):
    cnn=dl.restore_cnn(saved,device)
    if tag in ('V1','V2'):
        return lambda x:dl.cnn_predict(cnn,x,views)
    if tag=='V3':
        head=dl.CorrectionHead(233).to(device)
        head.load_state_dict(saved['head'])
        head.eval()
        def predict(x):
            return head(*dl.pooled_features(cnn,x.to(device),views)).softmax(1).cpu().numpy()
        return predict
    b=nbformat.read(next((BASE/'notebooks').glob('V4*.ipynb')),4)
    env=dict(torch=torch,nn=nn,F=F,dl=dl,device=device,views=views,backbone=cnn)
    # Only V4 definitions and lens geometry. Exclude all optimizer, trainer and data cells.
    for i in (11,13,15,17,21,23,25):
        exec(compile(b.cells[i].source,f"V4 cell {i}",'exec'),env)
    net=env['ResidualClassifier'](dl.CorrectionHead(233)).to(device,memory_format=torch.channels_last)
    net.load_state_dict(saved['classifier'])
    env['model']=net.eval()
    exec(b.cells[43].source.split('\ntest_probs =')[0],env)
    return env['predict']

@torch.inference_mode()
def verify():
    run=dl.current_run()
    data=dl.load_data(run)
    assert not data.quick
    result={}
    ids=np.r_[0:32,2500:2532,5000:5032]
    # Read directly from the original dataset, bypassing optional caches.
    samples=torch.tensor(np.stack([dl.read_image(data.test.dataset.paths[i]) for i in ids]))
    for tag in ('V1','V2','V3','V4'):
        saved=dl.load_stage(run,tag)
        predict=load_predictor(tag,saved)
        z=np.load(OUT/f'{tag}_predictions.npz',allow_pickle=False)
        reloaded=np.concatenate([predict(x) for x in samples.split(16)])
        delta=float(abs(reloaded-z['test'][ids]).max())
        changed=int((reloaded.argmax(1)!=z['test'][ids].argmax(1)).sum())
        assert changed==0 and delta<1e-3,(tag,delta,changed)
        y=data.labels[data.val_idx]
        original=dl.scores(y,z['val'])
        shifted=[]
        for x,_ in data.val:
            right=F.pad(x,(1,0,0,0),mode='reflect')[:,:,:,:150].contiguous()
            shifted.append(predict(right))
        moved=dl.scores(y,np.concatenate(shifted))
        result[tag]=dict(test_reloaded=len(ids),changed=changed,max_difference=delta,
                         validation_size=len(y),validation_accuracy=original[0],validation_auc=original[1],
                         right_1px_accuracy=moved[0],right_1px_auc=moved[1])
        print(tag,result[tag],flush=True)
        (OUT/'reload_and_shift.json').write_text(json.dumps(result,indent=2))
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints-only", action="store_true",
                        help="Load all stages and check split and parent IDs without any dataset.")
    if parser.parse_args().checkpoints_only:
        run = dl.current_run()
        for tag in ("V1", "V2", "V3", "V4"):
            load_predictor(tag, dl.load_stage(run, tag))
        print("All four models loaded with matching split and parent IDs.")
    else:
        verify()

"""Verify the source file manifest, split and duplicate pixel counts for the full run."""
from pathlib import Path
import json, hashlib, os
import numpy as np
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parents[1]
CLASSES = ["no","sphere","vort"]

def dataset_root():
    """Resolve local data independently of shared checkpoints and the working directory."""
    override = os.environ.get("DEEPLENSE_DATASET")
    root = Path(override).expanduser() if override else BASE / "dataset"
    if not root.is_absolute():
        root = BASE / root
    if not all((root / part).is_dir() for part in ("train", "val")):
        raise FileNotFoundError(
            "Put train/ and val/ in the project dataset/ folder or set "
            "DEEPLENSE_DATASET to the directory containing both folders."
        )
    return root.resolve()


def matching_cache(paths, split):
    """Use an existing pixel array only for a matching ordered source manifest."""
    digest = hashlib.sha256()
    stats = {}
    for directory in sorted(set(p.parent for p in paths)):
        with os.scandir(directory) as files:
            stats.update({e.name + '/' + directory.name:e.stat() for e in files if e.name.endswith('.npy')})
    for p in paths:
        info=stats[p.name + '/' + p.parent.name]
        digest.update(f"{p} {info.st_size} {info.st_mtime_ns}\n".encode())
    cache=BASE/'.cache'/f"{split}-{digest.hexdigest()[:16]}.npy"
    if not cache.exists():return None
    pixels=np.load(cache,mmap_mode='c',allow_pickle=False)
    if pixels.shape!=(len(paths),1,150,150) or pixels.dtype!=np.float32:
        raise ValueError("Unexpected shape or dtype in local pixel cache")
    print("Matched original",split,"manifest",digest.hexdigest(),flush=True)
    return pixels

def audit():
    root=dataset_root()
    seen=[]
    result={}
    for split,count in [('train',10000),('val',2500)]:
        paths=[p for c in CLASSES for p in sorted((root/split/c).glob("*.npy"))]
        assert len(paths)==count*3
        samples=matching_cache(paths,split)
        if samples is None:
            samples=(np.load(p,allow_pickle=False).astype('float32') for p in paths)
        digests=[hashlib.sha256(x.tobytes()).digest() for x in samples]
        seen.extend(digests)
        result[split]=dict(count=len(paths),unique=len(set(digests)))
    train,val=train_test_split(np.arange(30000),test_size=.1,random_state=42,stratify=np.repeat(np.arange(3),10000))
    tr,va,te=({seen[i] for i in idx} for idx in [train,val,range(30000,37500)])
    result['overlap']=dict(train_val=len(tr&va),train_test=len(tr&te),val_test=len(va&te))
    result['unique_float32_images']=len(set(seen))
    print(result)
    (BASE/'results/input_audit.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    audit()

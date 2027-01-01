"""Execute the full notebooks in isolated Python processes, preserving plots and metrics."""
from pathlib import Path
import os, sys, datetime, time, json, subprocess, traceback, base64, io, contextlib
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'results'
OUTPUT.mkdir(exist_ok=True)
os.environ['MPLBACKEND']='Agg'
os.environ['MPLCONFIGDIR']=str(ROOT/'.cache/matplotlib')
os.environ['PYTHONIOENCODING']='utf-8'
os.environ['PYTHONDONTWRITEBYTECODE']='1'

def run_notebook(path):
    import nbformat as nb, numpy as np, torch
    import matplotlib.pyplot as plt
    os.chdir(path.parent)
    book=nb.read(path,4)
    ns={'__name__':'__main__'}
    tag=path.name[:2]
    counter=0
    started=time.monotonic()
    def show(*args,**kwargs):
        for n in plt.get_fignums():
            buf=io.BytesIO()
            plt.figure(n).savefig(buf,format='png',dpi=112,bbox_inches='tight')
            cell.outputs.append(nb.v4.new_output('display_data',data={'image/png':base64.b64encode(buf.getvalue()).decode()},metadata={}))
        plt.close('all')
    plt.show=show
    class Tee(io.StringIO):
        def write(self,s):
            sys.__stdout__.write(s)
            sys.__stdout__.flush()
            return super().write(s)
    for i,cell in enumerate(book.cells):
        if cell.cell_type!='code':continue
        print(f"{datetime.datetime.now():%H:%M:%S} {tag} cell {i} {book.cells[i-1].source.splitlines()[0]}",flush=True)
        cell.outputs=[]
        counter+=1
        cell.execution_count=counter
        buf=Tee()
        with contextlib.redirect_stdout(buf):
            exec(compile(cell.source,f'{path.name} cell {i}','exec'),ns)
        if buf.getvalue():
            cell.outputs.insert(0,nb.v4.new_output("stream",name="stdout",text=buf.getvalue()))
        if 'QUICK_CHECK' in ns:assert not ns['QUICK_CHECK']
        if 'data' in ns:
            data=ns['data']
            assert (len(data.train_idx),len(data.val_idx),len(data.test_labels))==(27000,3000,7500)
        if i==4 and tag!='V1':
            last=ns['previous']
            assert all(torch.equal(v.cpu(),last['backbone'][k]) for k,v in ns['backbone'].state_dict().items())
            if tag=='V4':
                assert all(torch.equal(v.cpu(),last['head'][k]) for k,v in ns['head'].state_dict().items())
        tmp=path.with_suffix('.partial')
        nb.write(book,tmp)
        tmp.replace(path)
    nb.validate(book)
    loaded=ns['dl'].load_stage(ns['run'],tag)
    record=dict(metrics=ns['metrics'],split=loaded['split'],stage=tag,history=loaded['history'],
                parents=loaded['parents'],id=loaded['id'],seconds=time.monotonic()-started,
                weights=str(ns['run'].name),torch=str(torch.__version__),device=torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu')
    (OUTPUT/(tag+'.json')).write_text(json.dumps(record,indent=2),encoding='utf8')
    np.savez_compressed(OUTPUT/(tag+'_predictions.npz'),train_idx=data.train_idx,val_idx=data.val_idx,
        labels=data.labels,test_labels=data.test_labels,train=ns['train_probs'],val=ns['val_probs'],test=ns['test_probs'])
    print(tag,'DONE',record['seconds'],flush=True)
if __name__=='__main__':
    if sys.argv[1:2]==['--stage']:
        run_notebook(Path(sys.argv[2]))
    else:
        with open(OUTPUT/'training.log','a',encoding='utf8',buffering=1) as log:
            for path in sorted((ROOT/'notebooks').glob('V*.ipynb')):
                if sys.argv[1:] and path.name[:2] not in sys.argv[1:]:continue
                print(datetime.datetime.now(),path.name,'START',file=log)
                subprocess.run([sys.executable,'-X','utf8','-u',str(Path(__file__).resolve()),'--stage',str(path)],stdout=log,stderr=subprocess.STDOUT,check=True)
        print('All requested stages completed')

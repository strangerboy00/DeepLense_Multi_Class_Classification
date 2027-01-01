"""Reproduce the two README figures from Common Test I test files and saved predictions."""
import argparse
from audit_data import dataset_root
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

d = Path(__file__).resolve().parents[1]
device = "cpu"

# Numerical fit and channel transforms from V4_Residual_CNN.ipynb.
class SmoothLens:
    """A centered, circular deflection with shear and an elliptical source profile."""

    def __init__(self, device, size=128, sigma=1.73):
        self.size = size
        t = torch.arange(size, device=device, dtype=torch.float32) - (size - 1) / 2
        y, x = torch.meshgrid(t, t, indexing="ij")
        self.x, self.y = x, y
        self.r = torch.hypot(x, y)
        self.nx, self.ny = x / self.r, y / self.r
        self.blur = (-(t[:, None] - t[None, :]).square() / (2 * sigma**2)).softmax(dim=1)
        self.lo = t.new_tensor([13, -0.08, -0.13, -17, -17, 1.35, 1.0, -0.4, 1.0, 0.003])
        self.hi = t.new_tensor([41, 0.37, 0.13, 17, 17, 4.6, 3.9, 0.4, 3.0, 0.024])
        self.step = t.new_tensor([3, 0.08, 0.05, 3, 3, 0.65, 0.55, 0.15, 0.35, 0.005])
        self.eye = torch.eye(10, device=device)
        self.valid = (self.r < 59).float()



lens = SmoothLens(device)


def initial(a):
    c = lens.size // 2
    strips = torch.stack([a[:, c - 3 : c + 3].mean(1), a[:, :, c - 3 : c + 3].mean(2)], 1)
    sides = torch.cat([strips[:, :, :c].flip(2), strips[:, :, c:]], 1)
    peaks = F.avg_pool1d(sides, 5, 1, 2)[:, :, 4:56].argmax(2) + 4.5
    left, up, right, down = peaks.unbind(1)
    rx, ry = (left + right) / 2, (up + down) / 2
    b = 2 * rx * ry / (rx + ry)
    s = (rx - ry) / (rx + ry)
    u = 0.5 * (right - left) * (1 - s)
    v = 0.5 * (down - up) * (1 + s)
    one = torch.ones_like(b)
    p = torch.stack(
        [b, s, -0.015 * one, u, v, 2.8 * one, 1.92 * one, 0.05 * one, 1.85 * one, 0.012 * one],
        1,
    )
    return p.clamp(lens.lo, lens.hi)


def render(p, jac=True):
    b, s, t, u, v, wx, wy, rho, amp, sky = p[:, :, None, None].unbind(1)
    x, y = lens.x, lens.y
    dx = ((1 - s) * x - t * y - b * lens.nx - u) / wx
    dy = ((1 + s) * y - t * x - b * lens.ny - v) / wy
    dist = (dx.square() + dy.square() + 2 * rho * dx * dy).clamp_min(1e-9).pow(1 / 3)
    src = torch.exp(-dist)
    fields = src
    if jac:
        fac = (-2 / 3) * amp * src / dist.square().clamp_min(0.02)
        ax = -fac * (dx + rho * dy) / wx
        ay = -fac * (dy + rho * dx) / wy
        fields = torch.stack([
            ax * lens.nx + ay * lens.ny, ax * x - ay * y, ax * y + ay * x,
            ax, ay, ax * dx, ay * dy, fac * dx * dy, src
        ], 1).flatten(0, 1)
    smooth = (lens.blur @ fields) @ lens.blur.T
    if not jac:
        return smooth * amp + sky
    j = smooth.view(len(p), 9, lens.size, lens.size)
    pred = j[:, 8] * amp + sky
    return pred, torch.cat([j, torch.ones_like(j[:, :1])], dim=1)


@torch.no_grad()
def fit(images, steps=10):
    k = (150 - lens.size) // 2
    a = images[:, 0, k : k + lens.size, k : k + lens.size]
    p = initial(a)
    for it in range(steps):
        pred, jac = render(p)
        wt = lens.valid / pred.clamp_min(0.01)
        j = jac.flatten(2)
        jw = j * wt.flatten(1).unsqueeze(1)
        h = jw @ j.transpose(1, 2)
        g = jw @ (a - pred).flatten(1).unsqueeze(-1)
        decay = 0.04 if it < 2 else (0.003 if it < 4 else 0.0003)
        h = h + decay * h * lens.eye
        delta = torch.linalg.solve_ex(h, g)[0].squeeze(-1)
        p = (p + delta.nan_to_num().clamp(-lens.step, lens.step)).clamp(lens.lo, lens.hi)
    fitted = render(p, jac=False)
    z = (a - fitted) * (27.5 / fitted.sqrt()) * lens.valid
    return p, fitted, z


def residual_channels(x):
    _, fitted, z = fit(x)
    z2 = F.avg_pool2d(z[:, None], 2, 2) * 2
    sm = F.avg_pool2d(z2, 3, 1, 1)
    brightness = F.avg_pool2d(fitted[:, None], 2, 2)
    return torch.cat([torch.asinh(z2), torch.asinh(sm * 2), (brightness.sqrt() - 0.23) * 4], 1)


def load_examples(root, split, ids):
    paths = [split["test"][i] for i in ids]
    print("Plotting", *paths)
    images = torch.tensor(np.stack([np.load(root / path, allow_pickle=False)
                                    for path in paths]), dtype=torch.float32)
    _, fitted, z = fit(images)
    smooth = residual_channels(images)[:, 1]
    return paths, images[:, 0, 11:-11, 11:-11], fitted, z, smooth


def plot_corrections(root, split, y, p, q, b):
    ids=[np.flatnonzero((y==k)&(y!=p)&(y==q))[0] for k in range(3)]
    paths, obs, fitted, z, smooth = load_examples(root, split, ids)

    assert split["classes"]==["no","sphere","vort"]
    assert all(split['classes'][y[i]]==Path(split['test'][i]).parent.name for i in range(len(y)))
    assert (obs.amin()>=0 and obs.amax()<=1)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'text.color':'#142F47'})
    fig=plt.figure(figsize=(13.7,9.4),facecolor='#ffffff')
    W,H=fig.get_size_inches()
    def label(x,y,txt,sz,**kw):
        fig.text(x/W,1-y/H,txt,size=sz,va='center',**kw)
    def panel(x,y,w,h):
        return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
    l=2.40
    side=2.66
    g=.105
    top=.72
    names=['No substructure','Subhalo','Vortex']
    colors=['#243f5b','#036b62']
    for j,(name,sub) in enumerate([('Original image','Central 128 × 128 pixels'),('Smooth lens fit','Predicted brightness'),('Scaled residual','Observed minus fitted'),('Smoothed residual','64 × 64 model input')]):
        xc=l+j*(side+g)+side/2
        label(xc,.205,name,14.7,ha='center',weight='bold')
        label(xc,.475,sub,11.2,ha='center',color='#4b6377')
    for i in range(3):
        yy=top+i*(side+g)
        label(.06,yy+.66,names[i],14.2,weight='bold')
        label(.06,yy+.98,paths[i].removeprefix('val/'),10.6,color='#536577',family='DejaVu Sans Mono')
        for offset,idx in enumerate([p[ids[i]],q[ids[i]]]):
            line=yy+1.54+.34*offset
            label(.06,line,'V'+str(3+offset),11.8,weight='bold',color=colors[offset])
            label(.47,line,names[idx],11.2,color=colors[offset])
        for j,arr in enumerate([obs,fitted,z,smooth]):
            ax=panel(l+j*(side+g),yy,side,side)
            lim=[1,1,4,3][j]
            ax.imshow(arr[i].numpy(),vmin=0 if j<2 else -lim,vmax=lim,cmap='magma' if j<2 else 'RdBu_r',interpolation="nearest")
            ax.set_axis_off()
    label(.06,9.17,'Residual colors',11.7,weight='bold')
    for x,txt,col in [(2.40,'Fainter than the fit','#2671a9'),(5.50,'Near the fit','#f7f7f7'),(7.96,'Brighter than the fit','#b21c38')]:
        swatch=panel(x,9.075,.19,.19)
        swatch.set_facecolor(col)
        swatch.set(xticks=[],yticks=[])
        swatch.spines[:].set_color('#b8c9d2' if col=='#f7f7f7' else col)
        label(x+.29,9.17,txt,11.4)
    fig.savefig(d/'results/v4_lens_examples.png',dpi=165)
    plt.close(fig)


def plot_errors(root, split, y, p, q, b):
    ids=[5,2798,2525,5684]
    paths, obs, fitted, z, smooth = load_examples(root, split, ids)

    assert all(split['classes'][y[i]]==Path(split['test'][i]).parent.name and y[i]!=q[i] for i in ids)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'text.color':'#142F47'})
    fig=plt.figure(figsize=(13.7,9.30),facecolor='#ffffff')
    W,H=fig.get_size_inches()
    def label(x,y,txt,sz,**kw):
        fig.text(x/W,1-y/H,txt,size=sz,va='center',**kw)
    def panel(x,y,w,h):
        return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
    names=['No substructure','Subhalo','Vortex']
    size=3.14
    for j,k in enumerate(ids):
        xx=.17+6.94*(j%2)
        yy=.2+4.65*(j//2)
        label(xx,yy,'ABCD'[j]+'   '+paths[j].removeprefix('val/'),12.3,weight='bold',color='#536577')
        label(xx,yy+.38,'Actual',12.5,color='#536577')
        label(xx+.79,yy+.38,names[y[k]],13.6,weight='bold')
        label(xx+3.30,yy+.38,'V4',12.5,color='#536577')
        label(xx+3.68,yy+.38,f'{names[q[k]]} ({b["test"][k,q[k]]:.1%})',13.1,weight='bold',color='#9c4414')
        for col,(arr,title) in enumerate([(obs,'Original crop'),(smooth,'Smoothed residual')]):
            left=xx+col*3.28
            ax=panel(left,yy+.69,size,size)
            ax.imshow(arr[j],vmin=0 if col==0 else -3,vmax=1 if col==0 else 3,cmap='magma' if col==0 else 'RdBu_r',interpolation='nearest')
            ax.set_axis_off()
            label(left+size/2,yy+4.05,title,12,ha='center',color='#425c71')
    fig.savefig(d/'results/v4_misclassified.png',dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Dataset folder containing val/")
    args = parser.parse_args()
    torch.set_num_threads(4)
    run = d / "weights" / (d / "weights/current.txt").read_text().strip()
    split = json.loads((run / "split.json").read_text(encoding="utf8"))
    root = args.root or dataset_root()
    a, b = [dict(np.load(d / f"results/V{k}_predictions.npz")) for k in (3, 4)]
    y = a["test_labels"]
    assert np.array_equal(y, b["test_labels"])
    p, q = a["test"].argmax(1), b["test"].argmax(1)
    plot_corrections(root, split, y, p, q, b)
    plot_errors(root, split, y, p, q, b)

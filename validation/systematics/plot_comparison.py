"""Plot the saved Q/U difference maps and BB spectra of the two comparisons."""
import argparse
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR","/tmp/scanvolver_systematics_mplcache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import healpy as hp
import numpy as np

def plot(path, title, actual_label):
    with np.load(path) as data:
        a,b=data["scanvolver"].copy(),data["sbm"].copy()
        ca,cb=data["bb_scanvolver"],data["bb_sbm"]
        valid=data["valid"] if "valid" in data else np.ones(a.shape[-1],bool)
    residual=a-b
    fig=plt.figure(figsize=(12,9))
    for spin,label in ((1,"Q"),(2,"U")):
        lim=max(np.max(np.abs(a[spin,valid])),np.max(np.abs(b[spin,valid])))
        rlim=max(np.max(np.abs(residual[spin,valid])),np.finfo(float).tiny)
        for row,(maps,name,limit) in enumerate(((a,actual_label,lim),(b,"SBM",lim),(residual,"Residual",rlim))):
            values=maps[spin].copy()
            values[~valid]=hp.UNSEEN
            hp.mollview(values,fig=fig.number,sub=(3,2,2*row+spin),title=f"{label} — {name}",
                        min=-max(limit,np.finfo(float).tiny),max=max(limit,np.finfo(float).tiny),
                        cmap="RdBu_r",notext=True,unit="input units")
    fig.suptitle(title)
    fig.savefig(path.with_suffix(".maps.png"),dpi=175,bbox_inches="tight")
    plt.close(fig)
    ell=np.arange(len(ca))[2:]
    fig,axes=plt.subplots(2,1,sharex=True,figsize=(7,6))
    axes[0].semilogy(ell,ca[2:],label=actual_label,marker="o",ms=3)
    axes[0].semilogy(ell,cb[2:],"--",label="SBM",marker="x",ms=4)
    axes[0].set_ylabel(r"$C_\ell^{BB}$");axes[0].legend()
    axes[1].semilogy(ell,np.maximum(np.abs(ca[2:]-cb[2:]),np.finfo(float).tiny),color="black",marker="o",ms=3)
    axes[1].set_xlabel(r"$\ell$");axes[1].set_ylabel(r"$|\Delta C_\ell^{BB}|$")
    for ax in axes:ax.grid(alpha=.25)
    fig.suptitle(title);fig.tight_layout();fig.savefig(path.with_suffix(".bb.png"),dpi=175);plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("npz",type=Path);p.add_argument("title")
    p.add_argument("--actual-label",default="Scanvolver")
    args=p.parse_args();plot(args.npz,args.title,args.actual_label)

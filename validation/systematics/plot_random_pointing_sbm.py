"""Representative independent/same-seed maps and ensemble EE, BB spectra."""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR","/tmp/scanvolver_random_pointing_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import h5py
import healpy as hp
import numpy as np

LABELS={
    "temperature_only":"I-only single detector",
    "common_pair_polarization":"Co-pointed pair difference (P-only)",
    "single_full":"Single detector (I+P)",
}


def plot(folder):
    result=json.loads((folder/"comparison.json").read_text())
    ell=np.arange(result["spectrum_lmax"]+1)
    bins=[(lo,min(hi,ell[-1])) for lo,hi in
          [(2,10),(11,20),(21,40),(41,60),(61,100),(101,150),(151,200)]
          +[(lo,lo+49) for lo in range(201,len(ell),50)] if lo<=ell[-1]]
    x=np.array([.5*(lo+hi) for lo,hi in bins])
    def binned(cl):
        return np.stack([np.average(cl[...,lo:hi+1],axis=-1,weights=2*ell[lo:hi+1]+1)
            for lo,hi in bins],axis=-1)
    with np.load(folder/"spectra.npz") as spectra,h5py.File(folder/"comparison_maps.h5") as maps:
        valid=maps["valid"][:]
        for name,label in LABELS.items():
            fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True,layout="constrained")
            for col,dim in enumerate(("2","3")):
                key=f"{name}_{dim}"
                for row,spin in enumerate(("EE","BB")):
                    ax=axes[row,col]
                    for kind,c in (("actual","tab:blue"),("sbm","tab:orange"),("linear_center","tab:green")):
                        vals=binned(spectra[f"{key}_{kind}"][:,row,:])
                        mean=vals.mean(axis=0)
                        ax.loglog(x,mean,"o-",ms=3,color=c,label=kind)
                        if len(vals)>1:
                            std=vals.std(axis=0,ddof=1)
                            ax.fill_between(x,np.maximum(mean-std,np.finfo(float).tiny),mean+std,color=c,alpha=.15)
                    white=result["modes"][key]["white_ee_bb"]
                    ax.axhline(white,color="k",ls="--",lw=.8,label="SBM covariance")
                    ax.set_title(f"{dim}x{dim} {spin}")
                    ax.set_ylabel(r"$C_\ell$")
                    if row==1:ax.set_xlabel(r"$\ell$")
                    ax.grid(alpha=.25);ax.legend(fontsize=8)
            fig.suptitle(label+" — ensemble jitter spectra");fig.savefig(folder/f"{name}_spectra.png",dpi=170)
            plt.close(fig)
            fig,ax=plt.subplots(figsize=(8,4.5),layout="constrained")
            for dim,color in (("2","tab:blue"),("3","tab:orange")):
                key=f"{name}_{dim}"
                actual=binned(spectra[f"{key}_actual"][:,1,:])
                sbm=binned(spectra[f"{key}_sbm"][:,1,:])
                linear=binned(spectra[f"{key}_linear_center"][:,1,:])
                mean_a=actual.mean(axis=0);mean_s=sbm.mean(axis=0)
                ratio=mean_a/mean_s
                if len(actual)>1:
                    se=ratio*np.sqrt((actual.std(axis=0,ddof=1)/np.sqrt(len(actual))/mean_a)**2+
                        (sbm.std(axis=0,ddof=1)/np.sqrt(len(sbm))/mean_s)**2)
                    ax.errorbar(x,ratio,yerr=se,fmt="o-",ms=3,color=color,label=f"{dim}x{dim} exact / SBM")
                else:
                    ax.plot(x,ratio,"o-",ms=3,color=color,label=f"{dim}x{dim} exact / SBM")
                ax.plot(x,mean_a/linear.mean(axis=0),"--",color=color,alpha=.7,
                        label=f"{dim}x{dim} exact / same-seed linear")
            ax.axhline(1,color="k",lw=.8);ax.set_xscale("log")
            ax.set(xlabel=r"Multipole $\ell$",ylabel="Binned BB power ratio",
                   title=label+" — exact versus SBM")
            ax.grid(alpha=.25);ax.legend(fontsize=8)
            fig.savefig(folder/f"{name}_bb_ratio.png",dpi=180);plt.close(fig)
            for dim in ("2","3"):
                g=maps[name][dim]
                a=g["actual"][:];c=g["center_same_seed"][:];s=g["sbm_independent"][:]
                fig=plt.figure(figsize=(13,16))
                for spin,qname in enumerate(("Q","U")):
                    scale=max(np.quantile(np.abs(a[spin,valid]),.99),
                              np.quantile(np.abs(s[spin,valid]),.99),np.finfo(float).tiny)
                    residual=a-c
                    rscale=max(np.quantile(np.abs(residual[spin,valid]),.99),np.finfo(float).tiny)
                    for row,(m,tag,lim) in enumerate(((a,"Exact TOD",scale),
                            (s,"SBM independent",scale),(a-s,"Exact - SBM independent",scale),
                            (c,"SBM centre / same RNG",scale),
                            (residual,"Exact - same RNG centre",rscale))):
                        v=m[spin].copy();v[~valid]=hp.UNSEEN
                        hp.mollview(v,fig=fig.number,sub=(5,2,2*row+spin+1),
                            min=-lim,max=lim,cmap="RdBu_r",cbar=False,
                            margins=(.012,.009,.012,.022),
                            title=f"{qname}: {tag} (±{lim:.3g})",notext=True)
                fig.suptitle(f"{label} — {dim}x{dim}, representative seed",y=.995)
                fig.savefig(folder/f"{name}_{dim}_maps.png",dpi=130,bbox_inches="tight")
                plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("folder",type=Path);plot(p.parse_args().folder)

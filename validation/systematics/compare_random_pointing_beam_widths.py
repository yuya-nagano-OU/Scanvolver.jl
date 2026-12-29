"""Compare jitter spectra for two Gaussian beam widths at the same bandlimit."""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR","/tmp/scanvolver_random_pointing_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS={
    "temperature_only":"I-only single detector",
    "common_pair_polarization":"Co-pointed pair difference (P-only)",
    "single_full":"Single detector (I+P)",
}


def mean_and_se(values):
    return dict(mean=float(np.mean(values)),
        se=float(np.std(values,ddof=1)/np.sqrt(len(values))) if len(values)>1 else None)


def main(reference,narrow):
    prev=json.loads((reference/"comparison.json").read_text())
    current=json.loads((narrow/"comparison.json").read_text())
    for key in ("nside","sky_lmax","spectrum_lmax","valid_pixels","sigma_arcsec_per_axis","scanvolver_seeds","sbm_draws"):
        if prev[key]!=current[key]:
            raise ValueError(f"comparison condition differs: {key}")
    ell=np.arange(current["spectrum_lmax"]+1);w=2*ell+1
    binned=[(2,10),(11,20),(21,40),(41,60),(61,100),(101,150),(151,200)]+[
        (lo,min(lo+49,ell[-1])) for lo in range(201,len(ell),50)]
    fixed_bands=((2,30),(2,200),(201,600),(601,len(ell)-1),(2,len(ell)-1))
    def spectrum_band(cl,lo,hi):
        return np.average(cl[...,lo:hi+1],axis=-1,weights=w[lo:hi+1])
    def bins(cl):
        return np.stack([spectrum_band(cl,lo,hi) for lo,hi in binned],axis=-1)
    def errors(row,band,spin):
        a=row["bands"][band]["stats"]["actual"];s=row["bands"][band]["stats"]["sbm"]
        ratio=a["mean"][spin]/s["mean"][spin]
        se=ratio*np.sqrt((a["std"][spin]/np.sqrt(len(current["scanvolver_seeds"]))/a["mean"][spin])**2+
            (s["std"][spin]/np.sqrt(current["sbm_draws"])/s["mean"][spin])**2)
        return dict(ratio=float(ratio),se=float(se))
    result=dict(nside=current["nside"],lmax=current["sky_lmax"],
        reference_fwhm_deg=prev.get("beam_fwhm_deg",.5),narrow_fwhm_deg=current["beam_fwhm_deg"],
        sigma_arcsec_per_axis=current["sigma_arcsec_per_axis"],modes={})
    reference_label=f'{result["reference_fwhm_deg"]*60:g} arcmin'
    narrow_label=f'{result["narrow_fwhm_deg"]*60:g} arcmin'
    x=np.array([.5*(lo+hi) for lo,hi in binned])
    with np.load(reference/"spectra.npz") as old,np.load(narrow/"spectra.npz") as new:
        for name,label in LABELS.items():
            figure,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,layout="constrained")
            for col,dim in enumerate(("2","3")):
                key=f"{name}_{dim}"
                a=prev["modes"][key];b=current["modes"][key]
                row=dict(
                    map_relative_rms_reference=a["representative_actual_vs_same_seed_center"]["relative_rms"],
                    map_relative_rms_narrow=b["representative_actual_vs_same_seed_center"]["relative_rms"],
                    correlation_reference=a["representative_actual_vs_same_seed_center"]["correlation"],
                    correlation_narrow=b["representative_actual_vs_same_seed_center"]["correlation"],
                    independent_correlation_narrow=b["representative_actual_vs_independent_sbm"]["correlation"],
                    bands={})
                for lo,hi in fixed_bands:
                    band=f"{lo}-{hi}";item={}
                    for spin,label_spin in enumerate(("EE","BB")):
                        old_a=spectrum_band(old[f"{key}_actual"][:,spin,:],lo,hi)
                        new_a=spectrum_band(new[f"{key}_actual"][:,spin,:],lo,hi)
                        item[label_spin]=dict(
                            actual_narrow_over_reference=mean_and_se(new_a/old_a),
                            actual_sbm_reference=errors(a,band,spin),actual_sbm_narrow=errors(b,band,spin),
                            actual_center_reference=float(old_a.mean()/spectrum_band(old[f"{key}_linear_center"][:,spin,:],lo,hi).mean()),
                            actual_center_narrow=float(new_a.mean()/spectrum_band(new[f"{key}_linear_center"][:,spin,:],lo,hi).mean()))
                        if spin==1:
                            item[label_spin]["even_over_exact_narrow"]=b["bands"][band]["bb_even_over_actual"]
                        else:
                            item[label_spin]["even_over_exact_narrow"]=b["bands"][band].get("ee_even_over_actual")
                    row["bands"][band]=item
                result["modes"][key]=row
                for dataset,record,color,beam in ((old,a,"tab:blue",reference_label),(new,b,"tab:orange",narrow_label)):
                    actual=bins(dataset[f"{key}_actual"][:,1,:])
                    center=bins(dataset[f"{key}_linear_center"][:,1,:])
                    mean=actual.mean(axis=0);se=actual.std(axis=0,ddof=1)/np.sqrt(len(actual))
                    white=record["white_ee_bb"]
                    axes[0,col].loglog(x,mean,"o-",color=color,ms=3,label=beam+" exact")
                    axes[0,col].axhline(white,color=color,ls="--",lw=.9,label=beam+" SBM covariance")
                    axes[0,col].fill_between(x,np.maximum(mean-se,np.finfo(float).tiny),mean+se,
                        color=color,alpha=.15)
                    axes[1,col].semilogx(x,mean/white,"o-",color=color,ms=3,label=beam+" exact / SBM")
                    axes[1,col].semilogx(x,mean/center.mean(axis=0),"--",color=color,
                        label=beam+" exact / same-seed centre")
                axes[0,col].set_title(f"{dim}x{dim} BB")
                axes[0,col].set_ylabel(r"$C_\ell^{BB}$")
                axes[1,col].set_ylabel("BB power ratio")
                axes[1,col].set_xlabel(r"$\ell$")
                axes[1,col].axhline(1,color="k",lw=.7)
                for ax in axes[:,col]:
                    ax.grid(alpha=.25);ax.legend(fontsize=8)
            figure.suptitle(f"{label} — {reference_label} vs {narrow_label} FWHM")
            figure.savefig(narrow/f"{name}_beam_width_comparison.png",dpi=180)
            plt.close(figure)
    (narrow/"beam_width_comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    for key,row in result["modes"].items():
        print(key,"same-RNG map RMS",row["map_relative_rms_reference"],row["map_relative_rms_narrow"],
            "full BB",row["bands"][f"2-{len(ell)-1}"]["BB"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("reference",type=Path);parser.add_argument("narrow",type=Path)
    a=parser.parse_args();main(a.reference,a.narrow)

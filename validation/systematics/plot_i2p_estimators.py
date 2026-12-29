import argparse
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR","/tmp/scanvolver_systematics_mplcache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import h5py
import numpy as np

def main(root):
    styles=[
        ("Nominal temperature only",
         [("nominal_actual_3","Actual, IQU 3×3","C0","-"),
          ("nominal_center_2","Pixel centre, QU 2×2","C1","--"),
          ("nominal_actual_2_center_T_subtracted","Actual, QU 2×2 after centre T subtraction","C2","-.")]),
        ("Fixed pointing difference — T only",
         [("point_actual_3","Actual 3×3","C0","-"),
          ("point_sbm_first_3","SBM 3×3","C0","--"),
          ("point_actual_2","Actual 2×2","C1","-"),
          ("point_sbm_first_2","SBM 2×2 first-order restriction","C1","--")]),
        ("Differential-gain pair difference",
         [("gain_actual_2","Actual 2×2","C0","-"),
          ("gain_sbm_2","SBM 2×2","C0","--"),
          ("gain_actual_3","Actual 3×3 with nuisance intercept","C2","-")])]
    fig,axes=plt.subplots(3,1,figsize=(8,10),sharex=True)
    with h5py.File(root/"i2p_estimators_maps.h5") as f:
        for ax,(title,series) in zip(axes,styles):
            for key,label,color,linestyle in series:
                cl=f[key]["bb"][:];ell=np.arange(len(cl))[2:]
                d=ell*(ell+1)*cl[2:]/(2*np.pi)
                positive=d>0
                ax.loglog(ell[positive],d[positive],label=label,color=color,ls=linestyle)
            ax.set_title(title);ax.set_ylabel(r"$D_\ell^{BB}$")
            ax.grid(alpha=.2);ax.legend(fontsize=8)
        axes[0].text(.02,.04,"Centred 3×3 gives zero",transform=axes[0].transAxes,fontsize=9)
        axes[2].text(.02,.04,"SBM 3×3 gives zero",transform=axes[2].transAxes,fontsize=9)
    axes[-1].set_xlabel(r"$\ell$")
    fig.suptitle("Intensity-to-polarization leakage — nside 512, FWHM 30 arcmin")
    fig.tight_layout();fig.savefig(root/"i2p_estimators_bb.png",dpi=175);plt.close(fig)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);main(p.parse_args().root)

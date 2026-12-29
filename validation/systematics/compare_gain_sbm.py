"""Compare fixed differential gain with SBM on the actual shared pair scan."""
import argparse
import json
import os
from pathlib import Path
import sys
os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
from sbm import ScanFields,SignalFields
import h5py
import healpy as hp
import numpy as np

def main(root):
    with h5py.File(root/"sbm_gain_angles.h5") as f:
        nside=int(f.attrs["nside"]);plus=float(f.attrs["gain_plus"]);minus=float(f.attrs["gain_minus"])
        pix=f["pixel"][:]-1;psi=-f["psi"][:]
    npix=hp.nside2npix(nside)
    scan=ScanFields();scan.nside=nside;scan.npix=npix
    scan.spins_n=np.arange(5);scan.spins_m=np.array([0]);hits=np.bincount(pix,minlength=npix)
    scan.hitmap=hits
    h=np.zeros((npix,1,5),complex)
    for n in scan.spins_n:
        values=np.exp(-1j*n*psi)
        h[:,0,n]=(np.bincount(pix,values.real,minlength=npix)+1j*np.bincount(pix,values.imag,minlength=npix))/np.maximum(hits,1)
    scan.h=h
    def gpu(name):
        with h5py.File(root/name/"maps.h5") as f:return f["map"][0,:,:]
    delta=gpu("sbm_gain")-gpu("sbm_nominal")
    signal=SignalFields.diff_gain_field(scan,2,plus,minus,np.ones(npix),np.zeros(npix,complex))
    valid=np.isfinite(delta[1])&np.isfinite(delta[2])
    scan.hitmap=np.where(valid,hits,0)
    scan.xlink_threshold=1.
    sbm_delta=scan.map_make(signal)
    error=delta[1:,valid]-sbm_delta[1:,valid]
    max_abs=float(np.max(np.abs(error)))
    print("differential gain SBM Q/U max error",max_abs,"valid",valid.sum(),"/",npix,flush=True)
    np.testing.assert_allclose(delta[1:,valid],sbm_delta[1:,valid],atol=1e-10,rtol=0)
    # Compare BB using the same valid-pixel mask.
    a=np.zeros((3,npix));b=np.zeros_like(a)
    a[1:,valid]=delta[1:,valid];b[1:,valid]=sbm_delta[1:,valid]
    cl_a=hp.anafast(a,lmax=2*nside)[2];cl_b=hp.anafast(b,lmax=2*nside)[2]
    np.testing.assert_allclose(cl_a,cl_b,atol=1e-12,rtol=0)
    np.savez_compressed(root/"gain_sbm_maps.npz",scanvolver=a,sbm=b,valid=valid,bb_scanvolver=cl_a,bb_sbm=cl_b)
    result=dict(nside=nside,pixels=int(valid.sum()),samples=len(pix),gain_plus=plus,gain_minus=minus,
                maximum_qu_difference=max_abs,maximum_bb_difference=float(np.max(np.abs(cl_a-cl_b))))
    (root/"gain_comparison.json").write_text(json.dumps(result,indent=2)+"\n");print(result)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);main(p.parse_args().root)

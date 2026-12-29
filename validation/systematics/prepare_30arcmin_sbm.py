"""Prepare the 30 arcmin, lmax 1200 CMB/Gaussian fixture."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import h5py
import healpy as hp
import numpy as np

def main(root,low_sky,high_sky,scan_reference):
    lmax=1200
    with h5py.File(low_sky) as f:
        low=f["sky"][:].T
    low_lmax=hp.Alm.getlmax(low.shape[-1])
    high=np.load(high_sky,mmap_mode="r")
    high_lmax=hp.Alm.getlmax(high.shape[-1])
    assert high_lmax>=lmax>low_lmax and high.shape[0]==low.shape[0]==3
    sky=np.asarray(hp.resize_alm(high,high_lmax,high_lmax,lmax,lmax))
    extended=np.asarray(hp.resize_alm(low,low_lmax,low_lmax,lmax,lmax))
    ell,m=hp.Alm.getlm(lmax)
    # Compare the two source realizations in the overlap and record both
    # sides of the splice. Equality is not expected for independent skies.
    boundary={}
    for label,low_alm,high_alm in zip(("TT","EE","BB"),extended,sky):
        a=hp.alm2cl(low_alm);b=hp.alm2cl(high_alm)
        ls=np.arange(lmax+1)
        scale=ls*(ls+1)/(2*np.pi)
        below=slice(max(2,low_lmax-18),low_lmax+1)
        above=slice(low_lmax+1,min(lmax,low_lmax+22)+1)
        boundary[label]=dict(low_source_below=float(np.mean(scale[below]*a[below])),
            high_source_below=float(np.mean(scale[below]*b[below])),
            high_source_above=float(np.mean(scale[above]*b[above])))
    sky[:,ell<=low_lmax]=extended[:,ell<=low_lmax]
    window=hp.gauss_beam(np.deg2rad(.5),lmax=lmax,pol=True)
    norm=np.sqrt((2*np.arange(lmax+1)+1)/(4*np.pi))
    beam=np.zeros_like(sky)
    beam[0,:lmax+1]=norm*window[:,0]
    idx=hp.Alm.getidx(lmax,np.arange(2,lmax+1),2)
    beam[1,idx]=-norm[2:]*window[2:,1]/2
    beam[2,idx]=1j*beam[1,idx]
    assert np.all(np.isfinite(sky)) and np.all(np.isfinite(beam))
    with h5py.File(root/"fixture.h5","x") as f:
        f.attrs["lmax"]=lmax;f.attrs["beam_fwhm_deg"]=.5
        f["sky"]=sky.T;f["beam"]=beam.T;f["window"]=window
    inp=root/"inputs";inp.mkdir()
    with h5py.File(inp/"sky_alm.h5","x") as f:
        f["alm_teb"]=sky[None,:,:];f.attrs["coordinates"]="Ecliptic"
    with h5py.File(inp/"beam_alm.h5","x") as f:
        f["blm_teb"]=beam[None,:,:]
    # The scan is exactly the previous full-year nside512/5 Hz observation.
    for file in ("crosslinks.h5","coverage_quality.json"):
        shutil.copyfile(scan_reference/file,root/file)
    info=dict(lmax=lmax,nside=512,beam_fwhm_arcmin=30,low_sky=str(low_sky),
        low_lmax=low_lmax,high_sky=str(high_sky),high_lmax=high_lmax,
        scan_reference=str(scan_reference),sky_boundary_dell=boundary,
        input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in inp.iterdir()})
    (root/"inputs_provenance.json").write_text(json.dumps(info,indent=2)+"\n")
    print(json.dumps(info),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("low_sky",type=Path)
    p.add_argument("high_sky",type=Path);p.add_argument("scan_reference",type=Path)
    a=p.parse_args();main(a.root,a.low_sky,a.high_sky,a.scan_reference)

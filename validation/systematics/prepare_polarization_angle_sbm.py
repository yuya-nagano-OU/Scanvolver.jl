"""Create E-only Gaussian fixtures at two harmonic cutoffs from the prior scan."""
import argparse
import json
from pathlib import Path
import h5py
import healpy as hp
import numpy as np


def main(source, output):
    with h5py.File(source/"fixture.h5") as f:
        lmax=int(f.attrs["lmax"])
        sky=f["sky"][:].T
        beam=f["beam"][:].T
        window=f["window"][:]
        fwhm=float(f.attrs["beam_fwhm_deg"])
    output.mkdir(parents=True,exist_ok=True)
    sky[0,:]=0
    sky[2,:]=0
    for cutoff in (40,lmax):
        fixture=output/f"lmax{cutoff}"
        fixture.mkdir()
        sky_cut=np.asarray(hp.resize_alm(sky,lmax,lmax,cutoff,cutoff))
        beam_cut=np.asarray(hp.resize_alm(beam,lmax,lmax,cutoff,cutoff))
        with h5py.File(fixture/"fixture.h5","x") as f:
            f.attrs["lmax"]=cutoff
            f.attrs["beam_fwhm_deg"]=fwhm
            f["sky"]=sky_cut.T;f["beam"]=beam_cut.T
            f["window"]=window[:cutoff+1]
        inputs=fixture/"inputs";inputs.mkdir()
        with h5py.File(inputs/"sky_alm.h5","x") as f:
            f["alm_teb"]=sky_cut[None,:,:];f.attrs["coordinates"]="Ecliptic"
        with h5py.File(inputs/"beam_alm.h5","x") as f:
            f["blm_teb"]=beam_cut[None,:,:]
        (fixture/"crosslinks.h5").symlink_to((source/"crosslinks.h5").resolve())
        config=(source/"gaussian_scan_config.toml").read_text()
        (fixture/"gaussian_scan_config.toml").write_text(config)
        (fixture/"provenance.json").write_text(json.dumps(dict(source=str(source.resolve()),
            sky="E-only",lmax=cutoff,nside=512,beam_fwhm_deg=fwhm),indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source",type=Path);parser.add_argument("output",type=Path)
    args=parser.parse_args();main(args.source,args.output)

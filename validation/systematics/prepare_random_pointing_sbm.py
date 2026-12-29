"""Create two-sky Scanvolver inputs and the required h-map couples for SBM jitter."""
import argparse
import functools
import json
from pathlib import Path
import sys
import h5py
import healpy as hp
import numpy as np


def main(source, output, sbm_source, fwhm_deg=None, cutoffs=None, reuse_hmaps=None):
    sys.path.insert(0, str(sbm_source))
    import sbm
    from sbm import systematics as sy
    from sbm.conventions import canonical
    # Derive the couple set using SBM's own signal-model algebra.
    tiny=sbm.Sky.from_alm(np.ones((3,6),complex),1)
    model=functools.partial(sy.abs_pointing,tiny)
    units=[model(1.,chi) for chi in (0.,np.pi/2)]
    square=sum(unit*unit for unit in units)
    full=sbm.Basis.iqu(hwp=True).full
    differences={(n-a,m-b) for n,m in full for a,b in full}
    needed=square.required_couples(differences)
    needed.update(canonical(n,m)[0] for n,m in differences if (n,m)!=(0,0))
    output.mkdir(parents=True,exist_ok=True)
    np.savetxt(output/"couples.txt",np.array(sorted(needed)),fmt="%d")
    with h5py.File(source/"fixture.h5") as f:
        lmax=int(f.attrs["lmax"]);sky=f["sky"][:].T;beam=f["beam"][:].T
        window=f["window"][:]
        source_fwhm=float(f.attrs.get("beam_fwhm_deg",.5))
    fwhm=source_fwhm if fwhm_deg is None else fwhm_deg
    if not np.isfinite(fwhm) or fwhm<=0:
        raise ValueError("beam FWHM must be finite and positive")
    if fwhm!=source_fwhm:
        # Same Gaussian normalization as prepare_30arcmin_sbm.py.
        window=hp.gauss_beam(np.deg2rad(fwhm),lmax=lmax,pol=True)
        norm=np.sqrt((2*np.arange(lmax+1)+1)/(4*np.pi))
        beam=np.zeros_like(sky)
        beam[0,:lmax+1]=norm*window[:,0]
        idx=hp.Alm.getidx(lmax,np.arange(2,lmax+1),2)
        beam[1,idx]=-norm[2:]*window[2:,1]/2
        beam[2,idx]=1j*beam[1,idx]
    cutoffs=(40,lmax) if cutoffs is None else tuple(cutoffs)
    if any(not 2<=cutoff<=lmax for cutoff in cutoffs) or len(set(cutoffs))!=len(cutoffs):
        raise ValueError("cutoffs must be unique and within the input sky bandlimit")
    for cutoff in cutoffs:
        case=output/f"lmax{cutoff}";case.mkdir()
        raw=np.asarray(hp.resize_alm(sky,lmax,lmax,cutoff,cutoff))
        b=np.asarray(hp.resize_alm(beam,lmax,lmax,cutoff,cutoff))
        t=raw.copy();t[1:]=0
        p=raw.copy();p[0]=0
        with h5py.File(case/"fixture.h5","x") as f:
            f.attrs["lmax"]=cutoff;f.attrs["beam_fwhm_deg"]=fwhm
            f["sky"]=raw.T;f["window"]=window[:cutoff+1]
        inputs=case/"inputs";inputs.mkdir()
        with h5py.File(inputs/"sky_alm.h5","x") as f:
            f["alm_teb"]=np.stack((t,p));f.attrs["coordinates"]="Ecliptic"
        with h5py.File(inputs/"beam_alm.h5","x") as f:f["blm_teb"]=b[None,:,:]
    scan_config=(source/"gaussian_scan_config.toml").read_text()
    (output/"gaussian_scan_config.toml").write_text(scan_config)
    if reuse_hmaps is not None:
        if (reuse_hmaps/"gaussian_scan_config.toml").read_text()!=scan_config:
            raise ValueError("reused h-maps have a different scan configuration")
        saved=np.loadtxt(reuse_hmaps/"couples.txt",dtype=int)
        if not np.array_equal(saved,np.array(sorted(needed))):
            raise ValueError("reused h-maps do not have the same required couples")
        (output/"hmaps.h5").symlink_to((reuse_hmaps/"hmaps.h5").resolve())
    (output/"provenance.json").write_text(json.dumps(dict(source=str(source.resolve()),
        nside=512,lmax=list(cutoffs),beam_fwhm_arcmin=fwhm*60,seeds=[42,43,44,45],
        sigma_arcsec_per_axis=10.,couples=sorted(needed),
        reused_hmaps=None if reuse_hmaps is None else str(reuse_hmaps.resolve())),indent=2)+"\n")
    print("Required couples",sorted(needed),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source",type=Path);parser.add_argument("output",type=Path)
    parser.add_argument("sbm_source",type=Path)
    parser.add_argument("--fwhm-deg",type=float)
    parser.add_argument("--lmax",type=int,nargs="+")
    parser.add_argument("--reuse-hmaps",type=Path)
    a=parser.parse_args();main(a.source,a.output,a.sbm_source,a.fwhm_deg,a.lmax,a.reuse_hmaps)

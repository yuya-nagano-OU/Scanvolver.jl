"""SBM comparison at nside=512 using sparse cross-link modes and batched solves."""
import argparse
import json
import os
from pathlib import Path
import sys
os.environ.setdefault("OMP_NUM_THREADS","4")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("NUMBA_THREADING_LAYER","workqueue")
import h5py
import healpy as hp
import numpy as np

def main(root,source,reference_only=False):
    sys.path.insert(0,str(source))
    from sbm import ScanFields,SignalFields
    with h5py.File(root/"fixture.h5") as f:
        lmax=int(f.attrs["lmax"]);sky=f["sky"][:].T;window=f["window"][:]
        beam_fwhm_deg=float(f.attrs.get("beam_fwhm_deg",5.0))
    with h5py.File(root/"crosslinks.h5") as f:
        hits=f["hits"][:]
        pairs=[tuple(pair) for pair in f["pairs"][:]]
        norm=np.maximum(hits,1)
        links={pair:(f["real"][i,:]+1j*f["imag"][i,:])/norm for i,pair in enumerate(pairs)}
    print("Read reference crosslinks",pairs,"hits",int(hits.sum()),flush=True)
    nside=hp.npix2nside(len(hits))
    class SparseScan(ScanFields):
        def __init__(self,valid):
            super().__init__()
            self.nside=nside;self.npix=len(hits)
            self.hitmap=np.where(valid,hits,0)
            self.xlink_threshold=1.
        def get_xlink(self,n,m):
            n,m=int(n),int(m)
            if n==0 and m==0:return np.ones(self.npix,complex)
            if n<0 or (n==0 and m<0):return links[-n,-m].conj()
            return links[n,m]
    def sv(tag):
        with h5py.File(root/tag/"maps.h5") as f:
            np.testing.assert_array_equal(f["hits"][0,:],hits)
            assert f["run_state"][0]==1
            return f["map"][0,:,:]
    def verify_moments(tag,hwp):
        with h5py.File(root/tag/"maps.h5") as f:
            np.testing.assert_array_equal(f["hits"][0,:],hits)
            def read_complex(name):
                x=f[name][:]
                if np.iscomplexobj(x):return x[0,:]
                if x.dtype.fields:
                    keys=list(x.dtype.fields)
                    return x[keys[0]][0,:]+1j*x[keys[1]][0,:]
                return x[0,:]
            good=hits>0
            for n in (2,4):
                measured=read_complex(f"detector_psi{n}_sum")
                ref=links[n,-2*n if hwp else 0]
                np.testing.assert_allclose(measured[good]/hits[good],ref[good],atol=1e-11,rtol=0)
    def solve(scan,signal,valid):
        # Same covariance and RHS as ScanFields.map_make, using batched
        # linear solves and the identical I/Q/U extraction.
        ns=np.asarray(signal.spin_n_basis);ms=np.asarray(signal.spin_m_basis)
        A=scan.create_covmat(ns,ms).transpose(2,0,1)
        b=signal.coupled_fields.T
        result=np.zeros((3,scan.npix))
        pi=np.where((ns==-2)&(ms==4))[0][0] if np.any(ms) else np.where((ns==2)&(ms==0))[0][0]
        ti=np.where((ns==0)&(ms==0))[0]
        for start in range(0,scan.npix,1<<17):
            ids=np.flatnonzero(valid[start:start+(1<<17)])+start
            if len(ids)==0:continue
            x=np.linalg.solve(A[ids],b[ids,:,None])[:,:,0]
            result[1,ids]=x[:,pi].real;result[2,ids]=x[:,pi].imag
            if len(ti):result[0,ids]=x[:,ti[0]].real
        return result
    if reference_only:
        quality=json.loads((root/"coverage_quality.json").read_text())
        assert quality["pointing_valid"]==quality["gain_valid"]==len(hits)
        point_valid=gain_valid=np.ones(len(hits),bool)
    else:
        verify_moments("actual_nominal",True)
        verify_moments("gain_nominal",False)
        print("Scanvolver and reference hits and polarization moments agree",flush=True)
        p0,p1=sv("actual_nominal"),sv("actual_pointing")
        g0,g1=sv("gain_nominal"),sv("gain_differential")
        point_valid=np.isfinite(p0).all(axis=0)&np.isfinite(p1).all(axis=0)
        gain_valid=np.isfinite(g0).all(axis=0)&np.isfinite(g1).all(axis=0)

    reference_path=root/"sbm_reference.h5"
    if reference_path.exists():
        with h5py.File(reference_path) as f:
            np.testing.assert_array_equal(f["pointing_valid"][:],point_valid)
            np.testing.assert_array_equal(f["gain_valid"][:],gain_valid)
            point_reference=f["pointing"][:]
            gain_reference=f["gain"][:]
    else:
        alm=np.array([hp.almxfl(sky[i],window[:,i]) for i in range(3)])
        ell=np.arange(lmax+1)
        temp,q,u=hp.alm2map(alm,nside,lmax=lmax);pol=q+1j*u
        eth_t=hp.alm2map_spin([hp.almxfl(alm[0],np.sqrt(ell*(ell+1))),np.zeros_like(alm[0])],nside,1,lmax=lmax)
        eth_t=-(eth_t[0]+1j*eth_t[1])
        ep=hp.alm2map_spin([hp.almxfl(a,np.sqrt(np.maximum(0,(ell-2)*(ell+3)))) for a in alm[1:]],nside,3,lmax=lmax)
        ep=ep[0]+1j*ep[1]
        oe=hp.alm2map_spin([hp.almxfl(a,-np.sqrt(np.maximum(0,(ell+2)*(ell-1)))) for a in alm[1:]],nside,1,lmax=lmax)
        oe=oe[0]+1j*oe[1]
        rho=np.deg2rad(1/60)
        scan=SparseScan(point_valid)
        zero=solve(scan,SignalFields.abs_pointing_field(scan,3,0.,0.,temp,pol,eth_t,ep,oe),point_valid)
        perturbed=solve(scan,SignalFields.abs_pointing_field(scan,3,rho,-.73,temp,pol,eth_t,ep,oe),point_valid)
        point_reference=perturbed-zero
        del perturbed,zero,scan,ep,oe,eth_t
        scan=SparseScan(gain_valid)
        zero=solve(scan,SignalFields.diff_gain_field(scan,2,0.,0.,temp,pol),gain_valid)
        perturbed=solve(scan,SignalFields.diff_gain_field(scan,2,.001,-.001,temp,pol),gain_valid)
        gain_reference=perturbed-zero
        tmp=reference_path.with_suffix(".tmp.h5")
        with h5py.File(tmp,"x") as f:
            f["pointing"]=point_reference;f["gain"]=gain_reference
            f["pointing_valid"]=point_valid;f["gain_valid"]=gain_valid
        tmp.rename(reference_path)
    print("SBM reference maps ready",flush=True)
    if reference_only:
        return
    def compare(a,b,valid,label):
        aa=np.zeros_like(a);bb=np.zeros_like(b)
        aa[1:,valid]=a[1:,valid];bb[1:,valid]=b[1:,valid]
        residual=(aa-bb)[1:,valid]
        rms=float(np.sqrt(np.mean(residual**2)))
        reference_rms=float(np.sqrt(np.mean(bb[1:,valid]**2)))
        ca=hp.anafast(aa,lmax=lmax)[2];cb=hp.anafast(bb,lmax=lmax)[2]
        weight=2*np.arange(len(ca))+1
        row=dict(label=label,valid_pixels=int(valid.sum()),total_pixels=len(valid),
            qu_rms=float(np.sqrt(np.mean(aa[1:,valid]**2))),reference_qu_rms=reference_rms,
            residual_qu_rms=rms,relative_qu_rms=rms/reference_rms,
            bb_rel_l2=float(np.linalg.norm(ca[2:]-cb[2:])/np.linalg.norm(cb[2:])),
            bb_total_ratio=float(np.sum(weight[2:]*ca[2:])/np.sum(weight[2:]*cb[2:])),
            spectra_common_mask=not bool(np.all(valid)))
        print(json.dumps(row),flush=True)
        np.savez_compressed(root/(label+".npz"),scanvolver=aa,sbm=bb,valid=valid,bb_scanvolver=ca,bb_sbm=cb)
        return row
    point=compare(p1-p0,point_reference,point_valid,"pointing_actual_vs_sbm")
    gain=compare(g1-g0,gain_reference,gain_valid,"gain_actual_vs_sbm")
    summary=dict(nside=nside,lmax=lmax,beam_fwhm_deg=beam_fwhm_deg,samples=int(hits.sum()),
                 minimum_hits=int(hits.min()),pointing_arcmin=1.,gain_difference=.002,pointing=point,gain=gain)
    if (root/"direct_gaussian_maps.h5").exists():
        verification={}
        with h5py.File(root/"direct_gaussian_maps.h5") as f:
            np.testing.assert_array_equal(f["hits"][:],hits)
            for kind,nominal,actual,valid in (("pointing",p0,p1,point_valid),("gain",g0,g1,gain_valid)):
                direct_nom=f[kind+"_nominal"][:];direct_actual=f[kind+"_actual"][:]
                d=f[kind+"_delta"][:]
                diff=(actual-nominal-d)[1:,valid]
                verification[kind]=dict(
                    max_abs_nominal=float(np.max(np.abs((nominal-direct_nom)[:,valid]))),
                    max_abs_actual=float(np.max(np.abs((actual-direct_actual)[:,valid]))),
                    delta_qu_relative_rms=float(np.linalg.norm(diff)/np.linalg.norm(d[1:,valid])))
        summary["direct_gaussian_verification"]=verification
    (root/"subpixel_comparison.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("source",type=Path)
    p.add_argument("--reference-only",action="store_true")
    a=p.parse_args();main(a.root,a.source,a.reference_only)

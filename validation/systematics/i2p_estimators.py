"""Isolate intensity-to-polarization leakage and compare 2x2 / 3x3 fits."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
os.environ.setdefault("OMP_NUM_THREADS","4")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("NUMBA_THREADING_LAYER","workqueue")
import h5py
import healpy as hp
import numpy as np
from ducc0.sht.experimental import synthesis_general
from gaussian_tod_oracle import chunks,true_attitude

def normal(h2,h4):
    return h2.real,h2.imag,.5*(1+h4.real),.5*h4.imag,.5*(1-h4.real)

def solve(rhs,h2,h4,dim,valid=None):
    """rhs is normalized (mean d, mean d*cos chi, mean d*sin chi)."""
    mc,ms,a,b,c=normal(h2,h4)
    d0,dc,ds=rhs
    if dim==3:
        dc=dc-mc*d0;ds=ds-ms*d0
        a=a-mc*mc;b=b-mc*ms;c=c-ms*ms
    elif dim!=2:
        raise ValueError("fit dimension must be 2 or 3")
    det=a*c-b*b
    if valid is None:valid=np.ones(len(det),bool)
    assert np.all(det[valid]>0)
    out=np.zeros((2,len(det)))
    out[0,valid]=(c[valid]*dc[valid]-b[valid]*ds[valid])/det[valid]
    out[1,valid]=(a[valid]*ds[valid]-b[valid]*dc[valid])/det[valid]
    return out

def condition_mask(h2,h4,rcond=.001):
    valid=np.empty(len(h2),bool)
    for start in range(0,len(h2),1<<16):
        sl=slice(start,min(start+(1<<16),len(h2)));a=h2[sl];b=h4[sl]
        H=np.zeros((len(a),3,3),complex)
        H[:,0,0]=1;H[:,1,1]=.25;H[:,2,2]=.25
        H[:,0,1]=.5*a.conj();H[:,1,0]=.5*a
        H[:,0,2]=.5*a;H[:,2,0]=.5*a.conj()
        H[:,1,2]=.25*b;H[:,2,1]=.25*b.conj()
        v=np.linalg.eigvalsh(H)
        valid[sl]=v[:,0]/v[:,2]>rcond
    return valid

def rhs_from_p2(p2,d0,h4):
    _,_,a,b,c=normal(np.zeros_like(h4),h4)
    return np.array((d0,a*p2[0]+b*p2[1],b*p2[0]+c*p2[1]))

def main(args):
    root=args.root
    sys.path.insert(0,str(args.sbm_source))
    from sbm import ScanFields,SignalFields
    with h5py.File(root/"fixture.h5") as f:
        lmax=int(f.attrs["lmax"]);talm=hp.almxfl(f["sky"][:].T[0],f["window"][:,0])
    with h5py.File(root/"crosslinks.h5") as f:
        hits=f["hits"][:];pairs=[tuple(x) for x in f["pairs"][:]]
        links={pair:(f["real"][i,:]+1j*f["imag"][i,:])/hits for i,pair in enumerate(pairs)}
    npix=len(hits);nside=hp.npix2nside(npix);total=int(hits.sum())
    assert np.all(hits>0)
    h2,h4=links[2,-4],links[4,-8]
    gh2,gh4=links[2,0],links[4,0]
    gain_valid=condition_mask(gh2,gh4)
    print("Gain 3x3 conditioning: valid",int(gain_valid.sum()),"/",npix,flush=True)
    tcenter,dt,dp=hp.alm2map_der1(talm,nside,lmax=lmax)
    rho=np.deg2rad(1/60);az=.73
    # First-order absolute-pointing signal at pixel centres:
    # delta T = Re[z exp(-i psi)], z=rho*exp(-i az)*(dtheta+i*dphi/sin(theta)).
    z=rho*np.exp(-1j*az)*(dt+1j*dp)
    first_mean=np.real(z*links[1,0].conj())
    first_pol=.5*(z*links[1,-4]+z.conj()*links[3,-4])
    first=np.array((first_mean,first_pol.real,first_pol.imag))
    center_nom=np.array((tcenter,tcenter*h2.real,tcenter*h2.imag))
    # Validate the public SBM signal field and the first-order RHS on the
    # actual scan, with 3x3 I/Q/U mapmaking.
    class SparseScan(ScanFields):
        def __init__(self):
            super().__init__();self.nside=nside;self.npix=npix;self.hitmap=hits
        def get_xlink(self,n,m):
            n,m=int(n),int(m)
            if n==0 and m==0:return np.ones(npix,complex)
            if n<0 or (n==0 and m<0):return links[-n,-m].conj()
            return links[n,m]
    scan=SparseScan()
    zeros=np.zeros(npix,complex)
    def sbm_solve(signal,valid=None):
        ns=np.asarray(signal.spin_n_basis);ms=np.asarray(signal.spin_m_basis)
        A=scan.create_covmat(ns,ms).transpose(2,0,1);b=signal.coupled_fields.T
        pi=np.where((ns==-2)&(ms==4))[0][0] if np.any(ms) else np.where((ns==2)&(ms==0))[0][0]
        out=np.zeros((2,npix))
        if valid is None:valid=np.ones(npix,bool)
        for start in range(0,npix,1<<17):
            ids=np.flatnonzero(valid[start:start+(1<<17)])+start
            if len(ids)==0:continue
            x=np.linalg.solve(A[ids],b[ids,:,None])[:,pi,0]
            out[0,ids]=x.real;out[1,ids]=x.imag
        return out
    sbm_nom=sbm_solve(SignalFields.abs_pointing_field(scan,3,0.,0.,tcenter,zeros,-(dt+1j*dp),zeros,zeros))
    sbm_p=sbm_solve(SignalFields.abs_pointing_field(scan,3,rho,-az,tcenter,zeros,-(dt+1j*dp),zeros,zeros))-sbm_nom
    np.testing.assert_allclose(sbm_p,solve(first,h2,h4,3),atol=1e-9,rtol=0)
    print("SBM first-order 3x3 I-only identity verified",flush=True)
    # Stream all 157.8 million nominal and perturbed temperature samples.
    cache=root/"i2p_tod_rhs.h5"
    if cache.exists():
        with h5py.File(cache) as f:
            nom=f["nom"][:];actual_delta=f["actual_delta"][:];center_delta=f["center_delta"][:]
        print("Loaded cached T-only RHS",flush=True)
    else:
        nom=np.zeros((3,npix));actual_delta=np.zeros((3,npix));center_delta=np.zeros((3,npix))
        independent_hits=np.zeros(npix,np.int64)
        alm=np.ascontiguousarray(talm[None,:])
        start=time.monotonic();processed=0
        args.scan_h5=None;args.centered=False;args.stream_log="i2p_scan_stream.log"
        for p,eta in chunks(args,total):
            n=len(p);pix=hp.ang2pix(nside,p[:,0],p[:,1])
            independent_hits+=np.bincount(pix,minlength=npix)
            loc1,_=true_attitude(p,rho,az)
            pcenter=p.copy();pcenter[:,0],pcenter[:,1]=hp.pix2ang(nside,pix)
            locc,_=true_attitude(pcenter,rho,az)
            loc=np.ascontiguousarray(np.concatenate((p[:,:2],loc1,locc)))
            t=synthesis_general(alm=alm,spin=0,lmax=lmax,loc=loc,epsilon=1e-11,nthreads=args.threads)[0]
            t0,t1,tc=t[:n],t[n:2*n],t[2*n:]
            chi=2*p[:,2]+4*eta;c,s=np.cos(chi),np.sin(chi)
            def add(rhs,d):
                rhs[0]+=np.bincount(pix,d,minlength=npix)
                rhs[1]+=np.bincount(pix,d*c,minlength=npix)
                rhs[2]+=np.bincount(pix,d*s,minlength=npix)
            add(nom,t0);add(actual_delta,t1-t0);add(center_delta,tc-tcenter[pix])
            processed+=n
            print("T-only",processed,"/",total,"elapsed",round(time.monotonic()-start,1),flush=True)
        np.testing.assert_array_equal(independent_hits,hits)
        nom/=hits;actual_delta/=hits;center_delta/=hits
        np.testing.assert_allclose(center_nom[0],tcenter,atol=0,rtol=0)
    
        with h5py.File(cache,"x") as f:
            f["nom"]=nom;f["actual_delta"]=actual_delta;f["center_delta"]=center_delta
    maps={}
    for dim in (2,3):
        maps[f"nominal_actual_{dim}"]=solve(nom,h2,h4,dim)
        maps[f"nominal_center_{dim}"]=solve(center_nom,h2,h4,dim)
        maps[f"point_actual_{dim}"]=solve(actual_delta,h2,h4,dim)
        maps[f"point_center_exact_{dim}"]=solve(center_delta,h2,h4,dim)
        maps[f"point_sbm_first_{dim}"]=solve(first,h2,h4,dim)
    maps["nominal_actual_2_center_T_subtracted"]=solve(nom-center_nom,h2,h4,2)
    # Reconstruct gain pair-difference RHS from the verified exact Gaussian
    # 2x2 maps and the same nominal pixel-mean temperature. Only I contributes
    # to the polarization difference for opposite gains on a matched pair.
    with h5py.File(root/"direct_gaussian_maps.h5") as f:
        tavg=f["gain_nominal"][0,:];p2=f["gain_delta"][1:,:]
    rhs_actual=rhs_from_p2(p2,.001*tavg,gh4)
    dt_center=.001*tcenter
    rhs_center=np.array((dt_center,dt_center*gh2.real,dt_center*gh2.imag))
    for dim in (2,3):
        maps[f"gain_actual_{dim}"]=solve(rhs_actual,gh2,gh4,dim,gain_valid)
        maps[f"gain_center_{dim}"]=solve(rhs_center,gh2,gh4,dim,gain_valid)
    # The public differential-gain 3x3 fit fits its scalar gain-leakage
    # component as a nuisance intercept separately from Q/U.
    gain_sbm2=sbm_solve(SignalFields.diff_gain_field(scan,2,.001,-.001,tcenter,zeros),gain_valid)
    gain_sbm3=sbm_solve(SignalFields.diff_gain_field(scan,3,.001,-.001,tcenter,zeros),gain_valid)
    np.testing.assert_allclose(maps["gain_center_2"],gain_sbm2,atol=1e-9,rtol=0)
    np.testing.assert_allclose(maps["gain_center_3"],gain_sbm3,atol=1e-9,rtol=0)
    maps["gain_sbm_2"]=gain_sbm2;maps["gain_sbm_3"]=gain_sbm3
    print("SBM differential-gain 2x2 and 3x3 identities verified",flush=True)

    def stats(m,valid):
        cl=hp.anafast(np.vstack((np.zeros(npix),m)),lmax=lmax)[2]
        def power(stop):
            return float(np.sum((2*np.arange(2,stop+1)+1)*cl[2:stop+1])/(4*np.pi))
        return dict(qu_rms=float(np.sqrt(np.mean(m[:,valid]**2))),bb_variance_2_200=power(min(200,lmax)),
                    bb_variance_2_lmax=power(lmax)),cl
    results={};spectra={}
    with h5py.File(root/"i2p_estimators_maps.h5","x") as f:
        for key,m in maps.items():
            valid=gain_valid if key.startswith("gain_") else np.ones(npix,bool)
            row,cl=stats(m,valid);row["valid_pixels"]=int(valid.sum());results[key]=row;spectra[key]=cl
            g=f.create_group(key);g["qu"]=m;g["bb"]=cl
            print(key,json.dumps(row),flush=True)
    (root/"i2p_estimators_comparison.json").write_text(json.dumps(dict(nside=nside,lmax=lmax,samples=total,
        beam_fwhm_deg=.5,pointing_arcmin=1.,gain_difference=.002,gain_3x3_valid_pixels=int(gain_valid.sum()),results=results),indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("sbm_source",type=Path)
    p.add_argument("--chunk",type=int,default=5_000_000);p.add_argument("--threads",type=int,default=16)
    main(p.parse_args())

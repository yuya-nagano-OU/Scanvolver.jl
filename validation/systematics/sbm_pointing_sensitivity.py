"""Independent T-only pointing study: density, direction and CMB realization.

The pixel-centre first-order RHS is the SBM identity previously verified in
i2p_estimators.py. The normal matrix and every RHS are independently streamed.
The nested scans use the exact same 10-Hz trajectory sampled at 2.5, 5 and 10 Hz.
"""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import h5py
import healpy as hp
import numpy as np
from ducc0.sht.experimental import synthesis_general
from gaussian_tod_oracle import chunks, true_attitude
from i2p_estimators import condition_mask, solve


def accumulate(rhs, pix, value, c, s):
    for row, weighted in zip(rhs, (value, value*c, value*s)):
        row += np.bincount(pix, weighted, minlength=len(row))


def polarization_alm(qu, valid, lmax):
    # Identical mask and non-iterative spin-2 transform for all cases.
    return hp.map2alm_spin(np.where(valid, qu, 0.), 2, lmax=lmax)[1]


def spectra(actual, reference, nominal, valid, lmax):
    a, r, n = [polarization_alm(qu, valid, lmax) for qu in (actual, reference, nominal)]
    cl = dict(actual=hp.alm2cl(a), reference=hp.alm2cl(r),
              cross=hp.alm2cl(a,r), residual=hp.alm2cl(a-r),
              nominal=hp.alm2cl(n), nominal_delta_cross=hp.alm2cl(n,a))
    cl["total"]=cl["nominal"]+cl["actual"]+2*cl["nominal_delta_cross"]
    ell=np.arange(lmax+1)
    bands={}
    for lo,hi in ((2,40),(41,200),(2,200),(201,600),(601,lmax),(2,lmax)):
        if hi<lo or hi>lmax:
            continue
        sl=slice(lo,hi+1)
        w=2*ell[sl]+1
        power={key:float(np.dot(w,value[sl])/(4*np.pi)) for key,value in cl.items()}
        ref=power["reference"]
        dell=ell[sl]*(ell[sl]+1)/(2*np.pi)
        bands[f"{lo}-{hi}"]=dict(bb_total_ratio=power["actual"]/ref,
            transfer=power["cross"]/ref, residual_to_reference=power["residual"]/ref,
            d_ell_mean={key:float(np.mean(dell*value[sl])) for key,value in cl.items()},
            **power)
    return cl, dict(relative_qu_rms=float(np.linalg.norm((actual-reference)[:,valid])/
        np.linalg.norm(reference[:,valid])), bands=bands)


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    with h5py.File(args.fixture/"fixture.h5") as f:
        lmax=int(f.attrs["lmax"]);window=f["window"][:,0]
        blended=f["sky"][:,0]
    with h5py.File(args.fixture/"crosslinks.h5") as f:
        nside=hp.npix2nside(len(f["hits"]))
    npix=hp.nside2npix(nside)
    rates=(2.5,5.,10.)
    config=(args.fixture/"gaussian_scan_config.toml").read_text()
    assert config.count("sampling_rate_hz = 5.0")==1
    config_path=args.output/"gaussian_scan_config.toml"
    config_path.write_text(config.replace("sampling_rate_hz = 5.0","sampling_rate_hz = 10.0"))
    total=int(365.25*86400*10)
    raw=[np.load(path,mmap_mode="r")[0] for path in args.sky]
    raw=[hp.resize_alm(a,hp.Alm.getlmax(len(a)),hp.Alm.getlmax(len(a)),lmax,lmax) for a in raw]
    # Compare source spectra on both sides of the original stitched-ell boundary.
    # The sensitivity analysis itself uses complete individual realizations.
    boundary={}
    for name,a in (("stitched",blended),("full_seed0",raw[0])):
        cl=hp.alm2cl(a)
        ell=np.arange(len(cl));d=ell*(ell+1)*cl/(2*np.pi)
        boundary[name]={str(lo)+"-"+str(hi):float(np.mean(d[lo:hi+1]))
                        for lo,hi in ((110,128),(129,150))}
    (args.output/"sky_boundary.json").write_text(json.dumps(boundary,indent=2)+"\n")
    alms=[np.ascontiguousarray(hp.almxfl(a,window)[None,:]) for a in raw]
    centers=[hp.alm2map_der1(a[0],nside,lmax=lmax) for a in alms]
    azimuth=.73;rho=np.deg2rad(1/60)
    # Vary one physical parameter at a time around the seed-0, 5-Hz case.
    cases=[("rate_2p5",0,azimuth,rho,2.5),("baseline",0,azimuth,rho,5.),
           ("rate_10",0,azimuth,rho,10.),("direction_2",0,azimuth+2*np.pi/3,rho,5.),
           ("direction_3",0,azimuth+4*np.pi/3,rho,5.),("seed_1",1,azimuth,rho,5.),
           ("seed_2",2,azimuth,rho,5.),("half_offset",0,azimuth,rho/2,5.)]
    normal={rate:np.zeros((5,npix)) for rate in rates}
    data={name:np.zeros((3,3,npix)) for name,_,_,_,_ in cases} # nominal, actual delta, SBM
    center_exact={key:np.zeros((3,npix)) for key in ("baseline","half_offset")}
    stream=SimpleNamespace(root=args.output,scan_config=config_path,scan_h5=None,
                           centered=False,chunk=args.chunk,stream_log="scan.log")
    def synth(seed,loc):
        return synthesis_general(alm=alms[seed],spin=0,lmax=lmax,
            loc=np.ascontiguousarray(loc),epsilon=1e-11,nthreads=args.threads)[0]
    processed=0
    for p,eta in chunks(stream,total):
        pix=hp.ang2pix(nside,p[:,0],p[:,1])
        chi=2*p[:,2]+4*eta
        c,s=np.cos(chi),np.sin(chi)
        slices={rate:slice((-processed)%int(10/rate),None,int(10/rate)) for rate in rates}
        for rate,sl in slices.items():
            ix=pix[sl];cc=c[sl];ss=s[sl]
            for row,w in zip(normal[rate],(np.ones(len(ix)),cc,ss,cc*cc-ss*ss,2*cc*ss)):
                row+=np.bincount(ix,w,minlength=npix)
        sl5=slices[5.]
        # All directions use the same nominal seed-0 signal.
        nominal={0:synth(0,p[:,:2]),1:synth(1,p[sl5,:2]),2:synth(2,p[sl5,:2])}
        loc,_=true_attitude(p,rho,azimuth)
        delta10=synth(0,loc)-nominal[0]
        for name,seed,az,offset,rate in cases:
            sl=slices[rate]
            ix=pix[sl];cc=c[sl];ss=s[sl]
            sub=p[sl]
            nom=nominal[0][sl] if seed==0 else nominal[seed]
            if seed==0 and az==azimuth and offset==rho:
                d=delta10[sl]
            else:
                loc,_=true_attitude(sub,offset,az)
                d=synth(seed,loc)-nom
            t,dt,dp=centers[seed]
            angle=sub[:,2]+az
            linear=offset*(dt[ix]*np.cos(angle)+dp[ix]*np.sin(angle))
            for rhs,v in zip(data[name],(nom,d,linear)):
                accumulate(rhs,ix,v,cc,ss)
            if name in center_exact:
                center=sub.copy()
                center[:,0],center[:,1]=hp.pix2ang(nside,ix)
                loc,_=true_attitude(center,offset,az)
                accumulate(center_exact[name],ix,synth(seed,loc)-t[ix],cc,ss)
        processed+=len(p)
        print("Samples",processed,"/",total,flush=True)

    moments={}
    for rate,a in normal.items():
        h=a[0];denom=np.maximum(h,1)
        h2=(a[1]+1j*a[2])/denom;h4=(a[3]+1j*a[4])/denom
        mask=(h>0)&condition_mask(h2,h4)
        moments[rate]=(h,h2,h4,mask)
    valid=np.logical_and.reduce([v[3] for v in moments.values()])
    results=dict(nside=nside,lmax=lmax,beam_fwhm_arcmin=30,
        seeds=[str(path) for path in args.sky], common_valid_pixels=int(valid.sum()),
        scan={str(rate):dict(hits=int(h.sum()),minimum_hits=int(h.min()),
            median_hits=float(np.median(h)),valid_pixels=int(mask.sum()))
            for rate,(h,_,_,mask) in moments.items()},cases={})
    all_spectra={}
    for name,seed,az,offset,rate in cases:
        h,h2,h4,_=moments[rate]
        den=np.maximum(h,1)
        row=dict(seed=seed,azimuth_rad=az,pointing_arcmin=float(np.rad2deg(offset)*60),rate_hz=rate)
        for dim in (2,3):
            nom,actual,ref=[solve(rhs/den,h2,h4,dim,valid) for rhs in data[name]]
            cl,summary=spectra(actual,ref,nom,valid,lmax)
            row[str(dim)]=summary
            for key,value in cl.items():
                all_spectra[f"{name}_{dim}_{key}"]=value
            if name in center_exact:
                exact=solve(center_exact[name]/den,h2,h4,dim,valid)
                summary["center_exact_vs_first_order_qu_relative"]=float(
                    np.linalg.norm((exact-ref)[:,valid])/np.linalg.norm(ref[:,valid]))
        results["cases"][name]=row
        print(name,json.dumps(row),flush=True)
    np.savez_compressed(args.output/"bb_spectra.npz",**all_spectra)
    (args.output/"sensitivity.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("fixture",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("sky",type=Path,nargs=3)
    parser.add_argument("--chunk",type=int,default=5_000_000)
    parser.add_argument("--threads",type=int,default=16)
    main(parser.parse_args())

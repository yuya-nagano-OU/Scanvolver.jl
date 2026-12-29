"""Compare an exact analyzer-angle rotation with SBM using common scan samples."""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
os.environ.setdefault("OMP_NUM_THREADS","8")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import h5py
import healpy as hp
import numpy as np
from ducc0.sht.experimental import synthesis_general
from gaussian_tod_oracle import chunks
from i2p_estimators import condition_mask,solve


def main(args):
    sys.path.insert(0,str(args.sbm_source))
    from sbm import ScanFields,SignalFields
    from sbm.signal_fields import Field
    args.output.mkdir()
    with h5py.File(args.fixture/"fixture.h5") as f:
        lmax=int(f.attrs["lmax"]);window=f["window"][:]
        sky=f["sky"][:].T
    with h5py.File(args.fixture/"crosslinks.h5") as f:
        hits=f["hits"][:]
        modes=[tuple(pair) for pair in f["pairs"][:]]
        expected={}
        for key in ((2,-4),(4,-8),(4,0)):
            index=modes.index(key)
            expected[key]=(f["real"][index,:]+1j*f["imag"][index,:])/np.maximum(hits,1)
    nside=hp.npix2nside(len(hits));npix=len(hits);total=int(hits.sum())
    assert np.all(hits>0)
    alms=np.ascontiguousarray([hp.almxfl(sky[i],window[:,i]) for i in (1,2)])
    angle=np.deg2rad(args.angle_deg)
    # Positive analyzer E/B rotation has opposite demodulated phase for
    # the fixed-HWP and the ideal rotating-HWP conventions.
    phases={"qpair":np.expm1(-2j*angle),"hwp":np.expm1(2j*angle)}
    center=hp.alm2map_spin(alms,nside,2,lmax=lmax)
    center_pol=center[0]+1j*center[1]
    input_ee=hp.alm2cl(alms[0])

    # The actual TOD and each normal moment are accumulated from the CPU
    # scan independently of the stored GPU crosslinks.
    rhs={name:np.zeros((3,npix)) for name in phases}
    measured=np.zeros((6,npix));independent_hits=np.zeros(npix,np.int64)
    stream=SimpleNamespace(root=args.output,scan_h5=None,chunk=args.chunk,centered=False,
        scan_config=args.fixture/"gaussian_scan_config.toml",stream_log="scan.log")
    for p,eta in chunks(stream,total):
        pix=hp.ang2pix(nside,p[:,0],p[:,1])
        independent_hits+=np.bincount(pix,minlength=npix)
        qu=synthesis_general(alm=alms,spin=2,lmax=lmax,loc=np.ascontiguousarray(p[:,:2]),
                            epsilon=1e-11,nthreads=args.threads)
        pol=qu[0]+1j*qu[1]
        for name,chi in (("qpair",2*p[:,2]),("hwp",2*p[:,2]+4*eta)):
            c,s=np.cos(chi),np.sin(chi)
            delta=phases[name]*pol
            d=delta.real*c+delta.imag*s
            for row,w in zip(rhs[name],(d,d*c,d*s)):
                row+=np.bincount(pix,w,minlength=npix)
            vals=(c*c-s*s,2*c*s) if name=="qpair" else (c,s,c*c-s*s,2*c*s)
            dest=measured[4:] if name=="qpair" else measured[:4]
            for row,w in zip(dest,vals):
                row+=np.bincount(pix,w,minlength=npix)
        print("TOD",int(independent_hits.sum()),"/",total,flush=True)
    np.testing.assert_array_equal(independent_hits,hits)
    measured/=hits
    links={key:measured[i]+1j*measured[i+1] for key,i in (((2,-4),0),((4,-8),2),((4,0),4))}
    link_errors={}
    for key,value in links.items():
        link_errors[str(key)]=float(np.max(np.abs(value-expected[key])))
        np.testing.assert_allclose(value,expected[key],atol=2e-8,rtol=0)
    h2,h4=links[(2,-4)],links[(4,-8)]
    pair4=links[(4,0)]
    pair_valid=.25*(1-np.abs(pair4))>.001
    hwp_valid=condition_mask(h2,h4)
    maps={}
    results=dict(nside=nside,lmax=lmax,beam_fwhm_deg=.5,samples=total,
        angle_deg=args.angle_deg,sky="E-only",crosslink_max_abs=link_errors,
        ideal_bb_over_ee=float(np.sin(2*angle)**2),modes={})
    class SparseScan(ScanFields):
        def __init__(self,valid):
            super().__init__()
            self.nside=nside;self.npix=npix;self.hitmap=np.where(valid,hits,0);self.xlink_threshold=1.
        def get_xlink(self,n,m):
            n,m=int(n),int(m)
            if n==0 and m==0:return np.ones(npix,complex)
            if n<0 or (n==0 and m<0):return links[-n,-m].conj()
            return links[n,m]

    for name,valid in (("qpair",pair_valid),("hwp",hwp_valid)):
        has_hwp=name=="hwp"
        dimension=3 if has_hwp else 2
        field_phase=-4 if has_hwp else 0
        actual=solve(rhs[name]/hits,h2 if has_hwp else np.zeros_like(h2),
                     h4 if has_hwp else pair4,dimension,valid)
        # SBM has no dedicated polarization-angle constructor. Supply the
        # exact spin +/-2 field perturbation and call its normal solver.
        scan=SparseScan(valid)
        pdelta=phases[name]*center_pol
        field=Field(pdelta/2,spin_n=2,spin_m=field_phase)
        signal=SignalFields(field,field.conj())
        sp2=signal.get_coupled_field(scan,2,field_phase)
        fields=[sp2,sp2.conj()]
        if has_hwp:
            fields.insert(0,signal.get_coupled_field(scan,0,0))
        signal.build_linear_system(fields)
        ns=np.asarray(signal.spin_n_basis);ms=np.asarray(signal.spin_m_basis)
        matrix=scan.create_covmat(ns,ms).transpose(2,0,1)
        b=signal.coupled_fields.T
        pi=np.where((ns==-2)&(ms==4))[0][0] if has_hwp else np.where((ns==2)&(ms==0))[0][0]
        sbm=np.zeros((2,npix))
        for start in range(0,npix,1<<16):
            ids=np.flatnonzero(valid[start:start+(1<<16)])+start
            if len(ids):
                x=np.linalg.solve(matrix[ids],b[ids,:,None])[:,pi,0]
                sbm[:,ids]=np.array([x.real,x.imag])
        np.testing.assert_allclose(sbm[:,valid],np.array([pdelta.real,pdelta.imag])[:,valid],
                                   rtol=1e-11,atol=1e-10)
        a=np.vstack((np.zeros(npix),actual));s=np.vstack((np.zeros(npix),sbm))
        ba=hp.map2alm_spin(actual,2,lmax=lmax)[1]
        bs=hp.map2alm_spin(sbm,2,lmax=lmax)[1]
        ca,cb,cross,residual=hp.alm2cl(ba),hp.alm2cl(bs),hp.alm2cl(ba,bs),hp.alm2cl(ba-bs)
        ell=np.arange(lmax+1);weights=2*ell+1
        def band(lo,hi):
            sl=slice(lo,hi+1);w=weights[sl]
            ref=np.dot(w,cb[sl]);power=np.dot(w,ca[sl]);ee=np.dot(w,input_ee[sl])
            return dict(bb_total_ratio=float(power/ref),
                bb_transfer=float(np.dot(w,cross[sl])/ref),
                bb_residual_ratio=float(np.dot(w,residual[sl])/ref),
                bb_rel_l2=float(np.linalg.norm(ca[sl]-cb[sl])/np.linalg.norm(cb[sl])),
                actual_bb_over_ee=float(power/ee),sbm_bb_over_ee=float(ref/ee))
        bins=((2,40),(2,200),(201,600),(601,lmax),(2,lmax))
        bands={f"{lo}-{hi}":band(lo,hi) for lo,hi in bins if lo<=hi<=lmax}
        row=dict(valid_pixels=int(valid.sum()),qu_relative_rms=float(np.linalg.norm((actual-sbm)[:,valid])/
            np.linalg.norm(sbm[:,valid])),full_band=band(2,lmax),through_200=band(2,min(200,lmax)),bands=bands)
        results["modes"][name]=row;print(name,json.dumps(row),flush=True)
        maps[name]=(actual,sbm,valid)
        np.savez_compressed(args.output/f"{name}_vs_sbm.npz",scanvolver=a,sbm=s,
            valid=valid,bb_scanvolver=ca,bb_sbm=cb,bb_residual=residual)
    with h5py.File(args.output/"maps.h5","x") as f:
        f["hits"]=hits
        for name,(actual,sbm,valid) in maps.items():
            group=f.create_group(name)
            group["actual"]=actual;group["sbm"]=sbm;group["valid"]=valid
    (args.output/"comparison.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("fixture",type=Path);parser.add_argument("output",type=Path)
    parser.add_argument("sbm_source",type=Path)
    parser.add_argument("--angle-deg",type=float,default=.5)
    parser.add_argument("--chunk",type=int,default=5_000_000)
    parser.add_argument("--threads",type=int,default=16)
    main(parser.parse_args())

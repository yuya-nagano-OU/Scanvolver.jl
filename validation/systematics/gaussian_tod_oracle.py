"""Independent exact Gaussian-beam TOD / mapmaking oracle, streamed by chunks."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
os.environ.setdefault("OMP_NUM_THREADS","4")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import h5py
import healpy as hp
import numpy as np
from ducc0.sht.experimental import synthesis_general

def chunks(args,total):
    if args.scan_h5:
        with h5py.File(args.scan_h5) as f:
            assert len(f["theta"])==total
            for start in range(0,total,args.chunk):
                end=min(start+args.chunk,total)
                p=np.column_stack([f[k][start:end] for k in ("theta","phi","psi")])
                yield p,f["eta"][start:end]
        return
    repo=Path(__file__).resolve().parents[2]
    config=getattr(args,"scan_config",None) or args.root/"gaussian_scan_config.toml"
    cmd=[os.path.expanduser("~/.juliaup/bin/julia"),"--project=notebook","--threads=6",
         str(Path(__file__).with_name("stream_gaussian_pointings.jl")),str(config),str(args.chunk)]
    stream_log=getattr(args,"stream_log","gaussian_center_stream.log" if args.centered else "gaussian_scan_stream.log")
    with (args.root/stream_log).open("w") as err:
        proc=subprocess.Popen(cmd,cwd=repo,stdout=subprocess.PIPE,stderr=err,
                              env=dict(os.environ,OPENBLAS_NUM_THREADS="1"))
        try:
            for start in range(0,total,args.chunk):
                n=min(args.chunk,total-start)
                raw=proc.stdout.read(3*n*8)
                if len(raw)!=3*n*8:raise RuntimeError("short pointing stream")
                p=np.frombuffer(raw,np.float64).reshape(n,3)
                raw_eta=proc.stdout.read(n*8)
                if len(raw_eta)!=n*8:raise RuntimeError("short HWP stream")
                yield p,np.frombuffer(raw_eta,np.float64)
            assert proc.stdout.read(1)==b"" and proc.wait()==0
        finally:
            if proc.poll() is None:
                proc.terminate();proc.wait()

def true_attitude(p,rho,az):
    theta,phi,psi=p.T
    st,ct=np.sin(theta),np.cos(theta)
    sp,cp=np.sin(phi),np.cos(phi)
    nz=np.column_stack((st*cp,st*sp,ct))
    e_theta=np.column_stack((ct*cp,ct*sp,-st))
    e_phi=np.column_stack((-sp,cp,np.zeros(len(theta))))
    angle=psi+az
    u=np.cos(angle)[:,None]*e_theta+np.sin(angle)[:,None]*e_phi
    v=-np.sin(angle)[:,None]*e_theta+np.cos(angle)[:,None]*e_phi
    nt=np.cos(rho)*nz+np.sin(rho)*u
    ut=np.cos(rho)*u-np.sin(rho)*nz
    xt=np.cos(az)*ut-np.sin(az)*v
    th=np.arctan2(np.hypot(nt[:,0],nt[:,1]),nt[:,2])
    ph=np.mod(np.arctan2(nt[:,1],nt[:,0]),2*np.pi)
    st,ct=np.sin(th),np.cos(th);sp,cp=np.sin(ph),np.cos(ph)
    x_theta=xt[:,0]*ct*cp+xt[:,1]*ct*sp-xt[:,2]*st
    x_phi=-xt[:,0]*sp+xt[:,1]*cp
    return np.column_stack((th,ph)),np.arctan2(x_phi,x_theta)

def main(args):
    root=args.root
    with h5py.File(root/"fixture.h5") as f:
        lmax=int(f.attrs["lmax"]);sky=f["sky"][:].T;window=f["window"][:]
        beam_deg=float(f.attrs.get("beam_fwhm_deg",5.))
    with h5py.File(root/"crosslinks.h5") as f:
        hits=f["hits"][:];pairs=[tuple(x) for x in f["pairs"][:]]
        def link(n,m):
            j=pairs.index((n,m))
            return (f["real"][j,:]+1j*f["imag"][j,:])/np.maximum(hits,1)
        h2,h4=link(2,-4),link(4,-8)
        gh4=link(4,0)
    nside=hp.npix2nside(len(hits));npix=len(hits);total=int(hits.sum())
    alms=np.ascontiguousarray([hp.almxfl(sky[i],window[:,i]) for i in range(3)])
    def synthesis(loc):
        loc=np.ascontiguousarray(loc)
        t=synthesis_general(alm=alms[:1],spin=0,lmax=lmax,loc=loc,
                            epsilon=1e-11,nthreads=args.threads)[0]
        qu=synthesis_general(alm=alms[1:],spin=2,lmax=lmax,loc=loc,
                             epsilon=1e-11,nthreads=args.threads)
        return t,qu[0],qu[1]
    # Confirm the HEALPix spin convention at pixel centres independently.
    probe=np.linspace(0,npix-1,128,dtype=int)
    loc=np.column_stack(hp.pix2ang(nside,probe))
    actual=np.array(synthesis(loc))
    center=hp.alm2map(alms,nside,lmax=lmax)[:,probe]
    probe_error=float(np.max(np.abs(actual-center)))
    print("DUCC vs HEALPix centre synthesis max absolute error",probe_error,flush=True)
    np.testing.assert_allclose(actual,center,rtol=1e-8,atol=1e-7)

    point_nom=np.zeros((3,npix));point_delta=np.zeros((3,npix))
    gain_nom=np.zeros((3,npix));gain_delta=np.zeros((3,npix))
    independent_hits=np.zeros(npix,np.int64)
    independent_links=np.zeros((6,npix))
    def add_link(index,pix,value):
        independent_links[index]+=np.bincount(pix,value,minlength=npix)
    def accumulate(out,pix,intensity,polar_signal,c,s):
        out[0]+=np.bincount(pix,intensity,minlength=npix)
        out[1]+=np.bincount(pix,polar_signal*c,minlength=npix)
        out[2]+=np.bincount(pix,polar_signal*s,minlength=npix)
    start=time.monotonic();processed=0
    rho=np.deg2rad(1/60);az=.73
    for p,eta in chunks(args,total):
        n=len(p);pix=hp.ang2pix(nside,p[:,0],p[:,1])
        independent_hits+=np.bincount(pix,minlength=npix)
        if args.centered:
            p=p.copy()
            p[:,0],p[:,1]=hp.pix2ang(nside,pix)
        loc1,psi1=true_attitude(p,rho,az)
        loc=np.concatenate((p[:,:2],loc1))
        t,q,u=synthesis(loc)
        t0,t1=t[:n],t[n:];q0,q1=q[:n],q[n:];u0,u1=u[:n],u[n:]
        chi=2*p[:,2]+4*eta
        c,s=np.cos(chi),np.sin(chi)
        for j,value in enumerate((c,s,c*c-s*s,2*c*s)):
            add_link(j,pix,value)
        chi1=2*psi1+4*eta
        d0=t0+q0*c+u0*s
        d1=t1+q1*np.cos(chi1)+u1*np.sin(chi1)
        d=d1-d0
        accumulate(point_nom,pix,d0,d0,c,s)
        accumulate(point_delta,pix,d,d,c,s)
        c,s=np.cos(2*p[:,2]),np.sin(2*p[:,2])
        add_link(4,pix,c*c-s*s);add_link(5,pix,2*c*s)
        polarized=q0*c+u0*s
        accumulate(gain_nom,pix,t0,polarized,c,s)
        accumulate(gain_delta,pix,.001*polarized,.001*t0,c,s)
        processed+=n
        print("TOD",processed,"/",total,"elapsed",round(time.monotonic()-start,1),flush=True)
        del loc,loc1,t,q,u,p,eta
    np.testing.assert_array_equal(independent_hits,hits)
    normal=np.maximum(independent_hits,1)
    independent_links/=normal
    independently_measured=[independent_links[i]+1j*independent_links[i+1] for i in (0,2,4)]
    # Streaming independently split CPU observations at absolute mission
    # times (up to 3.16e7 s here) can shift the HWP phase by several
    # nanoradians through floating-point time rounding. The matching
    # spin-4 moment can differ by twice the spin-2 phase error.
    link_errors=[]
    for measured,reference in zip(independently_measured,(h2,h4,gh4)):
        link_errors.append(float(np.max(np.abs(measured-reference))))
        np.testing.assert_allclose(measured,reference,atol=2e-8,rtol=0)
    print("Independent h2, h4, pair h4 max absolute errors",link_errors,flush=True)
    h2,h4,gh4=independently_measured

    def solve_point(rhs):
        out=np.empty_like(rhs)
        for i in range(0,npix,1<<16):
            sl=slice(i,min(i+(1<<16),npix));a=h2[sl];b=h4[sl]
            A=np.zeros((len(a),3,3))
            A[:,0,0]=1;A[:,0,1]=A[:,1,0]=a.real;A[:,0,2]=A[:,2,0]=a.imag
            A[:,1,1]=.5*(1+b.real);A[:,2,2]=.5*(1-b.real)
            A[:,1,2]=A[:,2,1]=.5*b.imag
            out[:,sl]=np.linalg.solve(A,(rhs[:,sl]/hits[sl]).T[:,:,None])[:,:,0].T
        return out
    def solve_gain(rhs):
        b=gh4
        a=.5*(1+b.real);d=.5*(1-b.real);c=.5*b.imag;det=a*d-c*c
        return np.vstack((rhs[0]/hits,(d*rhs[1]-c*rhs[2])/(det*hits),
                         (a*rhs[2]-c*rhs[1])/(det*hits)))
    p0,pd=solve_point(point_nom),solve_point(point_delta)
    g0,gd=solve_gain(gain_nom),solve_gain(gain_delta)
    p1=p0+pd;g1=g0+gd

    if not args.centered and (root/"pilot_committed_maps.h5").exists():
        with h5py.File(root/"pilot_committed_maps.h5") as f:
            for kind,actual in (("pointing",p1),("gain",g1)):
                g=f[kind];lo,hi=int(g.attrs["lo"]),int(g.attrs["hi"])
                np.testing.assert_array_equal(g["hits"][:],hits[lo:hi])
                expected=g["map"][:]
                residual=actual[:,lo:hi]-expected
                print("Scanvolver committed",kind,"max",np.max(np.abs(residual)),
                      "relative RMS",np.linalg.norm(residual)/np.linalg.norm(expected),flush=True)
                np.testing.assert_allclose(actual[:,lo:hi],expected,rtol=1e-7,atol=1e-6)
    elif not args.centered and args.previous_maps:
        for name,actual in (("actual_nominal",p0),("actual_pointing",p1),
                            ("gain_nominal",g0),("gain_differential",g1)):
            with h5py.File(args.previous_maps/name/"maps.h5") as f:
                expected=f["map"][0,:,:]
                np.testing.assert_array_equal(f["hits"][0],hits)
            print("Scanvolver",name,"max",np.max(np.abs(actual-expected)),flush=True)
            np.testing.assert_allclose(actual,expected,rtol=1e-7,atol=1e-6)
    with h5py.File(root/("direct_centered_gaussian_maps.h5" if args.centered else "direct_gaussian_maps.h5"),"x") as f:
        f["pointing_nominal"]=p0;f["pointing_actual"]=p1;f["pointing_delta"]=pd
        f["gain_nominal"]=g0;f["gain_actual"]=g1;f["gain_delta"]=gd;f["hits"]=hits
        f.attrs["ducc_center_max_abs_error"]=probe_error
        f.attrs["independent_link_max_abs_errors"]=link_errors
    if (root/"sbm_reference.h5").exists():
        results={}
        with h5py.File(root/"sbm_reference.h5") as f:
            for kind,a in (("pointing",pd),("gain",gd)):
                b=f[kind][:]
                a=a.copy();b[0]=0;a[0]=0
                residual=a[1:]-b[1:]
                ca=hp.anafast(a,lmax=lmax)[2];cb=hp.anafast(b,lmax=lmax)[2]
                def spectrum_band(stop):
                    w=2*np.arange(stop+1)+1
                    return dict(bb_rel_l2=float(np.linalg.norm(ca[2:stop+1]-cb[2:stop+1])/np.linalg.norm(cb[2:stop+1])),
                        bb_total_ratio=float(np.sum(w[2:]*ca[2:stop+1])/np.sum(w[2:]*cb[2:stop+1])))
                row=dict(qu_rms=float(np.sqrt(np.mean(a[1:]**2))),
                    reference_qu_rms=float(np.sqrt(np.mean(b[1:]**2))),
                    residual_qu_rms=float(np.sqrt(np.mean(residual**2))),
                    relative_qu_rms=float(np.linalg.norm(residual)/np.linalg.norm(b[1:])),
                    full_band=spectrum_band(lmax),through_200=spectrum_band(min(200,lmax)))
                results[kind]=row;print(kind,json.dumps(row),flush=True)
                np.savez_compressed(root/("direct_"+("centered_" if args.centered else "")+kind+"_vs_sbm.npz"),
                    scanvolver=a,sbm=b,valid=np.ones(npix,bool),bb_scanvolver=ca,bb_sbm=cb)
        result=dict(nside=nside,lmax=lmax,beam_fwhm_deg=beam_deg,samples=total,
                    backend="independent Gaussian harmonic TOD with DUCC",pixel_centered=args.centered,
                    independent_link_max_abs_errors=link_errors,elapsed_s=time.monotonic()-start,**results)
        (root/("direct_centered_gaussian_comparison.json" if args.centered else "direct_gaussian_comparison.json")).write_text(json.dumps(result,indent=2)+"\n")
    print("COMPLETE direct Gaussian oracle",time.monotonic()-start,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path)
    p.add_argument("--scan-h5",type=Path);p.add_argument("--previous-maps",type=Path)
    p.add_argument("--chunk",type=int,default=5_000_000);p.add_argument("--threads",type=int,default=16)
    p.add_argument("--centered",action="store_true")
    main(p.parse_args())

"""Independent circular-beam TOD using the exact Scanvolver sample offsets.

Store raw differential RHS for T-only and P-only signals separately so
both estimators can be applied to exactly the same realization. The
linear pixel-centre control uses the actual SBM branch models and the
same Philox offsets. An antithetic seed isolates even-order effects.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
os.environ.setdefault("OMP_NUM_THREADS","8")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import h5py
import healpy as hp
import numpy as np
from ducc0.sht.experimental import synthesis_general


def stream(args,total,seeds):
    repo=Path(__file__).resolve().parents[2]
    command=[os.path.expanduser("~/.juliaup/bin/julia"),"--project=notebook","--threads=8",
        str(Path(__file__).with_name("stream_jitter_pointings.jl")),
        str(args.root/"gaussian_scan_config.toml"),str(args.chunk),str(args.sigma_arcsec),
        *map(str,seeds)]
    with (args.root/"tod_stream.log").open("w") as err:
        proc=subprocess.Popen(command,cwd=repo,stdout=subprocess.PIPE,stderr=err,
                              env=dict(os.environ,OPENBLAS_NUM_THREADS="1"))
        def read(n):
            raw=proc.stdout.read(8*n)
            if len(raw)!=8*n:raise RuntimeError(f"short stream ({len(raw)} of {8*n} bytes)")
            return np.frombuffer(raw,np.float64)
        try:
            for start in range(0,total,args.chunk):
                n=min(args.chunk,total-start)
                p=read(3*n).reshape(n,3);eta=read(n)
                yield p,eta,[read(2*n).reshape(n,2) for _ in seeds]
            assert proc.stdout.read(1)==b"" and proc.wait()==0
        finally:
            if proc.poll() is None:proc.terminate();proc.wait()


def shifted_attitude(p,dx,dy):
    theta,phi,psi=p.T
    rho=np.hypot(dx,dy);az=np.arctan2(dy,dx)
    st,ct=np.sin(theta),np.cos(theta);sp,cp=np.sin(phi),np.cos(phi)
    nz=np.column_stack((st*cp,st*sp,ct))
    e_theta=np.column_stack((ct*cp,ct*sp,-st));e_phi=np.column_stack((-sp,cp,np.zeros(len(theta))))
    angle=psi+az;ca=np.cos(angle)[:,None];sa=np.sin(angle)[:,None]
    u=ca*e_theta+sa*e_phi;v=-sa*e_theta+ca*e_phi
    cr=np.cos(rho)[:,None];sr=np.sin(rho)[:,None]
    nt=cr*nz+sr*u;ut=cr*u-sr*nz
    xt=np.cos(az)[:,None]*ut-np.sin(az)[:,None]*v
    th=np.arctan2(np.hypot(nt[:,0],nt[:,1]),nt[:,2])
    ph=np.mod(np.arctan2(nt[:,1],nt[:,0]),2*np.pi)
    st,ct=np.sin(th),np.cos(th);sp,cp=np.sin(ph),np.cos(ph)
    x_theta=xt[:,0]*ct*cp+xt[:,1]*ct*sp-xt[:,2]*st
    x_phi=-xt[:,0]*sp+xt[:,1]*cp
    return np.column_stack((th,ph)),np.arctan2(x_phi,x_theta)


def main(args):
    sys.path.insert(0,str(args.sbm_source))
    import sbm
    from sbm import systematics as sy
    from sbm.conventions import synthesis_phase
    seeds=[42,43,44,45]
    nside=512;npix=hp.nside2npix(nside);total=157788000
    dataset={}
    for lmax in args.lmax:
        with h5py.File(args.root/f"lmax{lmax}/fixture.h5") as f:
            raw=f["sky"][:].T;window=f["window"][:]
        alms=np.ascontiguousarray([hp.almxfl(raw[i],window[:,i]) for i in range(3)])
        # Use the two axes of the SBM linear offset model, independently
        # evaluated at pixel centres. Split the T and P responses.
        sky_t=alms.copy();sky_t[1:]=0
        sky_p=alms.copy();sky_p[0]=0
        units=[]
        for alm in (sky_t,sky_p):
            sky=sbm.Sky.from_alm(alm,nside)
            models=[sy.abs_pointing(sky,1.,chi) for chi in (0.,np.pi/2)]
            units.append([{c:np.asarray(model.component(*c)) for c in model.couples
                if np.any(model.component(*c))} for model in models])
        nseed=1 if lmax==40 else len(seeds)
        dataset[lmax]=dict(alms=alms,units=units,nseed=nseed,
            actual=np.zeros((nseed,2,3,npix)),linear=np.zeros((nseed,2,3,npix)),
            even=np.zeros((2,3,npix)) if lmax==1200 else None)
        print("Prepared",lmax,flush=True)

    def synth(alms,lmax,loc):
        points=np.ascontiguousarray(loc)
        t=synthesis_general(alm=alms[:1],spin=0,lmax=lmax,loc=points,
                            epsilon=1e-11,nthreads=args.threads)[0]
        qu=synthesis_general(alm=alms[1:],spin=2,lmax=lmax,loc=points,
                             epsilon=1e-11,nthreads=args.threads)
        return t,qu[0],qu[1]

    def bin_rhs(out,pix,t,pol,c,s):
        for signal,value in zip(out,(t,pol)):
            for row,w in zip(signal,(value,value*c,value*s)):
                row+=np.bincount(pix,w,minlength=npix)

    def center_gradients(units,pix,psi,eta):
        couples={couple for sig in units for axis in sig for couple in axis}
        phases={k:synthesis_phase(*k,psi,eta) for k in couples}
        grads=[]
        for signal in units:
            g=[]
            for axis in signal:
                value=np.zeros(len(pix))
                for k,field in axis.items():
                    value+=(1 if k==(0,0) else 2)*np.real(field[pix]*phases[k])
                g.append(value)
            grads.append(g)
        return grads

    # Compare the SBM unit offset signal with the exact rigid displacement
    # at sample positions deliberately placed at pixel centres.
    probe=np.linspace(0,npix-1,128,dtype=int)
    theta,phi=hp.pix2ang(nside,probe)
    psi=np.linspace(.1,2.,len(probe));eta=np.linspace(.2,1.,len(probe))
    points=np.column_stack((theta,phi,psi))
    epsilon=1e-7
    probe_lmax=max(dataset)
    d=dataset[probe_lmax]
    gradients=center_gradients(d["units"],probe,psi,eta)
    for axis in range(2):
        results=[]
        for sign in (-1,1):
            offsets=np.zeros((len(probe),2));offsets[:,axis]=sign*epsilon
            loc,ang=shifted_attitude(points,*offsets.T)
            t,q,u=synth(d["alms"],probe_lmax,loc)
            chi=2*ang+4*eta
            results.append(np.array((t,q*np.cos(chi)+u*np.sin(chi))))
        expected=(results[1]-results[0])/(2*epsilon)
        actual=np.array([g[axis] for g in gradients])
        for label,a,b in zip(("temperature","polarization"),actual,expected):
            err=np.linalg.norm(a-b)/np.linalg.norm(b)
            print("Centre derivative check",axis,label,err,flush=True)
            assert err<2e-5,(axis,label,err)
    hits=np.zeros(npix,np.int64);moments=np.zeros((4,npix))
    processed=0;start=time.monotonic()
    for p,eta,offsets in stream(args,total,seeds):
        pix=hp.ang2pix(nside,p[:,0],p[:,1])
        hits+=np.bincount(pix,minlength=npix)
        chi=2*p[:,2]+4*eta;c,s=np.cos(chi),np.sin(chi)
        for row,w in zip(moments,(c,s,c*c-s*s,2*c*s)):
            row+=np.bincount(pix,w,minlength=npix)
        for lmax,d in dataset.items():
            t,q,u=synth(d["alms"],lmax,p[:,:2]);nominal=q*c+u*s
            gradients=center_gradients(d["units"],pix,p[:,2],eta)
            for i,offset in enumerate(offsets[:d["nseed"]]):
                dx,dy=offset.T
                loc,psi1=shifted_attitude(p,dx,dy)
                t1,q1,u1=synth(d["alms"],lmax,loc)
                chi1=2*psi1+4*eta
                dt=t1-t;dp=q1*np.cos(chi1)+u1*np.sin(chi1)-nominal
                bin_rhs(d["actual"][i],pix,dt,dp,c,s)
                tl=gradients[0][0]*dx+gradients[0][1]*dy
                pl=gradients[1][0]*dx+gradients[1][1]*dy
                bin_rhs(d["linear"][i],pix,tl,pl,c,s)
                if i==0 and d["even"] is not None:
                    loc,psi1=shifted_attitude(p,-dx,-dy)
                    tm,qm,um=synth(d["alms"],lmax,loc)
                    chi1=2*psi1+4*eta
                    bin_rhs(d["even"],pix,.5*(dt+tm-t),
                        .5*(dp+qm*np.cos(chi1)+um*np.sin(chi1)-nominal),c,s)
        processed+=len(p);print("Samples",processed,"/",total,"elapsed",round(time.monotonic()-start,1),flush=True)
    np.testing.assert_equal(hits.sum(),total)
    for lmax,d in dataset.items():
        destination=args.root/f"lmax{lmax}/tod_rhs.h5"
        with h5py.File(destination,"x") as f:
            f["hits"]=hits;f["moments"]=moments
            f["actual"]=d["actual"];f["linear_center"]=d["linear"]
            if d["even"] is not None:f["even"]=d["even"]
            f["seeds"]=seeds[:d["nseed"]];f.attrs["sigma_arcsec_per_axis"]=args.sigma_arcsec
    print("COMPLETE",time.monotonic()-start,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path);parser.add_argument("sbm_source",type=Path)
    parser.add_argument("--sigma-arcsec",type=float,default=10.)
    parser.add_argument("--chunk",type=int,default=5_000_000)
    parser.add_argument("--threads",type=int,default=16)
    parser.add_argument("--lmax",type=int,nargs="+",default=[40,1200])
    main(parser.parse_args())

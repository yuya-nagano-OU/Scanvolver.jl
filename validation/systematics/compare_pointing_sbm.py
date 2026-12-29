"""Pixel-centred Gaussian-beam comparison with SBM's first-order absolute pointing model."""
import argparse
import json
import os
from pathlib import Path
import sys
os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("NUMBA_THREADING_LAYER","workqueue")
import h5py
import healpy as hp
import numpy as np

def prepare(root):
    nside,lmax,hits=8,12,24
    rng=np.random.default_rng(42)
    ell,m=hp.Alm.getlm(lmax)
    sky=(rng.normal(size=(3,len(ell)))+1j*rng.normal(size=(3,len(ell))))/(ell+1)**2
    sky[1:]*=.15
    sky[:,m==0]=sky[:,m==0].real
    sky[1:,ell<2]=0
    sky[0,0]=0
    norm=np.sqrt((2*np.arange(lmax+1)+1)/(4*np.pi))
    window=hp.gauss_beam(np.deg2rad(10.),lmax=lmax,pol=True)
    beam=np.zeros_like(sky)
    beam[0,:lmax+1]=norm*window[:,0]
    idx=hp.Alm.getidx(lmax,np.arange(2,lmax+1),2)
    beam[1,idx]=-norm[2:]*window[2:,1]/2
    beam[2,idx]=1j*beam[1,idx]
    pix=np.repeat(np.arange(hp.nside2npix(nside)),hits)
    theta,phi=hp.pix2ang(nside,pix)
    # Nonuniform angle coverage with a nonsingular normal matrix.
    psi=rng.uniform(-1,2.2,size=len(pix))
    eta=rng.uniform(-.2,.8,size=len(pix))
    with h5py.File(root/"fixture.h5","x") as f:
        f.attrs["nside"]=nside;f.attrs["lmax"]=lmax;f.attrs["hits"]=hits
        for key,value in dict(sky=sky.T,beam=beam.T,pix=pix,theta=theta,phi=phi,psi=psi,eta=eta,window=window).items():
            f[key]=value

def compare(root,sbm_source):
    sys.path.insert(0,str(sbm_source))
    from sbm import ScanFields,SignalFields
    with h5py.File(root/"fixture.h5") as f:
        nside,lmax,hits=(int(f.attrs[k]) for k in ("nside","lmax","hits"))
        sky,beam,window=f["sky"][:].T,f["beam"][:].T,f["window"][:]
        psi,eta=-f["psi"][:],f["eta"][:]
    npix=hp.nside2npix(nside)
    scan=ScanFields()
    scan.nside,scan.npix=nside,npix
    scan.hitmap=np.full(npix,hits)
    scan.spins_n,scan.spins_m=np.arange(7),np.arange(-8,9,2)
    scan.h=np.array([[np.mean(np.exp(-1j*(n*psi+h*eta)).reshape(npix,hits),axis=1)
        for n in scan.spins_n] for h in scan.spins_m]).transpose(2,0,1)
    scan.use_hwp=True
    alm=np.array([hp.almxfl(sky[i],window[:,i]) for i in range(3)])
    temp,q,u=hp.alm2map(alm,nside,lmax=lmax)
    pol=q+1j*u
    ls=np.arange(lmax+1)
    # Spin derivatives in the standard HEALPix convention. eth Y_lm =
    # sqrt(l(l+1)) _1Y_lm; the polarization analogues are spin 1 and 3.
    eth_temp=hp.alm2map_spin([hp.almxfl(alm[0],np.sqrt(ls*(ls+1))),np.zeros_like(alm[0])],nside,1,lmax=lmax)
    eth_temp=-(eth_temp[0]+1j*eth_temp[1])
    eth_pol=hp.alm2map_spin([hp.almxfl(a,np.sqrt(np.maximum(0,(ls-2)*(ls+3)))) for a in alm[1:]],nside,3,lmax=lmax)
    eth_pol=eth_pol[0]+1j*eth_pol[1]
    o_eth=hp.alm2map_spin([hp.almxfl(a,-np.sqrt(np.maximum(0,(ls+2)*(ls-1)))) for a in alm[1:]],nside,1,lmax=lmax)
    o_eth=o_eth[0]+1j*o_eth[1]
    def gpu(rho):
        with h5py.File(root/f"pointing_{rho}.h5") as f:
            return f["map"][0,0,:,:]
    nominal=gpu(0.0)
    zero=scan.map_make(SignalFields.abs_pointing_field(scan,3,0.,0.,temp,pol,eth_temp,eth_pol,o_eth))
    print("nominal",np.max(np.abs(nominal-zero)))
    np.testing.assert_allclose(nominal,zero,rtol=0,atol=2e-10)
    rows=[]
    for rho in (.004,.002,.001,.0005):
        # +dx points toward +theta, +dy toward +phi in Scanvolver at psi=0.
        # SBM uses the opposite crossing-angle sign; chi=-atan2(dy,dx).
        sbm=scan.map_make(SignalFields.abs_pointing_field(scan,3,rho,-.73,temp,pol,eth_temp,eth_pol,o_eth))
        a,b=gpu(rho)-nominal,sbm-zero
        residual=a-b
        row=dict(rho_rad=rho,signal_rms=float(np.sqrt(np.mean(a**2))),residual_rms=float(np.sqrt(np.mean(residual**2))),
                 max_abs=float(np.max(np.abs(residual))),relative_rms=float(np.linalg.norm(residual)/np.linalg.norm(a)))
        bb_a=hp.anafast(a,lmax=lmax)[2]
        bb_b=hp.anafast(b,lmax=lmax)[2]
        row["bb_relative_l2"]=float(np.linalg.norm(bb_a-bb_b)/np.linalg.norm(bb_b))
        rows.append(row);print(row,flush=True)
        np.savez_compressed(root/f"pointing_delta_{rho}.npz",scanvolver=a,sbm=b,
                           bb_scanvolver=bb_a,bb_sbm=bb_b)
    slopes=[np.log2(rows[i]["residual_rms"]/rows[i+1]["residual_rms"]) for i in range(len(rows)-1)]
    result=dict(nside=nside,lmax=lmax,nominal_max_abs=float(np.max(np.abs(nominal-zero))),rows=rows,residual_orders=slopes)
    (root/"pointing_comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    assert min(slopes)>1.8,slopes
    assert rows[-1]["relative_rms"]<.02,rows[-1]
    assert rows[-1]["bb_relative_l2"]<.01,rows[-1]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["prepare","compare"]);p.add_argument("root",type=Path)
    p.add_argument("--sbm-source",type=Path)
    args=p.parse_args()
    if args.mode=="prepare":prepare(args.root)
    else:compare(args.root,args.sbm_source)

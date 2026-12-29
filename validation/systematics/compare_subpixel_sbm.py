"""Compare a physical year of scanning with and without pixel-centre approximation."""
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

def prepare(root, source):
    lmax=40
    with h5py.File(source) as f:
        old=np.asarray(f["sky"][:].T)
    old_lmax=hp.Alm.getlmax(old.shape[1])
    sky=np.asarray(hp.resize_alm(old,old_lmax,old_lmax,lmax,lmax))
    window=hp.gauss_beam(np.deg2rad(5.),lmax=lmax,pol=True)
    norm=np.sqrt((2*np.arange(lmax+1)+1)/(4*np.pi))
    beam=np.zeros_like(sky)
    beam[0,:lmax+1]=norm*window[:,0]
    idx=hp.Alm.getidx(lmax,np.arange(2,lmax+1),2)
    beam[1,idx]=-norm[2:]*window[2:,1]/2
    beam[2,idx]=1j*beam[1,idx]
    with h5py.File(root/"fixture.h5","x") as f:
        f.attrs["lmax"]=lmax
        f["sky"]=sky.T;f["beam"]=beam.T;f["window"]=window
    inp=root/"inputs";inp.mkdir()
    with h5py.File(inp/"sky_alm.h5","x") as f:
        f["alm_teb"]=sky[None,:,:]
        f.attrs["coordinates"]="Ecliptic"
    with h5py.File(inp/"beam_alm.h5","x") as f:
        f["blm_teb"]=beam[None,:,:]

def make_scan(pix,psi,eta,nside):
    from sbm import ScanFields
    scan=ScanFields()
    scan.nside=nside;scan.npix=hp.nside2npix(nside)
    scan.spins_n=np.arange(7);scan.spins_m=np.arange(-8,9,2) if eta is not None else np.array([0])
    hits=np.bincount(pix,minlength=scan.npix)
    scan.hitmap=hits
    h=np.zeros((scan.npix,len(scan.spins_m),len(scan.spins_n)),complex)
    zn=np.exp(-1j*psi)
    for j,m in enumerate(scan.spins_m):
        phase=np.exp(-1j*m*eta) if eta is not None else np.ones_like(zn)
        for n in scan.spins_n:
            h[:,j,n]=(np.bincount(pix,phase.real,minlength=scan.npix)+1j*np.bincount(pix,phase.imag,minlength=scan.npix))/np.maximum(hits,1)
            phase=phase*zn
    scan.h=h
    return scan

def compare(root, source):
    sys.path.insert(0,str(source))
    from sbm import SignalFields
    with h5py.File(root/"fixture.h5") as f:
        lmax=int(f.attrs["lmax"]);sky=f["sky"][:].T;window=f["window"][:]
    with h5py.File(root/"scan.h5") as f:
        theta,phi,psi,eta=(f[k][:] for k in ("theta","phi","psi","eta"))
    psi=-psi  # SBM crossing-angle sign
    alm=np.array([hp.almxfl(sky[i],window[:,i]) for i in range(3)])
    l=np.arange(lmax+1)
    rho=np.deg2rad(1/60)
    rows=[]
    def compare_maps(a,b,valid,label):
        # Compare Q/U systematic difference maps on the common valid sky.
        am=a[1:,valid];bm=b[1:,valid]
        resid=am-bm
        qu_rms=float(np.sqrt(np.mean(am**2)));base_rms=float(np.sqrt(np.mean(bm**2)))
        residual_rms=float(np.sqrt(np.mean(resid**2)))
        aa=np.zeros_like(a);bb=np.zeros_like(b)
        aa[1:,valid]=am;bb[1:,valid]=bm
        cl_a=hp.anafast(aa,lmax=lmax)[2];cl_b=hp.anafast(bb,lmax=lmax)[2]
        weights=2*np.arange(len(cl_a))+1
        power_a=float(np.sum(weights[2:]*cl_a[2:]))
        power_b=float(np.sum(weights[2:]*cl_b[2:]))
        result=dict(label=label,valid_pixels=int(valid.sum()),qu_rms=qu_rms,reference_qu_rms=base_rms,
                     residual_qu_rms=residual_rms,relative_qu_rms=residual_rms/base_rms,
                     bb_rel_l2=float(np.linalg.norm(cl_a[2:]-cl_b[2:])/np.linalg.norm(cl_b[2:])),
                     bb_total_ratio=power_a/power_b)
        print(json.dumps(result),flush=True)
        np.savez_compressed(dir/(label+".npz"),scanvolver=aa,sbm=bb,valid=valid,bb_scanvolver=cl_a,bb_sbm=cl_b)
        return result
    for nside in (16,32):
        dir=root/f"nside{nside}"
        pix=hp.ang2pix(nside,theta,phi)
        ct,cp=hp.pix2ang(nside,pix)
        sep=np.arccos(np.clip(np.sin(theta)*np.sin(ct)*np.cos(phi-cp)+np.cos(theta)*np.cos(ct),-1,1))
        scan=make_scan(pix,psi,eta,nside)
        temp,q,u=hp.alm2map(alm,nside,lmax=lmax);pol=q+1j*u
        eth_t=hp.alm2map_spin([hp.almxfl(alm[0],np.sqrt(l*(l+1))),np.zeros_like(alm[0])],nside,1,lmax=lmax)
        eth_t=-(eth_t[0]+1j*eth_t[1])
        eth_p=hp.alm2map_spin([hp.almxfl(a,np.sqrt(np.maximum(0,(l-2)*(l+3)))) for a in alm[1:]],nside,3,lmax=lmax)
        eth_p=eth_p[0]+1j*eth_p[1]
        o_eth=hp.alm2map_spin([hp.almxfl(a,-np.sqrt(np.maximum(0,(l+2)*(l-1)))) for a in alm[1:]],nside,1,lmax=lmax)
        o_eth=o_eth[0]+1j*o_eth[1]
        def sv(tag,center=False):
            p=dir/(tag+".h5") if center else dir/tag/"maps.h5"
            with h5py.File(p) as f:
                if not center:
                    np.testing.assert_array_equal(f["hits"][0,:],np.bincount(pix,minlength=hp.nside2npix(nside)))
                return f["map"][0,0,:,:] if center else f["map"][0,:,:]
        a0,a1=sv("actual_nominal"),sv("actual_pointing")
        c0,c1=sv("center_nominal",True),sv("center_pointing",True)
        valid=np.isfinite(a0).all(axis=0)&np.isfinite(a1).all(axis=0)&np.isfinite(c0).all(axis=0)&np.isfinite(c1).all(axis=0)
        assert np.any(valid)
        scan.hitmap=np.where(valid,scan.hitmap,0)
        s0=scan.map_make(SignalFields.abs_pointing_field(scan,3,0.,0.,temp,pol,eth_t,eth_p,o_eth))
        s1=scan.map_make(SignalFields.abs_pointing_field(scan,3,rho,-.73,temp,pol,eth_t,eth_p,o_eth))
        # Centre nominal map has no approximation beyond harmonic numerical error.
        np.testing.assert_allclose(c0[:,valid],s0[:,valid],rtol=0,atol=1e-7)
        nominal_rms=float(np.sqrt(np.mean((a0[1:,valid]-s0[1:,valid])**2)))
        row=dict(nside=nside,total_pixels=hp.nside2npix(nside),samples=len(pix),
            pixel_offset_rms_arcmin=float(np.rad2deg(np.sqrt(np.mean(sep**2)))*60),
            nominal_qu_difference_rms=nominal_rms)
        row["pointing_center_vs_sbm"]=compare_maps(c1-c0,s1-s0,valid,"pointing_center_vs_sbm")
        row["pointing_actual_vs_sbm"]=compare_maps(a1-a0,s1-s0,valid,"pointing_actual_vs_sbm")
        row["pointing_actual_vs_center"]=compare_maps(a1-a0,c1-c0,valid,"pointing_actual_vs_center")
        g0,g1=sv("gain_nominal"),sv("gain_differential")
        gv=np.isfinite(g0).all(axis=0)&np.isfinite(g1).all(axis=0)
        gs=make_scan(pix,psi,None,nside);gs.hitmap=np.where(gv,gs.hitmap,0);gs.xlink_threshold=1.
        b0=gs.map_make(SignalFields.diff_gain_field(gs,2,0.,0.,temp,pol))
        b1=gs.map_make(SignalFields.diff_gain_field(gs,2,.001,-.001,temp,pol))
        # The physical pair difference on pixel centres has gain leakage
        # (g_plus-g_minus)*T/2. Solve its real nominal Q/U normal equations
        # independently to verify SBM on this nonconstant CMB sky.
        c=np.cos(-2*psi);d=np.sin(-2*psi)
        def bins(x):
            return np.bincount(pix,x,minlength=gs.npix)
        normal=np.stack((bins(c*c),bins(c*d),bins(c*d),bins(d*d)),axis=-1).reshape(-1,2,2)
        rhs=np.column_stack((bins(.001*temp[pix]*c),bins(.001*temp[pix]*d)))
        direct=np.linalg.solve(normal[gv],rhs[gv,:,None])[:,:,0].T
        row["gain_center_oracle_max_abs"]=float(np.max(np.abs(direct-(b1-b0)[1:,gv])))
        np.testing.assert_allclose(direct,(b1-b0)[1:,gv],rtol=0,atol=1e-10)
        row["gain_actual_vs_sbm"]=compare_maps(g1-g0,b1-b0,gv,"gain_actual_vs_sbm")
        rows.append(row);print(json.dumps(row),flush=True)
    result=dict(lmax=lmax,fwhm_deg=5.,pointing_arcmin=1.,gain_difference=.002,sky="same band-limited Planck CMB T/E/B as previous SBM comparison",rows=rows)
    (root/"subpixel_comparison.json").write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["prepare","compare"]);p.add_argument("root",type=Path);p.add_argument("source",type=Path)
    a=p.parse_args()
    (prepare if a.mode=="prepare" else compare)(a.root,a.source)

"""Statistical comparison of actual jitter TOD and random-pointing SBM.

The 2x2 and 3x3 systems fit the same perturbation. A joint SBM draw is
obtained from the public 3x3 covariance and projected onto the 2x2 fit;
the latter covariance is checked against the public 2x2 covariance.
"""
import argparse
import functools
import json
import os
from pathlib import Path
import sys
os.environ.setdefault("OMP_NUM_THREADS","8")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import h5py
import healpy as hp
import numpy as np
from i2p_estimators import condition_mask,solve


def power(qu,valid,lmax):
    e,b=hp.map2alm_spin(np.where(valid,qu,0.),2,lmax=lmax)
    return np.array([hp.alm2cl(e),hp.alm2cl(b),hp.alm2cl(e,b)])


def cross_stats(a,b,valid):
    a,b=a[:,valid],b[:,valid]
    norm=np.linalg.norm(a)*np.linalg.norm(b)
    return dict(correlation=float(np.sum(a*b)/norm),
        relative_rms=float(np.linalg.norm(a-b)/np.linalg.norm(a)),
        rms_actual=float(np.sqrt(np.mean(a*a))),rms_reference=float(np.sqrt(np.mean(b*b))))


def predict(args,lmax,sbm,sy,real_transform,hmaps):
    fixture=args.root/f"lmax{lmax}"
    with h5py.File(fixture/"fixture.h5") as f:
        sky=f["sky"][:].T;window=f["window"][:]
    alm=np.ascontiguousarray([hp.almxfl(sky[i],window[:,i]) for i in range(3)])
    hits=hmaps.hits;npix=hmaps.npix
    h2=hmaps.h(2,4);h4=hmaps.h(4,8)
    valid=(hits>0)&condition_mask(h2,h4)
    index=np.flatnonzero(valid)
    mc,ms=h2.real,h2.imag
    a=(1+h4.real)/2;b=h4.imag/2;c=(1-h4.real)/2;det=a*c-b*b
    project=np.zeros((len(index),2,3))
    project[:,0,0]=((c*mc-b*ms)/det)[valid]
    project[:,1,0]=((a*ms-b*mc)/det)[valid]
    project[:,0,1]=1;project[:,1,2]=1
    basis3=sbm.Basis.iqu(hwp=True);basis2=sbm.Basis.qu(hwp=True)
    t3=real_transform(basis3);t2=real_transform(basis2)
    def real_cov(cov,t):
        i=np.linalg.inv(t)
        cov=np.einsum("ij,pjk,lk->pil",i,cov[index],i.conj()).real
        return .5*(cov+cov.swapaxes(1,2))
    labels=("temperature_only","common_pair_polarization","single_full")
    with h5py.File(fixture/"sbm_predictions.h5","x") as f:
        f["valid"]=valid
        for case_index,name in enumerate(labels):
            print("SBM covariance",lmax,name,flush=True)
            sub=alm.copy()
            if case_index==0:sub[1:]=0
            if case_index==1:sub[0]=0
            sky=sbm.Sky.from_alm(sub,hmaps.nside)
            model=functools.partial(sy.abs_pointing,sky)
            sigma=np.deg2rad(args.sigma_arcsec/3600)
            cov3=real_cov(sbm.pointing_jitter_covariance(hmaps,basis3,model,sigma,valid),t3)
            cov2=real_cov(sbm.pointing_jitter_covariance(hmaps,basis2,model,sigma,valid),t2)
            projected=project@cov3@project.swapaxes(1,2)
            cov_err=float(np.max(np.abs(projected-cov2))/np.max(np.abs(cov2)))
            assert cov_err<1e-9,cov_err
            val,vec=np.linalg.eigh(cov3);assert np.min(val)>=-1e-10*np.max(val)
            root=vec*np.sqrt(np.maximum(val,0))[:,None,:]
            group=f.create_group(name);omega=4*np.pi/npix
            for dim,cov in ((2,cov2),(3,cov3[:,1:,1:])):
                part=group.create_group(str(dim))
                part.attrs["white_ee_bb"]=float(omega*np.sum(cov[:,0,0]+cov[:,1,1])/(2*npix))
                part.attrs["covariance_2x2_projection_relative"]=cov_err
                var=np.zeros((2,npix));var[:,index]=np.array([cov[:,0,0],cov[:,1,1]])
                part["variance_qu"]=var
            sbm_seed=1000+case_index
            rng=np.random.default_rng(sbm_seed)
            direct=sbm.pointing_jitter_maps(hmaps,basis3,model,sigma,
                                           np.random.default_rng(sbm_seed),valid).iqu
            spectra={2:[],3:[]}
            for seed in range(args.draws):
                r=np.einsum("pij,pj->pi",root,rng.standard_normal((len(index),3)))
                if seed==0:
                    np.testing.assert_allclose(r.T,direct[:,valid],atol=1e-10,rtol=1e-10)
                q3=r[:,1:];q2=np.einsum("pij,pj->pi",project,r)
                for dim,q in ((2,q2),(3,q3)):
                    qu=np.zeros((2,npix));qu[:,index]=q.T
                    if seed==0:group[str(dim)]["map"]=qu
                    spectra[dim].append(power(qu,valid,args.cl_lmax))
            for dim in (2,3):
                part=group[str(dim)]
                part["spectra"]=spectra[dim]
                analytic=part.attrs["white_ee_bb"]
                print(lmax,name,dim,"white BB",analytic,
                      "covariance difference",cov_err,"draws",args.draws,flush=True)
            del cov3,cov2,projected,root,val,vec,direct,sky,model
    print("SBM predictions complete",lmax,flush=True)


def analyze(args,lmax,sbm,sy,real_transform,hmaps):
    fixture=args.root/f"lmax{lmax}"
    hits=hmaps.hits;nside=hmaps.nside;npix=hmaps.npix
    h2=hmaps.h(2,4);h4=hmaps.h(4,8)
    valid=(hits>0)&condition_mask(h2,h4)
    cl_lmax=args.cl_lmax
    ell=np.arange(cl_lmax+1);weight=2*ell+1
    bands=((2,30),(31,100),(101,200),(2,200),(201,600),(601,cl_lmax),(2,cl_lmax))
    labels=("temperature_only","common_pair_polarization","single_full")
    with h5py.File(fixture/"fixture.h5") as metadata:
        beam_fwhm=float(metadata.attrs["beam_fwhm_deg"])
    results=dict(nside=nside,sky_lmax=lmax,spectrum_lmax=cl_lmax,
                 beam_fwhm_deg=beam_fwhm,valid_pixels=int(valid.sum()),
                 sigma_arcsec_per_axis=args.sigma_arcsec,sbm_draws=args.draws,modes={})
    spectra={}
    with h5py.File(fixture/"tod_rhs.h5") as tod,h5py.File(fixture/"sbm_predictions.h5") as pred, \
            h5py.File(fixture/"comparison_maps.h5","x") as f:
        np.testing.assert_array_equal(tod["hits"][:],hits)
        np.testing.assert_array_equal(pred["valid"][:],valid)
        moment=tod["moments"][:]/hits
        cross_error=[float(np.max(np.abs(moment[0]+1j*moment[1]-h2))),
                     float(np.max(np.abs(moment[2]+1j*moment[3]-h4)))]
        assert max(cross_error)<2e-8,cross_error
        results["independent_hmap_errors"]=cross_error
        hden=np.maximum(hits,1)
        results["scanvolver_seeds"]=tod["seeds"][:].tolist()
        f["valid"]=valid;f["hits"]=hits
        for case_index,name in enumerate(labels):
            print("Compare",lmax,name,flush=True)
            actual_maps={2:[],3:[]};center_maps={2:[],3:[]};even={}
            predicted=pred[name]
            case_group=f.create_group(name)
            for kind,container in (("actual",actual_maps),("linear_center",center_maps)):
                for seed in range(tod[kind].shape[0]):
                    raw=tod[kind][seed]
                    rhs=(raw[case_index] if case_index<2 else raw.sum(0))/hden
                    for dim in (2,3):
                        container[dim].append(solve(rhs,h2,h4,dim,valid))
            if "even" in tod:
                raw=tod["even"][:]
                rhs=(raw[case_index] if case_index<2 else raw.sum(0))/hden
                for dim in (2,3):even[dim]=solve(rhs,h2,h4,dim,valid)
            for dim in (2,3):
                group=case_group.create_group(str(dim))
                group["actual"]=actual_maps[dim][0]
                group["center_same_seed"]=center_maps[dim][0]
                sbm_map=predicted[str(dim)]["map"][:]
                group["sbm_independent"]=sbm_map
                if dim in even:group["even"]=even[dim]
                series={}
                for kind,container in (("actual",actual_maps),("linear_center",center_maps)):
                    series[kind]=np.array([power(m,valid,cl_lmax) for m in container[dim]])
                    spectra[f"{name}_{dim}_{kind}"]=series[kind]
                series["sbm"]=predicted[str(dim)]["spectra"][:]
                spectra[f"{name}_{dim}_sbm"]=series["sbm"]
                if dim in even:
                    spectra[f"{name}_{dim}_even"]=power(even[dim],valid,cl_lmax)[None,:]
                white=float(predicted[str(dim)].attrs["white_ee_bb"])
                cov_err=float(predicted[str(dim)].attrs["covariance_2x2_projection_relative"])
                row=dict(white_ee_bb=white,covariance_2x2_projection_relative=cov_err,
                    representative_actual_vs_independent_sbm=cross_stats(actual_maps[dim][0],sbm_map,valid),
                    representative_actual_vs_same_seed_center=cross_stats(actual_maps[dim][0],center_maps[dim][0],valid),
                    bands={})
                for lo,hi in bands:
                    if hi>cl_lmax or lo>hi:continue
                    sl=slice(lo,hi+1);w=weight[sl]
                    # weighted mean of C_l over the band instead of D_l;
                    # both EE and BB are stored separately.
                    per={k:np.sum(v[:,:2,sl]*w,axis=-1)/w.sum() for k,v in series.items()}
                    stats={k:dict(mean=v.mean(axis=0).tolist(),std=v.std(axis=0,ddof=1).tolist()
                        if len(v)>1 else [None,None]) for k,v in per.items()}
                    bb_ratio=float(per["actual"][:,1].mean()/per["sbm"][:,1].mean())
                    ratio_center=float(per["actual"][:,1].mean()/per["linear_center"][:,1].mean())
                    item=dict(stats=stats,bb_actual_over_sbm=bb_ratio,bb_actual_over_center=ratio_center,
                        bb_actual_over_analytic=float(per["actual"][:,1].mean()/white),
                        bb_sbm_over_analytic=float(per["sbm"][:,1].mean()/white))
                    if dim in even:
                        item["bb_even_over_actual"]=float(np.dot(w,spectra[f"{name}_{dim}_even"][0,1,sl])/
                            w.sum()/per["actual"][:,1].mean())
                        item["ee_even_over_actual"]=float(np.dot(w,spectra[f"{name}_{dim}_even"][0,0,sl])/
                            w.sum()/per["actual"][:,0].mean())
                    row["bands"][f"{lo}-{hi}"]=item
                results["modes"][f"{name}_{dim}"]=row
                print(lmax,name,dim,"BB ratio 2-200",row["bands"]["2-200"]["bb_actual_over_sbm"],
                    "BB ratio full",row["bands"][f"2-{cl_lmax}"]["bb_actual_over_sbm"],
                    "map corr",row["representative_actual_vs_independent_sbm"]["correlation"],flush=True)
            del actual_maps,center_maps,even
    np.savez_compressed(fixture/"spectra.npz",**spectra)
    (fixture/"comparison.json").write_text(json.dumps(results,indent=2)+"\n")


def main(args):
    sys.path.insert(0,str(args.sbm_source))
    import sbm
    from sbm import systematics as sy
    from sbm.map_making import _real_transform
    with h5py.File(args.root/"hmaps.h5") as f:
        hits=f["hits"][:]
        pairs=[tuple(int(v) for v in row) for row in f["pairs"][:]]
        denom=np.maximum(hits,1)
        maps={k:(f["real"][i,:]+1j*f["imag"][i,:])/denom for i,k in enumerate(pairs)}
    hmaps=sbm.HMaps(maps,hits)
    del maps
    for lmax in args.lmax:
        if args.stage in ("predict","both"):
            predict(args,lmax,sbm,sy,_real_transform,hmaps)
        if args.stage in ("compare","both"):
            analyze(args,lmax,sbm,sy,_real_transform,hmaps)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path);parser.add_argument("sbm_source",type=Path)
    parser.add_argument("--sigma-arcsec",type=float,default=10.)
    parser.add_argument("--draws",type=int,default=8)
    parser.add_argument("--cl-lmax",type=int,default=1200)
    parser.add_argument("--lmax",type=int,nargs="+",default=[1200,40])
    parser.add_argument("--stage",choices=("predict","compare","both"),default="both")
    main(parser.parse_args())

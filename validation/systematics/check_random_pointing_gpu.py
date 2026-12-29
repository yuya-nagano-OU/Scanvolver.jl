"""Verify Scanvolver's 3x3 maps and 2x2 fits formed from its stored RHS."""
import argparse
import json
from pathlib import Path
import h5py
import healpy as hp
import numpy as np
from i2p_estimators import condition_mask,solve


def pixels(f,npix):
    mask=np.zeros(npix,bool)
    for row in f["pixel_blocks"][:].T[f["block_completed"][:]==1]:
        mask[row[2]-1:row[3]]=True
    return mask


def main(folder):
    with h5py.File(folder/"gpu_jitter/maps.h5") as pert, h5py.File(folder/"gpu_nominal/maps.h5") as nom, \
            h5py.File(folder/"tod_rhs.h5") as ref:
        hits=ref["hits"][:];npix=len(hits)
        mask=pixels(pert,npix)&pixels(nom,npix)
        for f in (nom,pert):
            np.testing.assert_array_equal(f["hits"][0,:][mask],hits[mask])
        h2=pert["h2"][:];h4=pert["h4"][:]
        expected=ref["moments"][:]/np.maximum(hits,1)
        np.testing.assert_allclose(h2[mask],(expected[0]+1j*expected[1])[mask],atol=2e-8,rtol=0)
        np.testing.assert_allclose(h4[mask],(expected[2]+1j*expected[3])[mask],atol=2e-8,rtol=0)
        valid=np.zeros(npix,bool)
        valid[mask]=(hits[mask]>0)&condition_mask(h2[mask],h4[mask])
        w=np.maximum(pert["weight_sum"][:],1)
        delta=pert["weighted_rhs"][:]-nom["weighted_rhs"][:]
        delta_maps=pert["map"][:,1:,:]-nom["map"][:,1:,:]
        cpu=ref["actual"][0]/np.maximum(hits,1)
        results=dict(committed_pixels=int(mask.sum()),valid_pixels=int(valid.sum()),modes={})
        spectra={}
        for case,name in enumerate(("temperature_only","common_pair_polarization","single_full")):
            rhs=delta[case] if case<2 else delta.sum(0)
            rhs=np.array([rhs[0].real,rhs[1].real,rhs[1].imag])/w
            reference=cpu[case] if case<2 else cpu.sum(0)
            for dim in (2,3):
                gpu=solve(rhs,h2,h4,dim,valid)
                expected_map=solve(reference,h2,h4,dim,valid)
                relative=float(np.linalg.norm((gpu-expected_map)[:,valid])/np.linalg.norm(expected_map[:,valid]))
                row=dict(relative_qu_rms=relative,maximum_abs=float(np.max(np.abs((gpu-expected_map)[:,valid]))))
                if dim==3:
                    native=delta_maps[case] if case<2 else delta_maps.sum(0)
                    row["native_map_vs_rhs_relative"]=float(np.linalg.norm((native-gpu)[:,valid])/np.linalg.norm(gpu[:,valid]))
                    assert row["native_map_vs_rhs_relative"]<1e-8,row
                assert relative<2e-6,(name,dim,row)
                results["modes"][f"{name}_{dim}"]=row
                if mask.all():
                    e,b=hp.map2alm_spin(gpu,2,lmax=1200)
                    spectra[f"{name}_{dim}"]=np.array([hp.alm2cl(e),hp.alm2cl(b),hp.alm2cl(e,b)])
        pair_n=folder/"gpu_pair_nominal/maps.h5"
        pair_p=folder/"gpu_pair_jitter/maps.h5"
        if pair_n.exists() and pair_p.exists():
            with h5py.File(pair_p) as pp,h5py.File(pair_n) as pn:
                pv=valid&pixels(pp,npix)&pixels(pn,npix)
                for ff in (pp,pn):
                    np.testing.assert_array_equal(ff["hits"][0,:][pv],hits[pv])
                pair_map=pp["map"][:,1:,:]-pn["map"][:,1:,:]
                leakage=float(np.max(np.abs(pair_map[0][:,pv])))
                pfit=solve(cpu[1],h2,h4,2,pv)
                relative=float(np.linalg.norm((pair_map[1]-pfit)[:,pv])/np.linalg.norm(pfit[:,pv]))
                assert leakage<1e-10,leakage
                assert relative<2e-6,relative
                results["physical_common_pair"]=dict(valid_pixels=int(pv.sum()),
                    temperature_only_max_abs_qu=leakage,
                    polarization_only_relative_qu_rms=relative)
        (folder/"gpu_comparison.json").write_text(json.dumps(results,indent=2)+"\n")
        if spectra:np.savez_compressed(folder/"gpu_spectra.npz",**spectra)
        print(json.dumps(results,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("folder",type=Path)
    main(p.parse_args().folder)

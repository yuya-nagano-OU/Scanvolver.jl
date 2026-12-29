"""Validate full/partial on-the-fly GPU angle maps against independent TOD."""
import argparse
import json
from pathlib import Path
import h5py
import numpy as np

def main(gpu,oracle,mode):
    with h5py.File(gpu/"maps.h5") as f,h5py.File(oracle/"maps.h5") as ref:
        blocks=f["pixel_blocks"][:].T;done=f["block_completed"][:]==1
        pixels=np.concatenate([np.arange(row[2]-1,row[3]) for row in blocks[done]])
        np.testing.assert_array_equal(f["hits"][0,:][pixels],ref["hits"][:][pixels])
        actual=f["map"][0,1:,:][:,pixels]
        expected=ref[mode]["actual"][:][:,pixels]
        sbm=ref[mode]["sbm"][:][:,pixels]
        valid=ref[mode]["valid"][:][pixels]
        np.testing.assert_array_equal(np.isfinite(actual).all(axis=0),valid)
        error=actual[:,valid]-expected[:,valid]
        rel=float(np.linalg.norm(error)/np.linalg.norm(expected[:,valid]))
        result=dict(mode=mode,committed_pixels=len(pixels),valid_pixels=int(valid.sum()),
            maximum_abs_error=float(np.max(np.abs(error))),relative_qu_rms=rel,
            actual_vs_sbm_relative_qu_rms=float(np.linalg.norm(actual[:,valid]-sbm[:,valid])/
                np.linalg.norm(sbm[:,valid])))
        assert rel<1e-6,result
        print(json.dumps(result,indent=2),flush=True)
        (gpu/"independent_check.json").write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("gpu",type=Path)
    p.add_argument("oracle",type=Path);p.add_argument("mode",choices=("hwp","qpair"))
    a=p.parse_args();main(a.gpu,a.oracle,a.mode)

using Scanvolver, CUDA, HDF5
root=abspath(only(ARGS))
CUDA.device!(0);CUDA.allowscalar(false)
h5open(joinpath(root,"fixture.h5"),"r") do f
    nside=Int(read(HDF5.attributes(f)["nside"]));lmax=Int(read(HDF5.attributes(f)["lmax"]))
    phi,theta,psi,eta=(read(f[k]) for k in ("phi","theta","psi","eta"))
    sky_raw,beam_raw=read(f["sky"]),read(f["beam"])
    cp=ConvolutionParams(nside_output=nside,lmax=lmax,lstop=lmax,bnmax=2,κ=lmax+2,
        HWP=true,HWP_rpm=0.0)
    sky=prepare_alm(cp,sky_raw);beam=prepare_hwp_blm(cp,beam_raw;lowell_hwp=:full_sum)
    buffer=build_ring_scan_buffer(cp,phi,theta,psi;hwp_angle=eta)
    for rho in (0.0,0.004,0.002,0.001,0.0005)
        path=joinpath(root,"pointing_"*string(rho)*".h5")
        # A fixed detector-frame displacement at an oblique angle.
        error=PointingError(dx=rho*cos(0.73),dy=rho*sin(0.73))
        convolve_to_hdf5(cp,buffer,sky,beam;pointing_error=error,output_path=path,
            beta_order=24,l_tile=4,rcond=1e-8,moment_method=:gemm)
        println(path);flush(stdout)
    end
end

using Test,TOML,HDF5
using Scanvolver
@test Base.get_extension(Scanvolver,:ScanvolverFalconsExt)===nothing
@test isempty(methods(convolve_pointing_to_hdf5))
using Falcons,CUDA
ext=Base.get_extension(Scanvolver,:ScanvolverFalconsExt)
@test ext!==nothing
@test ext.FalconsDeviceAdapter.gpu_extension()!==nothing
@test length(methods(convolve_pointing_to_hdf5))==1
cfg=TOML.parsefile(ARGS[1])
summary=convolve_pointing_to_hdf5(cfg,ARGS[2],ARGS[3];band_rings=16,coverage_block=32,sky_batch_size=1)
@test summary["complete"]
cp(ARGS[1],joinpath(ARGS[3],"config.toml"))
println("Public extension entry executed successfully")

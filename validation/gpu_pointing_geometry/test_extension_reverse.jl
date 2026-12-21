using Falcons,Test
using Scanvolver,CUDA
@test Base.get_extension(Scanvolver,:ScanvolverFalconsExt)!==nothing
@test Base.get_extension(Scanvolver,:ScanvolverFalconsExt).FalconsDeviceAdapter.gpu_extension()!==nothing
Base.get_extension(Scanvolver,:ScanvolverFalconsExt).FalconsDeviceAdapter.assert_pinned_environment()
println("Reverse package load order passed")

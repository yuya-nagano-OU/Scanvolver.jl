# Compatibility entry point for the validation scripts. Implementation lives
# in the optional Falcons package extension; do not duplicate kernels here.
using Scanvolver,Falcons
const FalconsDeviceAdapter = Base.get_extension(Scanvolver,:ScanvolverFalconsExt).FalconsDeviceAdapter

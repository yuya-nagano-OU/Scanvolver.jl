# Compatibility entry point for the validation scripts. Implementation lives
# in the optional Falcons package extension; do not duplicate kernels here.
using Scanvolver,Falcons
const GPUOnTheFly = Base.get_extension(Scanvolver,:ScanvolverFalconsExt).GPUOnTheFly
const GPUWorkPlanning = Base.get_extension(Scanvolver,:ScanvolverFalconsExt).GPUWorkPlanning
const StreamingSkyBank = Base.get_extension(Scanvolver,:ScanvolverFalconsExt).StreamingSkyBank

# Stream CPU Falcons pointings for an independent TOD reference.
# Binary stdout contains (theta,phi,psi) followed by HWP angle per chunk.
using Scanvolver, Falcons, CUDA, TOML
const OTF=Base.get_extension(Scanvolver,:ScanvolverFalconsExt).GPUOnTheFly
cfg=TOML.parsefile(ARGS[1])
det=only(cfg["detector"])
total=OTF.observation(cfg,det).n_samples
rate=Float64(cfg["scan"]["sampling_rate_hz"])
start=Float64(det["start_time_s"])
chunk=parse(Int,ARGS[2])
for first in 1:chunk:total
    n=min(chunk,total-first+1)
    local_det=deepcopy(det)
    local_det["start_time_s"]=start+(first-1)/rate
    local_det["duration_s"]=n/rate
    obs=OTF.observation(cfg,local_det)
    @assert obs.n_samples==n
    p,eta=get_pointings(obs;detector_idx=1,output_coordinate_system=Ecliptic)
    write(stdout,p);write(stdout,eta);flush(stdout)
end

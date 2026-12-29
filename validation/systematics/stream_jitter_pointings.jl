# Stream nominal CPU Falcon pointings and the actual Scanvolver Philox jitter
# laws. Each chunk contains angles, HWP phase, then (dx, dy) for each seed.
using Scanvolver, Falcons, CUDA, TOML
const SV=Scanvolver
const OTF=Base.get_extension(Scanvolver,:ScanvolverFalconsExt).GPUOnTheFly
cfg=TOML.parsefile(ARGS[1])
chunk=parse(Int,ARGS[2]);sigma=deg2rad(parse(Float64,ARGS[3])/3600)
seeds=parse.(Int,ARGS[4:end])
det=only(cfg["detector"])
total=OTF.observation(cfg,det).n_samples
rate=Float64(cfg["scan"]["sampling_rate_hz"]);start=Float64(det["start_time_s"])
models=[SV._pointing_error_model(Dict("sigma_x_rad"=>sigma,"sigma_y_rad"=>sigma,"seed"=>seed),
    det,cfg["scan"]) for seed in seeds]
for first_sample in 1:chunk:total
    n=min(chunk,total-first_sample+1)
    local_det=deepcopy(det)
    local_det["start_time_s"]=start+(first_sample-1)/rate
    local_det["duration_s"]=n/rate
    obs=OTF.observation(cfg,local_det)
    @assert obs.n_samples==n
    p,eta=get_pointings(obs;detector_idx=1,output_coordinate_system=Ecliptic)
    write(stdout,p);write(stdout,eta)
    offsets=Matrix{Float64}(undef,2,n)
    for model in models
        Threads.@threads for i in 1:n
            offsets[1,i],offsets[2,i]=SV._pointing_sample_offset(model,first_sample+i-1)
        end
        write(stdout,offsets)
    end
    flush(stdout)
end

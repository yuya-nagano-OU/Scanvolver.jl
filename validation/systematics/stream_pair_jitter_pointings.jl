# Stream nominal Falcons pointings of two physical, co-pointed detectors A and B
# (B = A with its focal-plane orientation rotated, i.e. an orthogonal analyzer)
# and the actual Scanvolver Philox jitter of each detector.
#
# Usage:
#   julia --project=notebook stream_pair_jitter_pointings.jl CONFIG CHUNK SIGMA_ARCSEC \
#       NAME_B DORIENT_B_DEG SEEDS_A SEEDS_B [FIRST_SAMPLE COUNT]
# SEEDS_A/SEEDS_B are comma separated. A is the single detector of CONFIG (its
# name and seed give the identical stream of the earlier single-detector runs).
# B has its own detector name, so its Philox key differs from A's even for the
# same seed (key = sha256(seed, rate, origin, name)).
#
# Per chunk, little-endian Float64: pA (3n: theta, phi, psi), eta (n),
# psiB (n), max |B boresight - A boresight| (1), then (dx, dy) for every A seed
# and every B seed (2n each), each in its own detector frame.
using Scanvolver, Falcons, CUDA, TOML, LinearAlgebra
const SV=Scanvolver
const OTF=Base.get_extension(Scanvolver,:ScanvolverFalconsExt).GPUOnTheFly
cfg=TOML.parsefile(ARGS[1])
chunk=parse(Int,ARGS[2]);sigma=deg2rad(parse(Float64,ARGS[3])/3600)
name_b=ARGS[4];dorient=parse(Float64,ARGS[5])
seeds_a=parse.(Int,split(ARGS[6],","));seeds_b=parse.(Int,split(ARGS[7],","))
det_a=only(cfg["detector"])
det_b=deepcopy(det_a);det_b["name"]=name_b
det_b["orientation_deg"]=Float64(det_a["orientation_deg"])+dorient
@assert det_b["name"]!=det_a["name"]
total=OTF.observation(cfg,det_a).n_samples
first=length(ARGS)>=8 ? parse(Int,ARGS[8]) : 1
count=length(ARGS)>=9 ? parse(Int,ARGS[9]) : total-first+1
@assert 1<=first && first+count-1<=total
rate=Float64(cfg["scan"]["sampling_rate_hz"]);start=Float64(det_a["start_time_s"])
model(seed,det)=SV._pointing_error_model(Dict("sigma_x_rad"=>sigma,"sigma_y_rad"=>sigma,"seed"=>seed),det,cfg["scan"])
models=[[model(s,det_a) for s in seeds_a];[model(s,det_b) for s in seeds_b]]
println(stderr,"A=",det_a["name"]," seeds ",seeds_a," B=",name_b," seeds ",seeds_b,
    " orientation ",det_a["orientation_deg"],"->",det_b["orientation_deg"]," samples ",first,"+",count)
unit(t,p)=(sin(t)*cos(p),sin(t)*sin(p),cos(t))
for s0 in first:chunk:first+count-1
    n=min(chunk,first+count-s0)
    pts=map((det_a,det_b)) do det
        local_det=deepcopy(det)
        local_det["start_time_s"]=start+(s0-1)/rate
        local_det["duration_s"]=n/rate
        obs=OTF.observation(cfg,local_det)
        @assert obs.n_samples==n
        get_pointings(obs;detector_idx=1,output_coordinate_system=Ecliptic)
    end
    (pa,eta),(pb,etab)=pts
    @assert etab==eta
    # Same raw layout as stream_jitter_pointings.jl; angles are rows of a 3xn
    # matrix or columns of an nx3 matrix.
    col=size(pa)==(n,3)
    @assert col || size(pa)==(3,n)
    ang(p,i,k)=col ? p[i,k] : p[k,i]
    dev=0.0
    for i in 1:n
        a=unit(ang(pa,i,1),ang(pa,i,2));b=unit(ang(pb,i,1),ang(pb,i,2))
        dev=max(dev,norm(a.-b))
    end
    write(stdout,col ? permutedims(pa) : pa);write(stdout,eta)
    write(stdout,[ang(pb,i,3) for i in 1:n]);write(stdout,[dev])
    offsets=Matrix{Float64}(undef,2,n)
    for m in models
        Threads.@threads for i in 1:n
            offsets[1,i],offsets[2,i]=SV._pointing_sample_offset(m,s0+i-1)
        end
        write(stdout,offsets)
    end
    flush(stdout)
end

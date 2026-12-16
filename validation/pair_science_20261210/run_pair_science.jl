# Runner for one matched-pair full-sky case (R4). Fixed manual plan identical to the
# single-detector nside128 campaign of 2026-12-06, so the cases are comparable.
using Scanvolver, Falcons, CUDA, TOML, LinearAlgebra

config, inputs, output = ARGS
ispath(output) && error("refusing existing output")
cfg = TOML.parsefile(config)
CUDA.device!(0); CUDA.allowscalar(false); BLAS.set_num_threads(1)
cfg["harmonics"]["nside"] == 128 || error("this runner is for the nside128 pair campaign")
cfg["sky"]["count"] == 19 || error("expected 19 skies")
haskey(cfg["convolution"], "detector_pair") || error("detector_pair must be explicit")
started = time()
plan = plan_pointing_convolution(cfg, inputs; device=0, device_budget_bytes=32<<30,
    max_pixels=2048, band_rings=16, l_tile=32, sky_batch_size=2,
    chunk_capacity=262144, coverage_block=128, workspace_limit=128<<20,
    plan_cache_budget=8<<20)
println("PLAN_READY ", plan.metadata)
flush(stdout)
summary = convolve_pointing_to_hdf5(cfg, inputs, output; plan.options...)
summary["wall_seconds_including_planning"] = time()-started
summary["gpu_name"] = CUDA.name(CUDA.device())
summary["config_path"] = abspath(config)
summary["source_commit"] = "a215b3702b19b848674119ff5de1649341b4b51a"
open(joinpath(output,"plan.toml"),"w") do io
    TOML.print(io,Dict("metadata"=>plan.metadata,
        "options"=>Dict(String(k)=>(v isa Symbol ? String(v) : v) for (k,v) in pairs(plan.options)));sorted=true)
end
open(io->TOML.print(io,summary;sorted=true),joinpath(output,"run_summary.toml"),"w")
summary["complete"] == true || error("run incomplete")
println("RUN_COMPLETE ", summary["wall_seconds_including_planning"])

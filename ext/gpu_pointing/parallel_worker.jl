using Scanvolver,Falcons,TOML
config,input_dir,output_dir,options_path=ARGS
cfg=TOML.parsefile(config);options=TOML.parsefile(options_path)
kwargs=Dict{Symbol,Any}()
for (key,value) in options
    kwargs[Symbol(key)]=key=="selection" ? Symbol(value) : key=="block_partition" ? Tuple(Int.(value)) : value
end
summary=convolve_pointing_to_hdf5(cfg,input_dir,output_dir;kwargs...)
println("GPU shard committed ",summary["completed_blocks"]," / ",summary["planned_blocks"]," blocks")

using Scanvolver,Falcons,CUDA,Test,TOML
const _PAIR_MEMORY_GPU=Base.get_extension(Scanvolver,:ScanvolverFalconsExt).GPUOnTheFly
length(ARGS)<=1 || error("usage: test_detector_pair_memory.jl [NEW_OUTPUT_DIR]")
const _PAIR_MEMORY_METRICS=Dict{String,Any}()
CUDA.device!(0);CUDA.allowscalar(false)

@testset "pair channel indexing and immediate device storage release" begin
    for T in (Float32,Float64)
        C=Complex{T}
        # CPU reference also checks untouched terms and the unselected channel.
        for phase in (1,-1,im,-im),channel in (1,2)
            initial=fill(C(.3+.1im),11,1,3,2)
            input=reshape(C[complex(sin(k),cos(.3k)) for k in 1:42],7,1,3,2)
            expected=copy(initial)
            expected[3:9,:,:,channel].+=C(.75phase).*input[:,:,:,channel]
            output,effective=CuArray(initial),CuArray(input)
            try
                _PAIR_MEMORY_GPU.add_pair_channel!(output,effective,3,.75,channel,phase)
                CUDA.synchronize()
                tolerance=T===Float32 ? 3e-7 : 3e-15
                @test Array(output) ≈ expected atol=tolerance rtol=tolerance
            finally
                CUDA.synchronize();foreach(CUDA.unsafe_free!,(output,effective))
            end
        end
        # Warmed kernels above avoid measuring compilation. Disable host GC
        # only in this short regression so GC cannot hide retained GPU views.
        nt,np,tiles=156,8192,4
        output=CUDA.zeros(C,nt*tiles,1,np,2)
        GC.gc(true);CUDA.synchronize();CUDA.reclaim()
        baseline=CUDA.used_memory();tile_bytes=nt*np*2*sizeof(C);peak=0;after=0
        prior_gc=GC.enable(false)
        try
            for tile in 1:tiles,channel in (1,2)
                effective=CUDA.ones(C,nt,1,np,2)
                try
                    _PAIR_MEMORY_GPU.add_pair_channel!(output,effective,(tile-1)*nt+1,
                                                       .75,channel,channel==1 ? 1 : -im)
                    CUDA.synchronize()
                    peak=max(peak,CUDA.used_memory()-baseline)
                finally
                    CUDA.unsafe_free!(effective)
                end
            end
            CUDA.synchronize();after=CUDA.used_memory()-baseline
        finally
            GC.enable(prior_gc);CUDA.unsafe_free!(output);GC.gc(true);CUDA.synchronize()
        end
        # An old contiguous view retains all eight tiles (>160/320 MiB).
        # Allow a small allocator margin, independent of the number of tiles.
        @test peak<=tile_bytes+(8<<20)
        @test after<=8<<20
        _PAIR_MEMORY_METRICS[string(T)]=Dict("tile_bytes"=>tile_bytes,
            "peak_extra_bytes"=>peak,"after_free_extra_bytes"=>after,"tiles"=>tiles)
    end
end
if !isempty(ARGS)
    dir=abspath(only(ARGS));ispath(dir) && error("refusing overwrite $dir");mkpath(dir)
    open(io->TOML.print(io,_PAIR_MEMORY_METRICS;sorted=true),joinpath(dir,"metrics.toml"),"w")
end

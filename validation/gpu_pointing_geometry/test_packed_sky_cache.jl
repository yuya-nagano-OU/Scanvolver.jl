using Scanvolver,Falcons,HDF5,TOML,Test,CUDA
const EXT=Base.get_extension(Scanvolver,:ScanvolverFalconsExt)
const Bank=EXT.StreamingSkyBank
config,inputs,reference,output=ARGS;mkpath(output)
function main(config,inputs,reference,output)
    cfg=TOML.parsefile(config)
    cp=ConvolutionParams(nside_output=32,lstart=0,lstop=64,lmax=64,numofsky=2,numofbeam=1,bnmax=4,κ=8)
    bank=Bank.H5SkyBank(joinpath(inputs,"sky_alm.h5"),64)
    @testset "bounded packed sky cache and unchanged coefficient packing" begin
        cache=Bank.PackedSkyCache(bank;budget=8<<20)
        a=Bank.get_sky!(cache,cp,1:2);b=Bank.get_sky!(cache,cp,3:4)
        @test Bank.get_sky!(cache,cp,1:2)===a
        @test cache.reads==2 && cache.hits==1
        @test cache.peak_bytes<=cache.budget
        @test size(a)==(129,3,2,65)
        prepared=Bank.load_sky_batch(bank,cp,1:2)
        gpu=upload_alm_gpu(prepared)
        try;@test Array(gpu.values)==a
        finally;CUDA.unsafe_free!(gpu.values);end
        tiny=Bank.PackedSkyCache(bank;budget=Base.summarysize(a))
        Bank.get_sky!(tiny,cp,1:2);Bank.get_sky!(tiny,cp,3:4);Bank.get_sky!(tiny,cp,1:2)
        @test tiny.reads==3 && length(tiny.values)==1
        @test_throws ArgumentError Bank.PackedSkyCache(bank;budget=-1)
        mp=automatic_scan_plan(ConvolutionParams(cp;numofsky=1);beta_order=8,precision=Float64)
        work=EXT.GPUWorkPlanning.plan_pixel_blocks(cp,mp;band_rings=1,max_pixels=73)
        indices=findall(x->x.first_ring==64 && x.last_ring==64,work.blocks)
        common=(;band_rings=1,max_pixels=73,block_indices=indices,sky_batch_size=1,coverage_block=32)
        yes=convolve_pointing_to_hdf5(cfg,inputs,joinpath(output,"cached");common...)
        no=convolve_pointing_to_hdf5(cfg,inputs,joinpath(output,"uncached");common...,sky_cache_budget=0)
        @test yes["sky_bank"]["batch_reads"]==5 && yes["sky_bank"]["cache_hits"]==5
        @test no["sky_bank"]["batch_reads"]==10 && no["sky_bank"]["peak_cached_object_bytes"]==0
        @test yes["counts"]["moment_states"]==no["counts"]["moment_states"]
        pixels=work.blocks[first(indices)].first_pixel:work.blocks[last(indices)].last_pixel
        x=read_pointing_hdf5(joinpath(output,"cached/maps.h5");pixels,require_complete=false)
        y=read_pointing_hdf5(joinpath(output,"uncached/maps.h5");pixels,require_complete=false)
        ref=h5read(joinpath(reference,"maps.h5"),"map")[pixels,:,:]
        @test isfinite.(x.map)==isfinite.(y.map)==isfinite.(ref)
        valid=isfinite.(ref);scale=maximum(abs.(ref[valid]))
        @test maximum(abs.(x.map[valid]-y.map[valid]))/scale<1e-12
        @test maximum(abs.(x.map[valid]-ref[valid]))/scale<1e-10
    end
end
main(config,inputs,reference,output)

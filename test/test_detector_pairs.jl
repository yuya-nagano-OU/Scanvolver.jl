# The golden beams were generated independently by LBS for four analyzer
# angles at one fixed ellipse angle. They catch an incorrect U sign or a
# rotation of the intensity beam along with its analyzer.
const _PAIR_LBS = include("data/detector_pair_lbs.jl")

function _pair_test_same(a::PreparedBlm, b::PreparedBlm; atol=0, rtol=0)
    return all(isapprox(x, y; atol, rtol)
               for l in a.lstart:a.lstop for (x,y) in zip(blm_slice(a,l), blm_slice(b,l)))
end
function _pair_test_same(a::PreparedHWPBlm, b::PreparedHWPBlm; kwargs...)
    return a.modes == b.modes && all(_pair_test_same(x,y; kwargs...)
                                    for (x,y) in zip(a.components,b.components))
end

@testset "matched detector pair preparation" begin
    source = _PAIR_LBS.Qp
    unchanged = copy(source)
    for mode in (:qpair, :upair)
        reference = mode === :qpair ? [_PAIR_LBS.Qp, _PAIR_LBS.Qm] : [_PAIR_LBS.Up, _PAIR_LBS.Um]
        actual = detector_pair_beams(source; detector_pair=mode)
        @test length(actual) == 2
        @test all(a ≈ b for (a,b) in zip(actual,reference))
        @test all(a[1,:] == source[1,:] for a in actual)
        @test actual[1][2:3,:] == -actual[2][2:3,:]
        spin = vcat(source[1:1,:], -(source[2:2,:] .+ im .* source[3:3,:]),
                    -(source[2:2,:] .- im .* source[3:3,:]))
        spin_pair = detector_pair_beams(spin; detector_pair=mode, input_basis=:spin)
        cp = ConvolutionParams(nside_output=2,lmax=6,lstop=6,bnmax=6)
        cp2 = ConvolutionParams(cp; numofbeam=2)
        for T in (Float32, Float64)
            pair = prepare_blm(cp,source;detector_pair=mode,precision=T)
            @test pair isa PreparedDetectorPair
            @test pair.mode == mode && pair.source_numofbeam == 1
            @test pair.beams.numofbeam == 2
            expected = prepare_blm(cp2,reference;precision=T)
            tolerance = T === Float32 ? 2e-7 : 2e-15
            @test _pair_test_same(pair.beams,expected;atol=tolerance,rtol=tolerance)
            @test _pair_test_same(pair.beams,prepare_blm(cp2,spin_pair;input_basis=:spin,precision=T);
                                  atol=tolerance,rtol=tolerance)
            hc = ConvolutionParams(cp;HWP=true,HWP_rpm=46)
            hc2 = ConvolutionParams(hc;numofbeam=2)
            nonideal = [1.0 .02 -.01 0; .03 .94 .04 0; -.02 .01 -.88 0; 0 0 0 -.9]
            fourier = (mueller_0f=nonideal,
                       mueller_2f=(amplitude=fill(.03,4,4),phase=fill(.2,4,4)),
                       mueller_4f=(amplitude=fill(.08,4,4),phase=fill(.7,4,4)))
            for response in ((;), (;mueller=nonideal), fourier), lowell in (:shifted,:full_sum)
                hpair = prepare_hwp_blm(hc,source;detector_pair=mode,precision=T,
                                        lowell_hwp=lowell,response...)
                expected = prepare_hwp_blm(hc2,reference;precision=T,lowell_hwp=lowell,response...)
                @test _pair_test_same(hpair.beams,expected;atol=tolerance,rtol=tolerance)
            end
        end
    end
    @test source == unchanged
    # Multiple independent beam families retain consecutive pair ordering.
    multi = detector_pair_beams([source,2source];detector_pair=:upair)
    @test multi[3] == 2multi[1] && multi[4] == 2multi[2]
    cp = ConvolutionParams(nside_output=2,lmax=6,lstop=6,bnmax=6)
    @test prepare_blm(cp,source) isa PreparedBlm
    @test prepare_blm(cp,source;detector_pair=:none) isa PreparedBlm
    @test_throws ArgumentError prepare_blm(cp,source;detector_pair=:pair)
    @test_throws ArgumentError detector_pair_beams(source;input_basis=:unknown)
    @test_throws ArgumentError detector_pair_beams(Matrix[])
    @test_throws ArgumentError detector_pair_beams(zeros(2,3))
    @test_throws ArgumentError prepare_blm(cp,[source,source];detector_pair=:qpair)
end

@testset "paired HDF5 maps share trajectory and retain polarization" begin
    if !CUDA.functional()
        @test_skip "CUDA is unavailable"
    else
        for T in (Float32,Float64), hwp in (false,true), mode in (:qpair,:upair)
            cp = ConvolutionParams(nside_output=2,lmax=6,lstop=6,bnmax=6,κ=2,
                                   numofsky=3,numofbeam=2,HWP=hwp,HWP_rpm=hwp ? 46 : nothing)
            nalm = 28
            input_i = zeros(ComplexF64,3,nalm)
            input_p = zeros(ComplexF64,3,nalm)
            # Monopole + non-axisymmetric temperature and both E/B.
            input_i[1,1] = 1
            input_i[1,9] = .2+.1im
            input_p[2,3] = .3
            input_p[3,10] = .1-.05im
            alm = prepare_alm(cp,[input_i,input_p,input_i+input_p];precision=T)
            source = [_PAIR_LBS.Qp, 1.3 .* _PAIR_LBS.Qp]
            cp2 = ConvolutionParams(cp;numofbeam=4)
            oracle = mode === :qpair ? [_PAIR_LBS.Qp,_PAIR_LBS.Qm] : [_PAIR_LBS.Up,_PAIR_LBS.Um]
            oracle = vcat(oracle,[1.3b for b in oracle])
            prepare = hwp ? prepare_hwp_blm : prepare_blm
            pair = prepare(cp,source;detector_pair=mode,precision=T)
            explicit = prepare(cp2,oracle;precision=T)
            geometry = ring_geometry(cp,3)
            phi = repeat(geometry.phi_pixels[1:2];inner=32)
            theta = fill(geometry.theta,64)
            psi = repeat([.17+2pi*k/32 for k in 0:31],2)
            eta = [.31+.73k for k in 0:63]
            buffer = hwp ? build_ring_scan_buffer(cp,phi,theta,psi;hwp_angle=eta) :
                           build_ring_scan_buffer(cp,phi,theta,psi)
            labels, offsets = mode === :qpair ? (("Qp","Qm"),(0.,pi/2)) :
                                                (("Up","Um"),(pi/4,3pi/4))
            records_pair, records_explicit = Any[], Any[]
            mktempdir() do dir
                path, ref = joinpath(dir,"pair.h5"), joinpath(dir,"explicit.h5")
                common = (;devices=[0],rings=[3],beta_order=4,l_tile=3,
                           map_precision=Float64,rcond=1e-10,reclaim_interval=0)
                convolve_to_hdf5(cp,buffer,alm,pair;output_path=path,beam_batch_size=1,
                    beam_ids=["beam-a","beam-b"],beam_metadata=Dict("frequency"=>[40.,90.]),
                    metadata=Dict("custom_number"=>7),progress_callback=r->push!(records_pair,r),common...)
                convolve_detector_groups_to_hdf5(cp2,buffer,alm,explicit;output_path=ref,
                    group_batch_size=1,detector_labels=labels,detector_offsets=offsets,
                    detector_weights=ones(2),progress_callback=r->push!(records_explicit,r),common...)
                actual, expected = read_group_ring_hdf5(path,3), read_group_ring_hdf5(ref,3)
                tolerance = T === Float32 ? 3e-6 : 3e-13
                @test size(actual) == (3,2,3,geometry.pixel_count)
                @test all(isfinite,actual[:,:,:,1:2])
                @test actual[:,:,:,1:2] ≈ expected[:,:,:,1:2] atol=tolerance rtol=tolerance
                @test maximum(abs,actual[1,:,2:3,1:2]) < tolerance # I-only cancels
                @test maximum(abs,actual[2,:,2:3,1:2]) > 1e-3     # P survives
                @test actual[3,:,:,1:2] ≈ actual[1,:,:,1:2]+actual[2,:,:,1:2] atol=tolerance rtol=tolerance
                @test only(records_pair).hit_count == 64
                @test only(records_pair).ringd_builds == 1
                @test only(records_pair).scan_moment_builds == (hwp ? 3 : 1)
                @test only(records_pair).scan_moment_builds == only(records_explicit).scan_moment_builds
                @test only(records_pair).sky_fft_builds == 3
                h5open(path,"r") do f
                    @test read(f["detector_labels"]) == collect(labels)
                    @test read(f["detector_group_ids"]) == ["beam-a","beam-b"]
                    @test read(f["input_beam_ids"]) == ["beam-a/$(labels[1])","beam-a/$(labels[2])",
                                                        "beam-b/$(labels[1])","beam-b/$(labels[2])"]
                    @test read(f["metadata/detector_pair"]) == String(mode)
                    @test read(f["metadata/custom_number"]) == 7
                end
                @test_throws ArgumentError convolve_to_hdf5(cp,buffer,alm,pair;
                    output_path=joinpath(dir,"invalid.h5"),beam_ids=["wrong"],common...)
                @test !ispath(joinpath(dir,"invalid.h5"))
            end
        end
    end
end

# Rodrigues rotation gives an independent reference for the detector-frame
# displacement. The direct Wigner sum and ordinary least squares then test
# both the physical signal and the nominal mapmaking convention.
@testset "Pointing error geometry and sample alignment" begin
    cp = ConvolutionParams(nside_output=4, lmax=4, lstop=4, HWP=true, HWP_rpm=0.0)
    g1, g2 = ring_geometry(cp, 7), ring_geometry(cp, 8)
    phi = [g1.phi_pixels[3], g2.phi_pixels[1], g1.phi_pixels[1], g1.phi_pixels[3]]
    theta = [g1.theta, g2.theta, g1.theta, g1.theta]
    psi = [0.2, 0.4, 0.6, 0.8]
    eta = [1.0, 1.1, 1.2, 1.3]
    dx = [0.03, 0.04, -0.02, 0.05]
    dy = -0.01
    err = PointingError(dx, dy)
    chunks = ((; phi=phi[r], theta=theta[r], psi=psi[r], hwp_angle=eta[r])
              for r in (1:2, 3:4))
    buffer, aligned = build_pointing_error_scan_buffer(cp, err, chunks; rings=7:7)
    @test buffer.processed_samples == 4
    @test buffer.stored_samples == 3
    @test ring_hit_count(buffer, 7) == 3
    @test aligned.error.dy == dy
    for i in eachindex(buffer.psi)
        original = findfirst(==(buffer.psi[i]), psi)
        @test aligned.error.dx[i] == dx[original]
        @test buffer.hwp_angle[i] == eta[original]
    end
    @test aligned isa AlignedPointingError
    @test Scanvolver._pointing_error_for_buffer(aligned,buffer)===aligned.error
    @test_throws ArgumentError make_ring_angles(cp,g1,buffer;pointing_error=PointingError(zeros(3),0.0))
    other=build_ring_scan_buffer(cp,phi,theta,psi;rings=7:7,hwp_angle=eta)
    @test_throws ArgumentError make_ring_angles(cp,g1,other;pointing_error=aligned)
    @test Scanvolver._pointing_error_for_buffer(align_pointing_error(buffer,aligned.error),buffer)===aligned.error
    @test_throws DimensionMismatch PointingError([0.0], [0.0, 0.0])
    @test_throws ArgumentError PointingError(NaN, 0.0)
    @test_throws ArgumentError PointingError(4.0, 0.0)
    @test_throws DimensionMismatch build_pointing_error_scan_buffer(
        cp, PointingError([0.02], 0.0), phi, theta, psi; hwp_angle=eta,
    )

    pix = g1.first_pixel + 2
    angle = Angles(cp; pix, φ=phi[[1,4]], θ=theta[[1,4]], ψ=psi[[1,4]], hwp_angle=eta[[1,4]])
    α, β, γ = copy(angle.α), copy(angle.β), copy(angle.γ)
    Scanvolver._apply_pointing_error!(angle, PointingError(), 1:2)
    @test (angle.α, angle.β, angle.γ) == (α, β, γ)
    @test pointing_error_beta_max(cp, PointingError(); precision=Float64) ==
        automatic_beta_max(cp.nside_output; precision=Float64)
    sampled_error = PointingError(dx[[1,4]], dy)
    Scanvolver._apply_pointing_error!(angle, sampled_error, 1:2)
    @test angle.ψ == psi[[1,4]]
    @test angle.η == eta[[1,4]]
    center = Scanvolver.Rzyz(angle.φ_pix, angle.θ_pix, 0.0)
    for (i, j) in enumerate((1,4))
        actual = center * Scanvolver.Rzyz(angle.α[i], angle.β[i], angle.γ[i])
        reference = Scanvolver.Rzyz(phi[j], theta[j], psi[j]) *
            pointing_test_rotation(dx[j], dy)
        @test actual ≈ reference atol=2e-14
    end
    @test maximum(angle.β) <= pointing_error_beta_max(cp, sampled_error; precision=Float64)
    fixed = PointingError(0.03, dy)
    angle = Angles(cp; pix, φ=phi[[1,4]], θ=theta[[1,4]], ψ=psi[[1,4]], hwp_angle=eta[[1,4]])
    Scanvolver._apply_pointing_error!(angle, fixed, 1:2)
    for (i, j) in enumerate((1,4))
        actual = center * Scanvolver.Rzyz(angle.α[i], angle.β[i], angle.γ[i])
        reference = Scanvolver.Rzyz(phi[j], theta[j], psi[j]) *
            pointing_test_rotation(fixed.dx, fixed.dy)
        @test actual ≈ reference atol=2e-14
    end
end

@testset "Pointing error maps against direct Wigner sums" begin
    if !CUDA.functional()
        @test_skip CUDA.functional()
    else
        for hwp in (false, true)
            cp = ConvolutionParams(nside_output=4, lmax=4, lstop=4, bnmax=4, κ=8,
                numofbeam=2, HWP=hwp, HWP_rpm=hwp ? 0.0 : nothing)
            scan = hwp_test_scan(cp)
            rawsky = hwp_test_coefficients(4, 0.9)
            rawbeams = [hwp_test_coefficients(4, seed) for seed in (0.2, 0.7)]
            sky = prepare_alm(cp, rawsky)
            beams = hwp ? prepare_hwp_blm(cp, rawbeams; hwp_test_fourier_table(0.4)...) :
                prepare_blm(cp, rawbeams)
            oracle_beams = hwp ? beams : (; effective_bnmax=beams.bnmax,
                modes=[:constant], components=[beams])
            # Deliberately exceed the nominal centre-to-corner angle to exercise
            # the enlarged Chebyshev domain and actual hits crossing pixel edges.
            dx = [0.30 + 0.07sin(0.8i) for i in eachindex(scan.phi)]
            dy = -0.04
            error = PointingError(dx, dy)
            hwp_args = hwp ? (; hwp_angle=scan.eta) : (;)
            buffer, aligned = build_pointing_error_scan_buffer(cp, error,
                scan.phi, scan.theta, scan.psi; rings=7:7, hwp_args...)
            true_angles = [Scanvolver.euler_zyz_from_R(
                Scanvolver.Rzyz(scan.phi[i],scan.theta[i],scan.psi[i]) *
                pointing_test_rotation(dx[i],dy)) for i in eachindex(scan.phi)]
            true_phi = first.(true_angles)
            true_theta = getindex.(true_angles, 2)
            true_psi = last.(true_angles)
            nominal_pixels = unique(scan.pixels[findall(p -> buffer.first_pixel <= p <= buffer.last_pixel, scan.pixels)])
            @test any(i -> Scanvolver.ang2pixRing(cp.resol, true_theta[i], mod(true_phi[i],2pi)) != scan.pixels[i],
                eachindex(scan.phi))
            tod = hwp_test_direct_tod(cp, rawsky, oracle_beams, true_phi, true_theta, true_psi, scan.eta)
            @test maximum(abs, imag.(tod)) < 1e-12
            selection = findall(p -> p in nominal_pixels, scan.pixels)
            mktempdir() do dir
                output = joinpath(dir, "pointing.h5")
                convolve_to_hdf5(cp, buffer, sky, beams; output_path=output,
                    pointing_error=aligned, beta_order=24, l_tile=2, rcond=1e-10)
                actual = h5open(output, "r") do file
                    @test read(HDF5.attributes(file)["pointing_error_model"]) == "detector_frame_rigid_rotation"
                    @test read(HDF5.attributes(file)["pointing_error_dx_sampled"])
                    @test read(HDF5.attributes(file)["pointing_error_dy_rad"]) == dy
                    @test read(HDF5.attributes(file)["pointing_error_max_rad"]) ≈ maximum(hypot.(dx[selection],dy))
                    @test read(file["rings/observed_beta_max"])[7] >
                        automatic_beta_max(cp.nside_output; precision=Float64)
                    @test read(file["rings/hit_count"])[7] == length(selection)
                    @test read(file["rings/active_pixels"])[7] == length(nominal_pixels)
                    read(file["map"])
                end
                for pixel in nominal_pixels
                    ids = findall(==(pixel), scan.pixels)
                    chi = 2 .* scan.psi[ids] .+ (hwp ? 4 .* scan.eta[ids] : 0.0)
                    design = hcat(ones(length(ids)), cos.(chi), sin.(chi))
                    for beam in 1:2
                        expected = design \ real.(tod[ids,beam])
                        @test actual[pixel,:,beam,1] ≈ expected atol=2e-11 rtol=1e-9
                    end
                end
                @test all(isnan, actual[setdiff(1:cp.resol.numOfPixels, nominal_pixels),:,:,:])
                if !hwp
                    single = joinpath(dir, "float32.h5")
                    convolve_to_hdf5(cp, buffer, prepare_alm(cp, rawsky; precision=Float32),
                        prepare_blm(cp, rawbeams; precision=Float32);
                        output_path=single, pointing_error=aligned, beta_order=24,
                        l_tile=2, rcond=1e-10, moment_method=:direct)
                    single_map = h5open(f -> read(f["map"]), single, "r")
                    @test single_map[nominal_pixels,:,:,:] ≈ actual[nominal_pixels,:,:,:] atol=2e-7 rtol=1e-5

                    # The grouped driver must use nominal analyzer angles too.
                    group = joinpath(dir, "group.h5")
                    offsets = [0.0, pi/2]
                    convolve_detector_groups_to_hdf5(cp, buffer, sky, beams;
                        output_path=group, pointing_error=aligned, beta_order=24, l_tile=2,
                        detector_labels=["Qp","Qm"], detector_offsets=offsets, rcond=1e-10)
                    grouped = h5open(f -> read(f["map"]), group, "r")
                    for pixel in nominal_pixels
                        ids = findall(==(pixel), scan.pixels)
                        chi = 2 .* scan.psi[ids]
                        design = [hcat(ones(length(ids)),cos.(chi .- 2offset),sin.(chi .- 2offset))
                                  for offset in offsets]
                        expected = vcat(design...) \ vcat(real.(tod[ids,1]), real.(tod[ids,2]))
                        @test grouped[pixel,:,1,1] ≈ expected atol=2e-11 rtol=1e-9
                    end
                    # Explicit zero produces the same map as the default path.
                    baseline = joinpath(dir, "nominal.h5")
                    zero_error = joinpath(dir, "zero.h5")
                    for (path, pointing_error) in ((baseline,nothing), (zero_error,PointingError()))
                        convolve_to_hdf5(cp, buffer, sky, beams; output_path=path,
                            pointing_error, beta_order=16, l_tile=2, rcond=1e-10)
                    end
                    nominal = h5open(f -> read(f["map"]), baseline, "r")
                    zero_map = h5open(f -> read(f["map"]), zero_error, "r")
                    @test isequal(nominal, zero_map)
                    @test maximum(abs, actual[nominal_pixels,:,:,:] - nominal[nominal_pixels,:,:,:]) > 1e-6
                end
            end
        end
    end
end

@testset "Sample-indexed pointing jitter" begin
    cfg = Dict{String,Any}(
        "systematics" => Dict("pointing_error" => Dict{String,Any}(
            "dx_rad"=>0.002, "dy_rad"=>-0.003, "sigma_x_rad"=>0.01,
            "sigma_y_rad"=>0.02, "seed"=>42)),
        "scan"=>Dict("sampling_rate_hz"=>19.0,"start_time_simulation_s"=>0.0),
        "detector" => [Dict{String,Any}("name"=>"A","start_time_s"=>100.0,"duration_s"=>2000.0),
            Dict{String,Any}("name"=>"B","start_time_s"=>100.0,"duration_s"=>2000.0),
            Dict{String,Any}("name"=>"C","start_time_s"=>100.0,"duration_s"=>2000.0,
                "pointing_error"=>Dict("sigma_x_rad"=>0.0, "sigma_y_rad"=>0.0, "dx_rad"=>0.005))],
    )
    first, second, fixed = Scanvolver._on_the_fly_pointing_errors(cfg)
    @test Scanvolver._pointing_philox(UInt64(0),UInt64(0),UInt64(0)) ==
        (0x6627e8d5,0xe169c58d,0xbc57ac4c,0x9b00dbd8)
    @test isbitstype(typeof(first))
    @test Scanvolver._pointing_sample_offset(fixed, 123) == (0.005, -0.003)
    @test Scanvolver._pointing_sample_offset(first, 72) != Scanvolver._pointing_sample_offset(second, 72)
    @test Scanvolver._pointing_sample_offset(first, 72) ==
        Scanvolver._pointing_sample_offset(Scanvolver._on_the_fly_pointing_errors(cfg)[1], 72)
    n = 20_000
    offsets = [Scanvolver._pointing_sample_offset(first, i) for i in 1:n]
    x, y = getindex.(offsets, 1), getindex.(offsets, 2)
    @test abs(sum(x)/n - first.dx) < 0.0004
    @test abs(sum(y)/n - first.dy) < 0.0008
    @test sqrt(sum(abs2, x .- first.dx)/n) ≈ first.sigma_x rtol=0.03
    @test sqrt(sum(abs2, y .- first.dy)/n) ≈ first.sigma_y rtol=0.03
    @test abs(sum((x .- first.dx) .* (y .- first.dy))/n) < 0.02 * first.sigma_x * first.sigma_y
    @test maximum(hypot.(x,y)) <= Scanvolver._pointing_error_extent(first)
    @test Scanvolver._on_the_fly_pointing_errors(Dict("detector"=>[Dict()])) == [nothing]
    # The same physical sample has the same counter across independently
    # configured time windows and detector array permutations/subsets.
    for phase in (0.0,0.25,0.5)
        whole=deepcopy(cfg)
        whole["detector"][1]["start_time_s"]=(1234+phase)/19
        part=deepcopy(whole)
        part["detector"][1]["start_time_s"]+=456/19
        a=Scanvolver._on_the_fly_pointing_errors(whole)[1]
        b=Scanvolver._on_the_fly_pointing_errors(part)[1]
        @test b.sample_offset==a.sample_offset+456
        @test all(Scanvolver._pointing_sample_offset(b,i)==Scanvolver._pointing_sample_offset(a,i+456)
                  for i in 1:20)
        @test Scanvolver._pointing_sample_offset(b,1)!=Scanvolver._pointing_sample_offset(a,1)
    end
    reordered=deepcopy(cfg);reverse!(reordered["detector"])
    @test Scanvolver._on_the_fly_pointing_errors(reordered)[3]==first
    subset=deepcopy(cfg);subset["detector"]=[cfg["detector"][2]]
    @test only(Scanvolver._on_the_fly_pointing_errors(subset))==second
    changed=deepcopy(cfg);changed["systematics"]["pointing_error"]["seed"]=43
    @test Scanvolver._pointing_sample_offset(Scanvolver._on_the_fly_pointing_errors(changed)[1],72) !=
        Scanvolver._pointing_sample_offset(first,72)
    typo=deepcopy(cfg);typo["systematics"]["pointing_eror"]=Dict()
    @test_throws ArgumentError Scanvolver._on_the_fly_pointing_errors(typo)
    duplicate=deepcopy(cfg);duplicate["detector"][2]["name"]="A"
    @test_throws ArgumentError Scanvolver._on_the_fly_pointing_errors(duplicate)
    fixed_meta=Scanvolver._pointing_error_run_metadata(cfg,[fixed],Scanvolver._pointing_error_extent(fixed))
    @test fixed_meta["rng"]=="none" && !haskey(fixed_meta,"counter_origin_s")
    random_meta=Scanvolver._pointing_error_run_metadata(cfg,[first,second],Scanvolver._pointing_error_extent(first))
    @test random_meta["counter_origin_s"]==0 && random_meta["counter_sampling_rate_hz"]==19
    @test haskey(random_meta,"offset_bound_rad") && haskey(random_meta,"key_scheme")
    bad = deepcopy(cfg)
    bad["systematics"]["pointing_error"]["sigma_x_rad"] = -1.0
    @test_throws ArgumentError Scanvolver._on_the_fly_pointing_errors(bad)
    bad = deepcopy(cfg)
    bad["detector"][1]["pointing_error"] = Dict("seed"=>-1)
    @test_throws ArgumentError Scanvolver._on_the_fly_pointing_errors(bad)
end

@testset "Measured beta and uniform Wigner accuracy" begin
    cp=ConvolutionParams(nside_output=4,lmax=8,lstop=8,bnmax=4,κ=0)
    @test Scanvolver._pointing_requested_orders(Dict("kappa"=>"auto","beta_order"=>"auto")) == (0,1)
    @test Scanvolver._pointing_requested_orders(Dict("kappa"=>4,"beta_order"=>5)) == (4,5)
    @test_throws ArgumentError Scanvolver._pointing_requested_orders(Dict("kappa"=>-1,"beta_order"=>1))
    atol=1e-5
    last_kappa=last_order=0
    for beta in (0.1,0.4,0.8)
        geometry,plan=Scanvolver._pointing_accuracy_plan(cp,1,beta,atol;precision=Float64)
        @test plan.kappa>=last_kappa && plan.beta_order>=last_order
        last_kappa,last_order=plan.kappa,plan.beta_order
        transform=Scanvolver._chebyshev_transform(plan)
        nodes=chebyshev_nodes(plan)
        values=zeros(plan.beta_order)
        omitted_error=interpolation_error=0.0
        for l in 0:cp.lstop, n in -min(cp.bnmax,l):min(cp.bnmax,l), m in -l:l
            if abs(m-n)>plan.kappa
                for x in range(0,beta;length=19)
                    omitted_error=max(omitted_error,abs(hwp_test_wignerd(l,m,n,x)))
                end
            else
                coeff=transform*[hwp_test_wignerd(l,m,n,x) for x in nodes]
                for x in range(0,beta;length=19)
                    Scanvolver._chebyshev_values!(values,plan,x)
                    interpolation_error=max(interpolation_error,
                        abs(sum(coeff.*values)-hwp_test_wignerd(l,m,n,x)))
                end
            end
        end
        @test omitted_error<=atol+1e-14
        @test interpolation_error<=atol+1e-14
        @test geometry.κ==plan.kappa
    end
    for precision in (Float32,Float64)
        bound=precision(0.9)
        reserved_cp,reserved_mp=Scanvolver._pointing_accuracy_plan(cp,1,bound,atol;precision)
        actual_cp,actual_mp,record=Scanvolver._measured_pointing_plan(cp,1,
            reserved_cp,reserved_mp,atol,0.3123456789)
        @test 0.3123456789<=actual_mp.beta_max<bound
        @test actual_cp.κ<=reserved_cp.κ && actual_mp.beta_order<=reserved_mp.beta_order
        @test Scanvolver._restore_pointing_plan(cp,1,reserved_cp,reserved_mp,atol,record)[3]==record
        tampered=copy(record);tampered["beta_order"]+=1
        @test_throws ArgumentError Scanvolver._restore_pointing_plan(cp,1,reserved_cp,reserved_mp,atol,tampered)
        @test_throws ArgumentError Scanvolver._measured_pointing_beta(1.0,bound)
    end
end

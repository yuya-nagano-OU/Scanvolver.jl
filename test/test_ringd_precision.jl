using Scanvolver, CUDA, Test

@testset "Float32 ringD polar accuracy and storage" begin
    if CUDA.functional()
        # d^l_{0,0}(theta) = P_l(cos(theta)). Use the independent Legendre
        # recurrence at 256 bits, without the production seed/scaling helpers.
        function legendre_chain(theta, lmax)
            setprecision(BigFloat, 256) do
                x = cos(BigFloat(theta))
                values = BigFloat[1, x]
                for l in 1:(lmax - 1)
                    push!(values, ((2l + 1) * x * values[end] - l * values[end - 1]) / (l + 1))
                end
                values
            end
        end

        lmax = 1024
        cp = ConvolutionParams(nside_output=512, lstart=0, lstop=lmax,
            lmax=lmax, bnmax=0, κ=2)
        mmax = calc_Mmax(cp, lmax)
        rows, columns = 2lmax + 1, 2mmax + 1
        indices = CUDA.CuArray([l + 1 + min(mmax, l) * rows + l * rows * columns
                               for l in 0:lmax])
        context32 = ringd_context(cp; precision=Float32)
        context64 = ringd_context(cp; precision=Float64)
        try
            @test eltype(context32) === ComplexF32
            @test eltype(context64) === ComplexF64
            @test sizeof(context32.ringd) == rows * columns * (lmax + 1) * sizeof(ComplexF32)
            original_buffer = context32.ringd
            polar_angle = acos(1 - 1 / (3 * 512^2))
            # Keep the original Float64 angles. Rounding the south-pole angle
            # before computing its cosine is itself an observable error.
            for theta in (0.0, polar_angle, 0.01, 0.41, Float64(pi) / 2,
                          Float64(pi) - polar_angle, Float64(pi))
                expected = legendre_chain(theta, lmax)
                out32 = CUDA.@sync ringd_blocks_recursion_gpu!(context32, cp, theta)
                out64 = CUDA.@sync ringd_blocks_recursion_gpu!(context64, cp, theta)
                actual32 = real.(Array(vec(out32)[indices]))
                actual64 = real.(Array(vec(out64)[indices]))
                @test out32 === original_buffer
                @test eltype(out32) === ComplexF32
                @test all(isfinite, actual32)
                @test maximum(abs.(BigFloat.(actual64) .- expected)) < big"1e-10"
                @test maximum(abs.(BigFloat.(actual32) .- expected)) < big"5e-8"
                @test isequal(actual32, Float32.(actual64))
            end
        finally
            free_ringd_context!(context32)
            free_ringd_context!(context64)
            CUDA.unsafe_free!(indices)
        end
    else
        @test_skip CUDA.functional()
    end
end

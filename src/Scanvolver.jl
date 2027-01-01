module Scanvolver

using CUDA
using Dates: now, UTC
using SHA: sha256
using HDF5: HDF5, h5open, attributes, create_group, create_dataset
using Healpix: Resolution, pix2angRing, ang2pixRing, getringinfo,
    numOfRings, max_pixrad
using LinearAlgebra: cond, lu
using SpecialFunctions: loggamma
using StaticArrays: @SMatrix, SMatrix, SVector
using TOML: TOML
using WignerFamilies: wigner3j_f

include("rotation.jl")
include("parameters.jl")
include("angles.jl")
include("harmonics/alm.jl")
include("harmonics/alm_gpu.jl")
include("harmonics/blm.jl")
include("hwp_lowell.jl")
include("hwp.jl")
include("scan_moment_plan.jl")
include("scan_moments/scan_moments_cpu.jl")
include("scan_moments/scan_moments_direct_gpu.jl")
include("scan_moments/scan_moments_gemm_gpu.jl")
include("wigner/truncation.jl")
include("wigner/wigner_seed.jl")
include("wigner/ringd_gpu.jl")
include("wigner/wigner_table_gpu.jl")
include("wigner/wigner_table_cpu.jl")
include("tools.jl")
include("effective_beam.jl")
include("sky_ring/sky_ring.jl")
include("sky_ring/active_pixels.jl")
include("convolution/spin_reduction.jl")
include("geometry/ring_geometry.jl")
include("systematics/pointing_error.jl")
include("systematics/pointing_jitter.jl")
include("systematics/gain_error.jl")
include("systematics/polarization_angle_error.jl")
include("systematics/pointing_plan.jl")
include("geometry/scan_buffer.jl")
include("convolution/memory_model.jl")
include("convolution/contraction.jl")
include("convolution/local_signal.jl")
include("mapmaking.jl")
include("pipeline/hdf5_file.jl")
include("pipeline/convolve_to_hdf5.jl")
include("pipeline/detector_groups.jl")
include("pipeline/pointing_source.jl")
include("pipeline/pointing_hdf5.jl")
include("pipeline/white_noise.jl")
include("pipeline/disk_space.jl")
include("pipeline/detector_pairs.jl")

export ConvolutionParams, Angles, show_cp
export PreparedAlm, prepare_alm, alm_slice
export GPUAlm, upload_alm_gpu
export PreparedBlm, prepare_blm, blm_slice, beam_batches
export PreparedHWPBlm, prepare_hwp_blm
export PreparedDetectorPair, detector_pair_beams
export ScanMomentPlan, chebyshev_nodes, automatic_beta_max, automatic_scan_plan
export scan_moments_cpu, scan_moments_gpu
export scan_moments_direct_gpu, scan_moments_gemm_gpu
export scan_moments_gemm_memory_bytes
export calc_Mmax, calc_nmax
export estimate_kappa
export ringd_blocks_recursion_gpu!
export RingDContext, ringd_context, free_ringd_context!
export WignerChebyshevTable
export build_wigner_chebyshev_table_cpu
export upload_wigner_table_gpu
export build_effective_kernel_gpu, apply_beams_gemm_gpu
export build_sky_ring_gpu
export ActiveRingPixels, select_active_sky_ring_gpu
export free_active_sky_ring!
export RingGeometry, ring_geometry, ring_pixel_range, ring_count
export make_ring_angles
export RingScanBuffer, build_ring_scan_buffer
export PointingError, AlignedPointingError, align_pointing_error
export build_pointing_error_scan_buffer, pointing_error_beta_max
export ring_scan_buffer_bytes, ring_hit_count
export accumulate_convolution_tile_gemm_gpu!
export ring_memory_bytes, max_indexable_l_tile, streamed_tile_bytes
export resident_ring_bytes, plan_beam_batches, sky_ring_fft_workspace_bytes
export RingConvolution, ring_stokes
export convolve_to_hdf5, read_ring_hdf5
export convolve_pointing_to_hdf5, read_pointing_hdf5, merge_pointing_hdf5
export plan_pointing_convolution
export white_noise_maps, white_noise_covariance
export pointing_checkpoint_bytes, pointing_disk_requirement, disk_space_report, InsufficientDiskSpaceError
export convolve_detector_groups_to_hdf5, detector_group_batches
export grouped_ring_stokes, reduce_detector_accumulators, read_group_ring_hdf5

end

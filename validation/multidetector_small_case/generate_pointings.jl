# Generate the per-detector pointings of the small case with Falcons (CPU).
#
#   julia --project=FALCONS_ENV generate_pointings.jl config.toml OUTPUT_DIR
#
# Writes pointings_<name>.h5 (exact mode, full duration) and
# crosscheck_falcons_interp_<name>.h5 (interpolated mode, first day) for every
# detector. Existing files are never overwritten.

using Falcons, HDF5, TOML

config_path, output_dir = ARGS
cfg = TOML.parsefile(config_path)
scan_cfg = cfg["scan"]
scan_cfg["mode"] == "exact" || error("only exact mode is supported for the main inputs")
scan_cfg["hwp"] == "none" || error("only HWP-free inputs are supported")
scan, inst = satellite_preset(Symbol(scan_cfg["preset"]))
rate = Float64(scan_cfg["sampling_rate_hz"])
falcons_revision = strip(read(`git -C $(pkgdir(Falcons)) rev-parse HEAD`, String))

function detector(det)
    quat = detector_quat(deg2rad(det["focal_theta_deg"]), deg2rad(det["focal_phi_deg"]);
                         ψ = deg2rad(det["orientation_deg"]))
    return DetectorInfo(name = det["name"], sampling_rate_hz = rate, quat = quat,
                        pol_angle_rad = Float64(det["pol_angle_rad"]))
end

function write_pointings(path, obs, det, mode; delta_time_s = nothing)
    ispath(path) && error("refusing to overwrite $path")
    pointings, hwp = get_pointings(obs; detector_idx = 1, output_coordinate_system = Ecliptic)
    hwp === nothing || error("unexpected HWP angles")
    h5open(path, "w") do file
        file["theta"] = pointings[1, :]
        file["phi"] = pointings[2, :]
        file["psi"] = pointings[3, :]
        attrs = attributes(file)
        attrs["detector"] = det["name"]
        attrs["mode"] = mode
        attrs["delta_time_s"] = delta_time_s === nothing ? NaN : Float64(delta_time_s)
        attrs["start_time_s"] = Float64(obs.start_time_s)
        attrs["sampling_rate_hz"] = rate
        attrs["n_samples"] = obs.n_samples
        attrs["time_rule"] = "t_k = start_time_s + k / sampling_rate_hz, k = 0..n_samples-1"
        attrs["coordinates"] = "Ecliptic"
        attrs["psi_convention"] = "Falcons/litebird_sim: orientation of q x q*, from local East towards local North"
        attrs["focal_theta_deg"] = Float64(det["focal_theta_deg"])
        attrs["focal_phi_deg"] = Float64(det["focal_phi_deg"])
        attrs["orientation_deg"] = Float64(det["orientation_deg"])
        attrs["pol_angle_rad"] = Float64(det["pol_angle_rad"])
        attrs["preset"] = scan_cfg["preset"]
        attrs["falcons_version"] = string(pkgversion(Falcons))
        attrs["falcons_revision"] = falcons_revision
        attrs["julia_version"] = string(VERSION)
    end
    println("wrote $path  samples=$(obs.n_samples)")
end

mkpath(output_dir)
for det in cfg["detector"]
    info = detector(det)
    obs = Observation(scan, inst, info; start_time_s = Float64(det["start_time_s"]),
                      duration_s = Float64(det["duration_s"]))
    write_pointings(joinpath(output_dir, "pointings_$(det["name"]).h5"), obs, det, "exact")

    cross = cfg["crosscheck"]
    obs_interp = Observation(scan, inst, info; start_time_s = 0.0,
                             duration_s = Float64(cross["duration_s"]),
                             delta_time_s = Float64(cross["delta_time_s"]))
    write_pointings(joinpath(output_dir, "crosscheck_falcons_interp_$(det["name"]).h5"),
                    obs_interp, det, "interpolated"; delta_time_s = cross["delta_time_s"])
    obs_exact_day = Observation(scan, inst, info; start_time_s = 0.0,
                                duration_s = Float64(cross["duration_s"]))
    write_pointings(joinpath(output_dir, "crosscheck_falcons_exact_$(det["name"]).h5"),
                    obs_exact_day, det, "exact")
end

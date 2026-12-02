# T2b-HWP: pointings and HWP angles of the small case with Falcons on the CPU.
#
#   julia --project=GEOMETRY_ENV generate_hwp_angles.jl config.toml INPUT_DIR OUTPUT_DIR
#
# GEOMETRY_ENV is the project of the GPU on-the-fly code, so that Falcons is the same
# pinned revision the GPU path evaluates. The Observation is built from the config
# here (not with the on-the-fly helpers): same placement as generate_pointings.jl,
# plus IdealHWP(start_angle + per-detector offset) and the common
# start_time_simulation_s of [t2b_hwp]. Writes hwp_angles_<name>.h5 with theta, phi,
# psi and eta, and the differences from the HWP-free T1 pointings in INPUT_DIR.
# Existing files are never overwritten.

using Falcons, HDF5, TOML

config_path, input_dir, output_dir = ARGS
cfg = TOML.parsefile(config_path)
h = cfg["t2b_hwp"]
scan, inst = satellite_preset(Symbol(cfg["scan"]["preset"]))
rate = Float64(cfg["scan"]["sampling_rate_hz"])
# Packages added by URL are not git checkouts; record the revision from the Manifest.
falcons_entry = only(TOML.parsefile(joinpath(dirname(Base.active_project()), "Manifest.toml"))["deps"]["Falcons"])
falcons_revision = get(falcons_entry, "repo-rev", get(falcons_entry, "git-tree-sha1", "unknown"))
mkpath(output_dir)

for (d, det) in enumerate(cfg["detector"])
    path = joinpath(output_dir, "hwp_angles_$(det["name"]).h5")
    ispath(path) && error("refusing to overwrite $path")
    quat = detector_quat(deg2rad(det["focal_theta_deg"]), deg2rad(det["focal_phi_deg"]);
                         ψ = deg2rad(det["orientation_deg"]))
    info = DetectorInfo(name = det["name"], sampling_rate_hz = rate, quat = quat,
                        pol_angle_rad = Float64(det["pol_angle_rad"]))
    offset = Float64(h["hwp_angle_offset_rad"][d])
    hwp = IdealHWP(ang_speed_radpsec = Float64(h["angular_speed_radpsec"]),
                   start_angle_rad = Float64(h["start_angle_rad"]) + offset)
    obs = Observation(scan, inst, info; start_time_s = Float64(det["start_time_s"]),
                      duration_s = Float64(det["duration_s"]), hwp = hwp,
                      start_time_simulation_s = Float64(h["start_time_simulation_s"]))
    pointings, eta = get_pointings(obs; detector_idx = 1, output_coordinate_system = Ecliptic)
    eta === nothing && error("no HWP angles returned")
    theta, phi, psi = pointings[1, :], pointings[2, :], pointings[3, :]
    ref = h5open(joinpath(input_dir, "pointings_$(det["name"]).h5")) do f
        (read(f["theta"]), read(f["phi"]), read(f["psi"]))
    end
    length(ref[1]) == length(theta) || error("sample count differs from the T1 pointings")
    wrap(x) = mod(x + pi, 2pi) - pi
    diffs = (theta = maximum(abs.(theta .- ref[1])), phi = maximum(abs.(wrap.(phi .- ref[2]))),
             psi = maximum(abs.(wrap.(psi .- ref[3]))))
    h5open(path, "w") do file
        file["theta"] = theta
        file["phi"] = phi
        file["psi"] = psi
        file["eta"] = eta
        attrs = attributes(file)
        attrs["detector"] = det["name"]
        attrs["start_time_s"] = Float64(obs.start_time_s)
        attrs["sampling_rate_hz"] = rate
        attrs["n_samples"] = obs.n_samples
        attrs["time_rule"] = "t_k = start_time_s + k / sampling_rate_hz, k = 0..n_samples-1"
        attrs["hwp_angular_speed_radpsec"] = hwp.ang_speed_radpsec
        attrs["hwp_start_angle_rad"] = hwp.start_angle_rad
        attrs["hwp_angle_offset_rad"] = offset
        attrs["start_time_simulation_s"] = Float64(h["start_time_simulation_s"])
        attrs["eta_rule"] = "rem2pi(omega * (t - t_sim) + start_angle + offset), Falcons IdealHWP"
        attrs["max_abs_diff_vs_t1_theta"] = diffs.theta
        attrs["max_abs_diff_vs_t1_phi"] = diffs.phi
        attrs["max_abs_diff_vs_t1_psi"] = diffs.psi
        attrs["falcons_version"] = string(pkgversion(Falcons))
        attrs["falcons_revision"] = falcons_revision
        attrs["julia_version"] = string(VERSION)
    end
    println("wrote $path  samples=$(obs.n_samples)  vs T1: $(diffs)")
end

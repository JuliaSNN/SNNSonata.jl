# Import of BMTK `nest:glif_psc_double_alpha` networks: populations, synapses, BMTK weight
# and NEST delay conventions, run, and closed-form checks of the synaptic current and of the
# LIF-ASC spike time. Runs on a synthetic fixture (fixtures/glif_psc_network.jl), no cluster data.

using SNNModels
using SparseArrays
using JSON
using Random

const GLIF_DIR = mktempdir()
const GLIF_FX = write_glif_psc_network(GLIF_DIR)
const GLIF_VARS = JSON.parsefile(GLIF_FX.variables)

glif_import(; dt = 0.25, kwargs...) =
    quiet(() -> import_bmtk_config(GLIF_FX.config; dt, variables = GLIF_VARS, kwargs...))

# One synapse as ((edge population, source SONATA id, target SONATA id, receptor) => (weight, delay steps)).
function glif_synapses(net)
    found = Dict{Tuple{String,Int,Int,Symbol},Tuple{Float64,Int}}()
    for (key, syn) in pairs(net.model.syn)
        edge_pop, pre_key, post_key, tail = split(String(key), "__")
        receptor = Symbol(split(tail, "_")[2] * split(tail, "_")[1][2:end])   # "p1_fast" -> :fast1
        pre_ids = net.node_map[Symbol(pre_key)][2]
        post_ids = net.node_map[Symbol(post_key)][2]
        delays = syn.param.delaytime
        for j in 1:length(syn.colptr)-1, s in syn.colptr[j]:syn.colptr[j+1]-1
            d = length(delays) == 1 ? delays[1] : delays[s]
            found[(edge_pop, pre_ids[j], post_ids[syn.I[s]], receptor)] =
                (Float64(syn.W[s]), round(Int, d / net.dt))
        end
    end
    return found
end

# Expected (weight, delay steps) of every edge of the fixture, from the BMTK rules.
function glif_expected(net; dt)
    type_index = GLIF_FX.type_index
    amp(target_row, port) = glif_fixture_dynamics(type_index[target_row + 1])["amp_slow"][port]
    expected = Dict{Tuple{String,Int,Int,Symbol},Tuple{Float64,Int}}()
    for (pop, edges, nsyns_used, port_of) in
        (("v1_to_v1", GLIF_FX.v1, false, e -> glif_fixture_v1_port(type_index[e.s + 1], type_index[e.t + 1])),
         ("lgn_to_v1", GLIF_FX.lgn, false, e -> GLIF_FIXTURE_LGN_EDGE_TYPE[3]),
         ("bkg_to_v1", GLIF_FX.bkg, true, e -> GLIF_FIXTURE_BKG_EDGE_TYPE[3]))
        for i in eachindex(edges.sources)
            s, t = edges.sources[i], edges.targets[i]
            port = port_of((s = s, t = t))
            w = Float64(pop == "bkg_to_v1" ? Float32(edges.weights[i]) : edges.weights[i]) *
                (nsyns_used ? edges.nsyns[i] : 1)
            steps = floor(Int, edges.delays[i] / dt + 0.5)
            expected[(pop, s, t, Symbol(:fast, port))] = (Float32(w), steps)
            expected[(pop, s, t, Symbol(:slow, port))] = (Float32(w * amp(t, port)), steps)
        end
    end
    return expected
end

@testset "populations" begin
    net = glif_import()
    @test keys(net.model.pop) == (:bkg, :lgn, :v1_100, :v1_101, :v1_102)
    @test net.model.pop.lgn isa SNNModels.Identity
    for (index, (type_id, _, ports)) in enumerate(GLIF_FIXTURE_TYPES)
        pop = net.model.pop[Symbol(:v1_, type_id)]
        dyn = glif_fixture_dynamics(index)
        @test pop isa SNNModels.GLIF
        @test pop.N == count(==(index), GLIF_FX.type_index)
        p = pop.param
        @test glif_level(p) == 3                                    # LIF-ASC
        @test (p.C, p.gl, p.El, p.Vt, p.Vr, p.t_ref) ==
              Float32.((dyn["C_m"], dyn["g"], dyn["E_L"], dyn["V_th"], dyn["V_reset"], dyn["t_ref"]))
        @test p.asc_k == Float32.(dyn["asc_decay"]) && p.asc_amp == Float32.(dyn["asc_amps"])
        @test all(==(Float32(dyn["V_m"])), pop.v)                  # V_m of the file
        # Two alpha receptors per NEST port, in the order fast1, slow1, fast2, ...
        @test length(pop.synapse.τ) == 2ports
        @test pop.synapse.τ[1:2:end] == Float32.(dyn["tau_syn_fast"])
        @test pop.synapse.τ[2:2:end] == Float32.(dyn["tau_syn_slow"])
        @test pop.synapse.names[1:2] == (:fast1, :slow1)
    end
end

@testset "synapses and BMTK conventions" begin
    net = glif_import()
    found = glif_synapses(net)
    expected = glif_expected(net; dt = 0.25)
    # Counts: two receptors per edge, as many synapses as edges (no autapse, no multapse).
    n_edges = length(GLIF_FX.v1.sources) + length(GLIF_FX.lgn.sources) + length(GLIF_FX.bkg.sources)
    @test length(found) == 2n_edges
    @test sum(length(s.W) for s in values(net.model.syn)) == 2n_edges
    @test keys(found) == keys(expected)
    # Weights: v1 not scaled by `n_syns_`, bkg scaled by `nsyns`; slow = amp_slow * fast; delays rounded.
    @test all(isapprox(found[k][1], expected[k][1]; rtol = 1e-6) for k in keys(expected))
    @test all(found[k][2] == expected[k][2] for k in keys(expected))
    @test net.report["v1_to_v1"]["n_syns_ignored"] && net.report["bkg_to_v1"]["nsyns_column"]
    @test !net.report["v1_to_v1"]["nsyns_column"]
    # Inhibitory sources keep negative weights.
    @test any(v[1] < 0 for v in values(found))
    # A block with one delay (the LGN edge type) stores it once, which selects the constant-delay path.
    lgn = [s for (k, s) in pairs(net.model.syn) if startswith(String(k), "lgn_to_v1")]
    @test all(length(s.param.delaytime) == 1 for s in lgn)
end

@testset "delays: NEST rounding and histograms" begin
    @test SNNSonata.nest_delay_steps(0.88, 0.25) == 4 && SNNSonata.nest_delay_steps(1.125, 0.25) == 5
    @test SNNSonata.nest_delay_steps(0.15, 0.1) == 2                  # midpoint rounds up, as ld_round
    @test SNNSonata.nest_delay_steps(2.92, 0.1) == 29 && SNNSonata.nest_delay_steps(1.7, 0.25) == 7
    @test throws_with(() -> SNNSonata.nest_delay_steps(0.1, 0.25), "shorter than one step")
    for dt in (0.1, 0.25)
        net = glif_import(; dt)
        hist = net.report["v1_to_v1"]["delay_steps"]
        expected = Dict{Int,Int}()
        for d in GLIF_FX.v1.delays
            steps = floor(Int, d * (1 / dt) + 0.5)
            expected[steps] = get(expected, steps, 0) + 1
        end
        @test hist == expected
        @test net.report["v1_to_v1"]["max_delay_steps"] == maximum(keys(expected))
    end
end

@testset "delays: one connection, several delays, exact arrival step" begin
    dt = 0.25f0
    src = Identity(N = 1, name = "src")
    post = GLIF(N = 2, param = GLIFParameter(3), synapse = AlphaCurrentSynapse(τ = [2.0, 6.0],
                names = (:fast1, :slow1)), name = "post")
    stim = SpikeTimeStimulusIdentity(src, :g; param = SpikeTimeParameter(Float32[2.0], [1]), name = "stim")
    # One presynaptic neuron, two targets with delays of 3 and 9 steps in ONE synapse.
    W = sparse(reshape(Float32[10, 10], 2, 1))
    syn = SNNSonata._spiking_synapse(src, post, :fast1, W, [3dt, 9dt], "mixed")
    model = compose(; src, post, syn, stim, silent = true)
    first_current = [0, 0]
    for step in 1:40
        sim!(model, dt; dt)
        for i in 1:2
            first_current[i] == 0 && post.syn_curr[i] != 0 && (first_current[i] = step)
        end
    end
    ts = 8                                                           # 2.0 ms / 0.25 ms
    @test first_current == [ts + 3 + 1, ts + 9 + 1]
end

@testset "imported delays: two edge types, two arrival steps" begin
    # One spike of lgn node 0 (delay 1.7 ms) and one of bkg node 0 (delay 1.0 ms), at 5 ms.
    dt = 0.25
    spikes = Dict("lgn" => PopulationSpikes([0], [5.0]), "bkg" => PopulationSpikes([0], [5.0]))
    net = glif_import(; dt, spikes)
    lgn_targets = Set(GLIF_FX.lgn.targets[GLIF_FX.lgn.sources .== 0])
    bkg_targets = Set(GLIF_FX.bkg.targets[GLIF_FX.bkg.sources .== 0])
    only_lgn = first(sort!(collect(setdiff(lgn_targets, bkg_targets))))
    only_bkg = first(sort!(collect(setdiff(bkg_targets, lgn_targets))))
    arrival = Dict{Int,Int}()
    pops = Dict(id => (key, local_index) for (key, (_, ids)) in net.node_map if key != :lgn && key != :bkg
                for (local_index, id) in enumerate(ids))
    for step in 1:60
        sim!(net.model, Float32(dt); dt = Float32(dt))
        for id in (only_lgn, only_bkg)
            haskey(arrival, id) && continue
            key, i = pops[id]
            net.model.pop[key].syn_curr[i] != 0 && (arrival[id] = step)
        end
    end
    ts = 20                                                          # 5.0 ms / 0.25 ms
    @test arrival[only_lgn] == ts + 7 + 1                            # 1.7 ms -> 7 steps
    @test arrival[only_bkg] == ts + 4 + 1                            # 1.0 ms -> 4 steps
end

@testset "run: finite state and spikes" begin
    net = glif_import(; dt = 0.25)
    monitor!(net.model.pop, [:fire])
    sim!(net.model, 200.0; dt = Float32(net.dt))
    for key in (:v1_100, :v1_101, :v1_102)
        pop = net.model.pop[key]
        @test all(isfinite, pop.v) && all(isfinite, pop.asc) && all(isfinite, pop.syn_curr)
    end
    total = sum(length(t) for key in (:v1_100, :v1_101, :v1_102) for t in SNNModels.spiketimes(net.model.pop[key]))
    @test total >= 0
    # Spikes can be written with the SONATA ids and read back.
    path = joinpath(mktempdir(), "spikes.h5")
    write_spikes(path, net)
    back = read_spikes(path)["v1"]
    @test length(back.timestamps) == total
    @test all(id -> 0 <= id < 60, back.node_ids)
end

# ---------------------------------------------------------------------------------------
# Single-neuron checks against closed forms
# ---------------------------------------------------------------------------------------

# One GLIF neuron of fixture type `index` with synaptic port 1 driven by one input spike at
# `t_in` (ms) through a connection of weight `w` pA and delay `d_steps` steps. Returns the
# recorded synaptic current (pA, depolarising positive), the membrane potential and the type.
function glif_single_response(index; dt, t_in, d_steps, w = 100.0, nsteps)
    dyn = glif_fixture_dynamics(index)
    glif = SNNSonata._glif_double_alpha_type(dyn, "test")
    post = GLIF(N = 1, param = glif.param, synapse = glif.synapse, VFT = Vector{Float32}, name = "post")
    post.v .= Float32(dyn["V_m"])
    src = Identity(N = 1, name = "src")
    stim = SpikeTimeStimulusIdentity(src, :g; param = SpikeTimeParameter(Float32[t_in], [1]), name = "stim")
    fast = SNNSonata._spiking_synapse(src, post, :fast1, sparse(reshape(Float32[w], 1, 1)), [d_steps * dt], "fast")
    slow = SNNSonata._spiking_synapse(src, post, :slow1,
                                      sparse(reshape(Float32[w * glif.amp_slow[1]], 1, 1)), [d_steps * dt], "slow")
    model = compose(; src, post, fast, slow, stim, silent = true)
    current, voltage = zeros(nsteps), zeros(nsteps)
    for step in 1:nsteps
        sim!(model, Float32(dt); dt = Float32(dt))
        current[step], voltage[step] = -post.syn_curr[1], post.v[1]
    end
    return (current = current, voltage = voltage, type = glif, dyn = dyn)
end

# Closed-form double-alpha current of weight w, started at t0 (ms): w (alpha(fast) + a alpha(slow)).
function double_alpha(t, t0, w, tau_fast, tau_slow, a)
    s = t - t0
    s <= 0 && return 0.0
    return w * (ℯ * s / tau_fast * exp(-s / tau_fast) + a * ℯ * s / tau_slow * exp(-s / tau_slow))
end

@testset "double-alpha current: peak and time against the closed form" begin
    # The input time lies inside a step (a time exactly on the grid may fall into the neighbouring
    # step, because the Float32 clock accumulates dt): the spike is delivered at step ceil(t_in/dt).
    dt, t_in, d_steps, w, nsteps = 0.05, 2.02, 9, 100.0, 400
    for index in (1, 2)
        r = glif_single_response(index; dt, t_in, d_steps, w, nsteps)
        tf, ts, a = r.dyn["tau_syn_fast"][1], r.dyn["tau_syn_slow"][1], r.dyn["amp_slow"][1]
        t0 = (ceil(Int, t_in / dt) + d_steps) * dt                  # arrival: start of the alpha
        # Step means of the closed form (fine quadrature), step j covers ((j-1) dt, j dt].
        mean_closed(j) = sum(double_alpha((j - 1) * dt + (q - 0.5) * dt / 200, t0, w, tf, ts, a)
                             for q in 1:200) / 200
        expected = mean_closed.(1:nsteps)
        @test maximum(abs.(r.current .- expected)) < 1e-4 * maximum(expected)
        # Peak of the instantaneous current: value and time of the closed form on a fine grid.
        grid = t0:0.001:t0 + 40
        values = [double_alpha(t, t0, w, tf, ts, a) for t in grid]
        peak, t_peak = maximum(values), grid[argmax(values)]
        @test isapprox(maximum(r.current), peak; rtol = 1e-3)
        @test abs((argmax(r.current) - 0.5) * dt - t_peak) <= dt   # the step that contains the peak
        # Fast component alone peaks at w at tau_fast: the double alpha exceeds the weight.
        @test peak > w
    end
end

# Membrane potential after the input, from the exact current integrated on a fine grid with
# the NEST timing (alpha starts at the arrival step; V at the end of a step): reference for GLIF.
function reference_voltage(dyn, t0, w, nsteps, dt)
    C, g, E_L = dyn["C_m"], dyn["g"], dyn["E_L"]
    tf, ts, a = dyn["tau_syn_fast"][1], dyn["tau_syn_slow"][1], dyn["amp_slow"][1]
    substeps = 40
    h = dt / substeps
    u = dyn["V_m"] - E_L
    out = zeros(nsteps)
    f(t, u) = (-g * u + double_alpha(t, t0, w, tf, ts, a)) / C
    t = 0.0
    for step in 1:nsteps, sub in 1:substeps                          # RK4
        k1 = f(t, u); k2 = f(t + h / 2, u + h * k1 / 2); k3 = f(t + h / 2, u + h * k2 / 2)
        k4 = f(t + h, u + h * k3)
        u += h * (k1 + 2k2 + 2k3 + k4) / 6
        t += h
        sub == substeps && (out[step] = u + E_L)
    end
    return out
end

@testset "membrane response against the NEST-timed reference" begin
    dt, t_in, d_steps, w, nsteps = 0.05, 2.02, 9, 40.0, 600
    for index in (1, 3)
        r = glif_single_response(index; dt, t_in, d_steps, w, nsteps)
        reference = reference_voltage(r.dyn, (ceil(Int, t_in / dt) + d_steps) * dt, w, nsteps, dt)
        deflection = maximum(abs.(reference .- r.dyn["V_m"]))
        @test deflection > 0.1
        @test maximum(abs.(r.voltage .- reference)) < 0.01 * deflection
        # The first step that moves V is the same: no extra latency.
        moved(v) = findfirst(x -> abs(x - r.dyn["V_m"]) > 1e-6, v)
        @test moved(r.voltage) == moved(reference)
    end
end

@testset "LIF-ASC spike time under constant current" begin
    dt = 0.05
    for index in 1:3
        dyn = glif_fixture_dynamics(index)
        glif = SNNSonata._glif_double_alpha_type(dyn, "test")
        pop = GLIF(N = 1, param = glif.param, synapse = glif.synapse, VFT = Vector{Float32}, name = "pop")
        current = 1.5 * dyn["g"] * (dyn["V_th"] - dyn["E_L"])        # 1.5 x rheobase
        pop.I .= Float32(current)
        model = compose(; pop, silent = true)
        monitor!(model.pop, [:fire])
        sim!(model, 40.0; dt = Float32(dt))
        t_first = Float64(first(SNNModels.spiketimes(model.pop.pop)[1]))
        # Closed form: C dV/dt = -g (V - E_L) + I (the ASC are zero before the first spike).
        crossing = -(dyn["C_m"] / dyn["g"]) * log(1 - dyn["g"] * (dyn["V_th"] - dyn["E_L"]) / current)
        @test abs(t_first - crossing) <= dt
        @test t_first >= crossing - 1e-6                           # first step whose end is past the crossing
        # After the spike the ASC are nonzero (reset to asc_amps) and V is reset.
        @test abs(model.pop.pop.asc[1, 2]) > 0
    end
end

# ---------------------------------------------------------------------------------------
# Errors, merging, config forms
# ---------------------------------------------------------------------------------------

@testset "receptor array errors" begin
    where = "test"
    dyn = glif_fixture_dynamics(1)
    @test throws_with(() -> SNNSonata._glif_double_alpha_type(merge(dyn, Dict("amp_slow" => [0.3])), where), "same")
    @test throws_with(() -> SNNSonata._glif_double_alpha_type(merge(dyn, Dict("amp_slow" => [0.3, 0.0])), where), "slow synaptic amplitudes")
    @test throws_with(() -> SNNSonata._glif_double_alpha_type(merge(dyn, Dict("tau_syn_fast" => [2.0, -1.0])), where), "strictly positive")
    # NEST defaults for absent arrays: one port, tau 2 and 6 ms, amp_slow 0.3.
    bare = SNNSonata._glif_double_alpha_type(Dict{String,Any}(), where)
    @test SNNSonata.n_ports(bare) == 1 && bare.synapse.τ == Float32[2, 6] && bare.amp_slow == [0.3]
    # Without the ASC flag NEST (and the importer) has no after-spike currents.
    flagless = SNNSonata._glif_double_alpha_type(Dict{String,Any}("asc_amps" => [-1.0, -2.0]), where)
    @test !flagless.param.after_spike_currents
end

@testset "port out of range, multapse, delay below one step" begin
    # A copy of the fixture whose first v1 edge type points to receptor 3 of a 2-port target.
    dir = mktempdir()
    fx = write_glif_psc_network(dir)
    write_json(joinpath(dir, "components", "synaptic_models", "rec1.json"), Dict("receptor_type" => 3))
    @test throws_with(() -> import_bmtk_config(fx.config; variables = JSON.parsefile(fx.variables)), "ports")

    # A repeated edge with the same delay is merged (weights summed), file count minus one.
    dir = mktempdir()
    fx = write_glif_psc_network(dir; multapse = true)
    net = quiet(() -> import_bmtk_config(fx.config; dt = 0.25, variables = JSON.parsefile(fx.variables)))
    @test net.report["v1_to_v1"]["multapses_merged"] == 1
    @test sum(length(s.W) for s in values(net.model.syn)) ==
          2 * (length(fx.v1.sources) - 1 + length(fx.lgn.sources) + length(fx.bkg.sources))

    # A delay that rounds to zero steps is refused (NEST BadDelay).
    @test throws_with(() -> quiet(() -> import_bmtk_config(GLIF_FX.config; dt = 3.0, variables = GLIF_VARS)),
                      "shorter than one step")
end

@testset "BMTK run config: variables, node sets, refractory warning" begin
    # Undefined input directory variable is an error naming the variable.
    @test throws_with(() -> read_circuit(GLIF_FX.config), "INPUT_DIR")
    circuit = read_circuit(GLIF_FX.config; variables = GLIF_VARS)
    @test sort!(collect(keys(circuit.nodes))) == ["bkg", "lgn", "v1"]
    @test circuit.simulation["run"]["dt"] == 0.25
    # A node set that is a population name selects the population.
    @test SNNSonata._resolve_node_set(circuit, "lgn") == Dict("lgn" => collect(0:19))
    # `variables` win over the manifest, with or without `\$`.
    @test circuit.simulation["output"]["output_dir"] == joinpath(GLIF_DIR, "output")
    other = read_circuit(GLIF_FX.config; variables = Dict("OUTPUT_DIR" => "/elsewhere", "\$LGNINPUT_DIR" => "/a",
                                                          "BKGINPUT_DIR" => "/b"))
    @test other.simulation["output"]["output_dir"] == "/elsewhere"
    @test other.simulation["inputs"]["LGN_spikes"]["input_file"] == "/a/spikes.h5"
    # t_ref that is not a multiple of dt: one warning that names NEST's rounding.
    @test_logs (:warn, r"ceil\(t_ref/dt\)") match_mode = :any import_bmtk_config(
        GLIF_FX.config; dt = 0.3, variables = GLIF_VARS)
end

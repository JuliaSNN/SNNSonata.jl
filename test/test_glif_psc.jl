# Import of BMTK `nest:glif_psc_double_alpha` networks: one GLIF population per class with
# heterogeneous parameters, multi-receptor connections, BMTK weight and NEST delay conventions,
# run, and closed-form checks of the synaptic current and of the LIF-ASC spike time. Runs on a
# synthetic fixture (fixtures/glif_psc_network.jl), no cluster data.

using SNNModels
using SparseArrays
using JSON
using Random

# The main fixture: 4 node types, the types 1 and 4 share a base type (same port kinetics,
# different neuron parameters: `variants`) and one class (`classes = :by_base`), LGN pairs with
# several edges and two edge types (`lgn_multi`), per-synapse v1 delays (`delay_dataset`).
const GLIF_DIR = mktempdir()
const GLIF_FX = write_glif_psc_network(GLIF_DIR; n_types = 4, classes = :by_base, variants = true,
                                       lgn_multi = true, delay_dataset = true, n_v1 = 80, tstop = 200.0)
const GLIF_VARS = JSON.parsefile(GLIF_FX.variables)
const GLIF_NTYPES = 4

# The fixture names its classes in the node-type column `pop_name` (a package default does not exist).
glif_import(fx = GLIF_FX, vars = GLIF_VARS; dt = 0.25, class_column = "pop_name", kwargs...) =
    quiet(() -> import_bmtk_config(fx.config; dt, variables = vars, class_column, kwargs...))

# Class (SNN key) of a V1 node id: classes are the base types of the fixture.
glif_class_of(id) = Symbol(:class, 1 + (GLIF_FX.type_index[id + 1] - 1) % 3)

# Every synapse of the network as (edge population, source SONATA id, target SONATA id, receptor,
# weight, delay in steps), sorted. Uses the documented layout of the multi-receptor SpikingSynapse
# (`W`, `I`, `colptr` in CSC order, `param.receptor`, `param.delaytime` in the order of `W`).
function glif_synapse_list(net)
    list = Tuple{String,Int,Int,Int,Float32,Int}[]
    for (key, syn) in pairs(net.model.syn)
        edge_pop, pre_key, post_key = split(String(key), "__")[1:3]
        pre_ids = net.node_map[Symbol(pre_key)][2]
        post_ids = net.node_map[Symbol(post_key)][2]
        for j in 1:length(syn.colptr)-1, s in syn.colptr[j]:syn.colptr[j+1]-1
            push!(list, (edge_pop, pre_ids[j], post_ids[syn.I[s]], Int(syn.param.receptor[s]), syn.W[s],
                         round(Int, syn.param.delaytime[s] / net.dt)))
        end
    end
    return sort!(list)
end

# Expected list from the fixture edge lists and the BMTK/NEST rules (nsyns only in bkg, n_syns_
# ignored, delay rounded to the nearest step, receptor from the edge type).
function glif_expected_list(fx = GLIF_FX; dt = 0.25, n_types = GLIF_NTYPES)
    expected = Tuple{String,Int,Int,Int,Float32,Int}[]
    v1_port(id) = (a = (id - 100) ÷ n_types + 1; b = (id - 100) % n_types + 1; glif_fixture_v1_port(a, b))
    for (pop, edges, port_of, nsyns_used) in
        (("v1_to_v1", fx.v1, id -> v1_port(id), false), ("lgn_to_v1", fx.lgn, id -> 1, false),
         ("bkg_to_v1", fx.bkg, id -> 1, true))
        for i in eachindex(edges.sources)
            w = pop == "bkg_to_v1" ? Float64(Float32(edges.weights[i])) * edges.nsyns[i] : edges.weights[i]
            steps = floor(Int, edges.delays[i] * (1 / dt) + 0.5)     # NEST: ld_round(ms * steps_per_ms)
            push!(expected, (pop, edges.sources[i], edges.targets[i], port_of(edges.types[i]), Float32(w), steps))
        end
    end
    return sort!(expected)
end

@testset "populations: classes, heterogeneity, kinetics, polarity" begin
    net = glif_import()
    @test keys(net.model.pop) == (:bkg, :class1, :class2, :class3, :lgn)   # 4 node types, 3 classes
    @test net.model.pop.lgn isa SNNModels.Identity
    for (b, ports) in ((1, 2), (2, 3), (3, 2))
        key = Symbol(:class, b)
        pop = net.model.pop[key]
        types = [t for t in 1:GLIF_NTYPES if 1 + (t - 1) % 3 == b]
        ids = [id for id in 0:length(GLIF_FX.type_index)-1 if 1 + (GLIF_FX.type_index[id + 1] - 1) % 3 == b]
        @test pop isa SNNModels.GLIF && pop.N == length(ids)
        @test net.node_map[key] == ("v1", ids)                      # SONATA row order inside the class
        @test glif_level(pop.param) == 3
        # Neuron parameters per neuron: the set of the node type of each neuron.
        for (n, id) in enumerate(ids)
            t = GLIF_FX.type_index[id + 1]
            dyn = glif_fixture_dynamics(1 + (t - 1) % 3; variant = (t - 1) ÷ 3)
            at(x) = x isa Number ? x : x[n]                     # a field equal in all sets stays a scalar
            @test (at(pop.param.C), at(pop.param.gl), at(pop.param.El), at(pop.param.Vt), at(pop.param.Vr),
                   at(pop.param.t_ref)) == Float32.((dyn["C_m"], dyn["g"], dyn["E_L"], dyn["V_th"], dyn["V_reset"], dyn["t_ref"]))
            @test pop.v[n] == Float32(dyn["V_m"])
        end
        types_in_class = length(types)
        @test (pop.param.C isa Indexed) == (types_in_class > 1)
        # Port kinetics are the class's (shared by its types).
        dyn = glif_fixture_dynamics(b)
        @test pop.synapse isa SNNModels.DoubleAlphaCurrentSynapse
        @test pop.synapse.τ[1:2:end] == Float32.(dyn["tau_syn_fast"]) && pop.synapse.τ[2:2:end] == Float32.(dyn["tau_syn_slow"])
        @test size(receptor_matrix(pop), 1) == ports
        # Polarity from the edge weights: port 2 carries the negative weights, the others are excitatory.
        @test pop.synapse.polarity == [p == 2 ? Int8(-1) : Int8(1) for p in 1:ports]
    end
    @test net.model.pop.class1.param.C isa Indexed && length(unique(collect(net.model.pop.class1.param.C))) == 2
end

@testset "synapses: one multi-receptor object per pair, BMTK weights, receptors, delays" begin
    net = glif_import()
    found, expected = glif_synapse_list(net), glif_expected_list()
    @test length(found) == length(expected)
    @test [f[1:4] for f in found] == [e[1:4] for e in expected]
    @test all(isapprox(f[5], e[5]; rtol = 1e-6) for (f, e) in zip(found, expected))
    @test [f[6] for f in found] == [e[6] for e in expected]
    # Objects: 3 x 3 v1 pairs, 3 lgn pairs, 3 bkg pairs; all synapses are multi-receptor ones.
    @test length(net.model.syn) == 9 + 3 + 3
    @test all(s.param isa SNNModels.SpikingSynapseReceptorParameter for s in values(net.model.syn))
    n_edges = length(GLIF_FX.v1.sources) + length(GLIF_FX.lgn.sources) + length(GLIF_FX.bkg.sources)
    @test sum(length(s.W) for s in values(net.model.syn)) == n_edges    # nothing merged, nothing dropped
    # The weights keep their sign: negative on receptor 2 only.
    @test all((f[5] < 0) == (f[4] == 2 && f[1] == "v1_to_v1") for f in found)
    @test net.report["v1_to_v1"]["n_syns_ignored"] && net.report["bkg_to_v1"]["nsyns_column"]
    @test !net.report["v1_to_v1"]["nsyns_column"]
    @test net.report["v1_to_v1"]["edge_type_groups"] == 1
    # Two receptor permutations: the source type that reaches receptor 2 differs between target classes.
    sources_on_2 = Dict(b => Set(1 + (GLIF_FX.type_index[s + 1] - 1) % 3 for (pop, s, t, r, w, d) in found
                                 if pop == "v1_to_v1" && r == 2 && glif_class_of(t) == Symbol(:class, b)) for b in 1:3)
    @test sources_on_2[1] != sources_on_2[2]
end

@testset "LGN pairs with several edges keep every edge" begin
    net = glif_import()
    from_file = Dict{Tuple{Int,Int},Int}()
    for (s, t) in zip(GLIF_FX.lgn.sources, GLIF_FX.lgn.targets)
        from_file[(s, t)] = get(from_file, (s, t), 0) + 1
    end
    @test any(>=(2), values(from_file)) && maximum(values(from_file)) <= 4
    imported = Dict{Tuple{Int,Int},Vector{Tuple{Float32,Int}}}()
    for (pop, s, t, r, w, d) in glif_synapse_list(net)
        pop == "lgn_to_v1" && push!(get!(Vector{Tuple{Float32,Int}}, imported, (s, t)), (w, d))
    end
    @test Dict(k => length(v) for (k, v) in imported) == from_file
    # Separate edges of one pair keep their own weights and their own (rounded) delays: 1.7 ms -> 7 steps, 1.62 ms -> 6.
    multi = [v for v in values(imported) if length(v) >= 2]
    @test any(v -> length(unique(first.(v))) == length(v), multi)
    @test any(v -> length(unique(last.(v))) == 2, multi)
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
        # Every stored delay is a whole number of steps of dt.
        @test all(s -> all(d -> isapprox(d / dt, round(d / dt); atol = 1e-6), s.param.delaytime), values(net.model.syn))
        @test [f[6] for f in glif_synapse_list(net)] == [e[6] for e in glif_expected_list(; dt)]
    end
    # At dt = 0.1 the rounding grid differs from NEST's 0.25: e.g. 1.42 ms is 14 steps = 1.4 ms (NEST: 1.5).
    @test SNNSonata.nest_delay_steps(1.42, 0.1) * 0.1 ≈ 1.4 && SNNSonata.nest_delay_steps(1.42, 0.25) * 0.25 ≈ 1.5
end

@testset "delays: one object, several delays and receptors, exact arrival step" begin
    dt = 0.25f0
    src = Identity(N = 1, name = "src")
    post = GLIF(N = 2, param = GLIFParameter(3), synapse = DoubleAlphaCurrentSynapse(τ_fast = [2.0, 3.0],
                τ_slow = [6.0, 7.0], amp_slow = [0.3, 0.3]), name = "post")
    stim = SpikeTimeStimulusIdentity(src, :g; param = SpikeTimeParameter(Float32[2.0], [1]), name = "stim")
    # One presynaptic neuron, two targets with delays of 3 and 9 steps and receptors 1 and 2 in ONE synapse.
    syn = SpikingSynapse(src, post; i = [1, 2], j = [1, 1], w = [10.0, 10.0], receptor = [1, 2],
                         delaytime = [3dt, 9dt], name = "mixed")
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

@testset "imported delays: LGN and background edge types, arrival steps" begin
    # One spike of lgn node 0 (delays 1.7 and 1.62 ms) and one of bkg node 0 (delay 1.0 ms), at 5 ms.
    dt = 0.25
    spikes = Dict("lgn" => PopulationSpikes([0], [5.0]), "bkg" => PopulationSpikes([0], [5.0]))
    net = glif_import(; dt, spikes)
    lgn = [(t, e) for (t, e, s) in zip(GLIF_FX.lgn.targets, eachindex(GLIF_FX.lgn.targets), GLIF_FX.lgn.sources) if s == 0]
    bkg_targets = Set(GLIF_FX.bkg.targets[GLIF_FX.bkg.sources .== 0])
    only_lgn_edges = [(t, e) for (t, e) in lgn if !(t in bkg_targets)]
    # A target reached by exactly one lgn edge and no bkg edge.
    counts = Dict{Int,Int}(); for (t, _) in only_lgn_edges; counts[t] = get(counts, t, 0) + 1; end
    target = first(sort!([t for (t, c) in counts if c == 1]))
    edge = only(e for (t, e) in only_lgn_edges if t == target)
    lgn_steps = floor(Int, GLIF_FX.lgn.delays[edge] * (1 / dt) + 0.5)
    only_bkg = first(sort!(collect(setdiff(bkg_targets, Set(first.(lgn))))))
    arrival = Dict{Int,Int}()
    where_is = Dict(id => (key, i) for (key, (_, ids)) in net.node_map if key != :lgn && key != :bkg
                    for (i, id) in enumerate(ids))
    for step in 1:60
        sim!(net.model, Float32(dt); dt = Float32(dt))
        for id in (target, only_bkg)
            haskey(arrival, id) && continue
            key, i = where_is[id]
            net.model.pop[key].syn_curr[i] != 0 && (arrival[id] = step)
        end
    end
    ts = 20                                                          # 5.0 ms / 0.25 ms
    @test arrival[target] == ts + lgn_steps + 1
    @test arrival[only_bkg] == ts + 4 + 1                            # 1.0 ms -> 4 steps
end

@testset "run: finite state and spikes" begin
    net = glif_import(; dt = 0.25)
    monitor!(net.model.pop, [:fire])
    sim!(net.model, 200.0; dt = Float32(net.dt))
    keys_ = (:class1, :class2, :class3)
    for key in keys_
        pop = net.model.pop[key]
        @test all(isfinite, pop.v) && all(isfinite, pop.asc) && all(isfinite, pop.syn_curr)
    end
    total = sum(length(t) for key in keys_ for t in SNNModels.spiketimes(net.model.pop[key]))
    @test total > 0
    path = joinpath(mktempdir(), "spikes.h5")
    write_spikes(path, net)
    back = read_spikes(path)["v1"]
    @test length(back.timestamps) == total
    @test all(id -> 0 <= id < 80, back.node_ids)
end

# ---------------------------------------------------------------------------------------
# Grouping, merging, reference
# ---------------------------------------------------------------------------------------

@testset "edge types that differ beyond weight, delay and receptor are not merged" begin
    dir = mktempdir()
    fx = write_glif_psc_network(dir; n_types = 4, classes = :by_base, variants = true, lgn_multi = true)
    vars = JSON.parsefile(fx.variables)
    same = glif_import(fx, vars)
    @test same.report["lgn_to_v1"]["edge_type_groups"] == 1
    # The second LGN edge type gets a synaptic property the first has not: two groups, two objects per pair.
    write_json(joinpath(dir, "components", "synaptic_models", "lgn_rec2.json"),
               Dict("receptor_type" => 1, "tau_psc" => 3.0))
    split_net = glif_import(fx, vars)
    @test split_net.report["lgn_to_v1"]["edge_type_groups"] == 2
    lgn_objects = [String(k) for k in keys(split_net.model.syn) if startswith(String(k), "lgn_to_v1")]
    @test length(lgn_objects) == 2 * 3 && count(endswith("__g1"), lgn_objects) == 3 && count(endswith("__g2"), lgn_objects) == 3
    n_second = count(==(101), fx.lgn.types)
    @test n_second > 0
    @test sum(length(split_net.model.syn[Symbol(k)].W) for k in lgn_objects if endswith(k, "__g2")) == n_second
    @test sum(length(split_net.model.syn[Symbol(k)].W) for k in lgn_objects) == length(fx.lgn.sources)
    # A different synapse model (plasticity) is refused, not merged.
    write_lines(joinpath(dir, "network", "lgn_v1_edge_types.csv"),
                ["edge_type_id target_query source_query delay dynamics_params model_template",
                 "100 * * 1.7 rec1.json static_synapse", "101 * * 1.62 lgn_rec2.json stdp_synapse"])
    @test throws_with(() -> glif_import(fx, vars), "stdp_synapse")
end

@testset "weight functions: explicit mapping, per-edge syn_weight beats the type column" begin
    dir = mktempdir()
    fx = write_glif_psc_network(dir; n_types = 3)
    vars = JSON.parsefile(fx.variables)
    # The real small_nll files: a weight_function name BMTK does not know and a syn_weight column in the
    # edge-types table that differs from the per-edge dataset.
    csv(name, wf) = write_lines(joinpath(dir, "network", "bkg_v1_edge_types.csv"),
                                ["edge_type_id target_query source_query delay dynamics_params model_template weight_function syn_weight",
                                 "100 * * 1.0 rec1.json static_synapse $wf 9.8125"])
    bkg_weights(net) = sort!([f[5] for f in glif_synapse_list(net) if f[1] == "bkg_to_v1"])
    per_edge = sort!(Float32.(fx.bkg.weights))
    with_nsyns = sort!(Float32.(Float64.(Float32.(fx.bkg.weights)) .* fx.bkg.nsyns))

    csv("x", "weight_function_bkg")
    err = try; glif_import(fx, vars); nothing; catch e; e; end
    @test err isa ArgumentError && occursin("weight_function_bkg", err.msg) &&
          occursin("weight_functions = Dict(\"weight_function_bkg\" => :syn_weight)", err.msg)
    # Mapped to the per-edge syn_weight while nsyns is not 1: refused, a multiplicity would be lost silently.
    @test throws_with(() -> glif_import(fx, vars; weight_functions = Dict("weight_function_bkg" => :syn_weight)), "nsyns")
    # Mapped to the product, and the built-in names mean the product.
    @test bkg_weights(glif_import(fx, vars; weight_functions = Dict("weight_function_bkg" => :syn_weight_nsyns))) == with_nsyns
    csv("x", "default_weight_fnc")
    @test bkg_weights(glif_import(fx, vars)) == with_nsyns
    csv("x", "weight_function_bkg")
    # nsyns equal to 1 everywhere (as in small_nll): mapped to :syn_weight, the dataset wins over the type column 9.8125.
    h5open(joinpath(dir, "network", "bkg_v1_edges.h5"), "r+") do file
        ds = file["edges/bkg_to_v1/0/nsyns"]
        ds[:] = ones(eltype(ds), length(ds))
    end
    net = glif_import(fx, vars; weight_functions = Dict("weight_function_bkg" => :syn_weight))
    @test bkg_weights(net) == per_edge && !any(==(9.8125f0), bkg_weights(net))
    # An unknown rule symbol is refused.
    csv("x", "weight_function_bkg")
    @test throws_with(() -> glif_import(fx, vars; weight_functions = Dict("weight_function_bkg" => :nsyns)), "must be one of")

    # Precedence on a hand-built population: the dataset of the edge's group, else the type column.
    pop = SNNSonata.EdgePopulation("e", "a", "b", [0, 1, 2], [0, 0, 0], [1, 1, 1], [0, 0, 1], [0, 1, 0],
                                   Dict(0 => Dict{String,Vector}("syn_weight" => [2.5, -3.0])),
                                   Dict(1 => Dict("syn_weight" => "9.8125")))
    number = SNNSonata._edge_number(pop, "syn_weight")
    @test [SNNSonata._edge_value(number, pop, e) for e in 1:3] == [2.5, -3.0, 9.8125]   # group 1 has no dataset
end

@testset "edge types with distinct synaptic files and irrelevant keys give one object per pair" begin
    dir = mktempdir()
    fx = write_glif_psc_network(dir; n_types = 6, classes = :by_base, variants = true, rich_synaptic = true)
    vars = JSON.parsefile(fx.variables)
    rich = Dict("weight_function_recurrent" => :syn_weight)
    net = glif_import(fx, vars; weight_functions = rich)
    # 36 v1 edge types with their own files, delay/weight keys and descriptive columns -> 3 x 3 class pairs.
    @test net.report["v1_to_v1"]["edge_type_groups"] == 1
    @test count(k -> startswith(String(k), "v1_to_v1"), keys(net.model.syn)) == 9
    @test length(net.model.syn) == 9 + 3 + 3
    @test net.report["v1_to_v1"]["ignored_edge_type_columns"] ==
          ["PSP_correction", "PSP_lognorm_scale", "PSP_lognorm_shape", "pop_descr"]
    # The per-edge delay and weight keys of the files do not change the result: same as the plain files.
    fx2 = write_glif_psc_network(mktempdir(); n_types = 6, classes = :by_base, variants = true)
    plain = glif_import(fx2, JSON.parsefile(fx2.variables))
    @test glif_synapse_list(net) == glif_synapse_list(plain)
    # An entry that could change the dynamics (a plasticity-like key) still splits the group.
    write_json(joinpath(dir, "components", "synaptic_models", "syn_v1_100.json"),
               Dict("receptor_type" => glif_fixture_v1_port(1, 1), "tau_fac" => 100.0))
    split_net = glif_import(fx, vars; weight_functions = rich)
    @test split_net.report["v1_to_v1"]["edge_type_groups"] == 2
end

@testset "class merging: map, refusal of incompatible types" begin
    dir = mktempdir()
    fx = write_glif_psc_network(dir; n_types = 4, classes = :per_type, variants = true, n_v1 = 40)
    vars = JSON.parsefile(fx.variables)
    # Without merge map every node type is its own class; with the map types 100 and 103 (same
    # kinetics) are one class.
    separate = glif_import(fx, vars)
    @test keys(separate.model.pop) == (:bkg, :class100, :class101, :class102, :class103, :lgn)
    merged = glif_import(fx, vars; merge_classes = Dict("class100" => "A", "class103" => "A"))
    @test keys(merged.model.pop) == (:A, :bkg, :class101, :class102, :lgn)
    @test merged.model.pop.A.N == separate.model.pop.class100.N + separate.model.pop.class103.N
    @test sum(length(s.W) for s in values(merged.model.syn)) == sum(length(s.W) for s in values(separate.model.syn))
    # Types 100 and 101 have different port kinetics (and numbers of ports): refused.
    @test throws_with(() -> glif_import(fx, vars; merge_classes = Dict("class100" => "A", "class101" => "A")),
                      "cannot be merged")
    # Different kinetics with the same number of ports is refused too.
    dyn_file = joinpath(dir, "components", "cell_models", "type103_glif_lif_asc_config.json")
    changed = JSON.parsefile(dyn_file); changed["tau_syn_slow"][1] += 1.0
    write_json(dyn_file, changed)
    @test throws_with(() -> glif_import(fx, vars; merge_classes = Dict("class100" => "A", "class103" => "A")),
                      "different tau_slow")
    # The class column is a keyword: a missing column makes every type its own class.
    nocolumn = glif_import(fx, vars; class_column = "no_such_column")
    @test length(keys(nocolumn.model.pop)) == 6
end

# The merged network equals one assembled by hand from the fixture edge lists with the SNNModels
# API alone (GLIF with `GLIFParameter(sets, index)`, a DoubleAlphaCurrentSynapse, one SpikingSynapse
# per pair): the same state and spikes, bit for bit, after 200 ms.
function glif_reference_network(fx, vars; dt = 0.25, n_types = GLIF_NTYPES)
    spikes = Dict("lgn" => read_spikes(fx.lgn_spikes)["lgn"], "bkg" => read_spikes(fx.bkg_spikes)["bkg"])
    pops = Dict{Symbol,Any}()
    local_of = Dict{Int,Tuple{Symbol,Int}}()
    for b in 1:3
        key = Symbol(:class, b)
        ids = [id for id in 0:length(fx.type_index)-1 if 1 + (fx.type_index[id + 1] - 1) % 3 == b]
        types = [t for t in 1:n_types if 1 + (t - 1) % 3 == b]
        dyns = [glif_fixture_dynamics(b; variant = (t - 1) ÷ 3) for t in types]
        sets = [glif_parameter_from_nest(d; FT = Float32) for d in dyns]
        index = [findfirst(==(fx.type_index[id + 1]), types) for id in ids]
        dyn = glif_fixture_dynamics(b)
        polarity = [p == 2 ? :inh : :exc for p in 1:length(dyn["amp_slow"])]
        synapse = DoubleAlphaCurrentSynapse(; τ_fast = dyn["tau_syn_fast"], τ_slow = dyn["tau_syn_slow"],
                                            amp_slow = dyn["amp_slow"], polarity, VFT = Vector{Float32})
        pop = GLIF(N = length(ids), param = GLIFParameter(sets, index), synapse = synapse,
                   VFT = Vector{Float32}, name = String(key))
        for (n, set) in enumerate(index)
            pop.v[n] = Float32(dyns[set]["V_m"])
        end
        pops[key] = pop
        for (n, id) in enumerate(ids)
            local_of[id] = (key, n)
        end
    end
    pops[:lgn] = Identity(N = 20, name = "lgn")
    pops[:bkg] = Identity(N = 5, name = "bkg")
    syns = Dict{Symbol,Any}()
    v1_port(id) = (a = (id - 100) ÷ n_types + 1; b = (id - 100) % n_types + 1; glif_fixture_v1_port(a, b))
    for (pop, edges, pre_pop, port_of, factor) in
        (("v1_to_v1", fx.v1, :v1, v1_port, nothing), ("lgn_to_v1", fx.lgn, :lgn, id -> 1, nothing),
         ("bkg_to_v1", fx.bkg, :bkg, id -> 1, :nsyns))
        pre_key(id) = pre_pop == :v1 ? local_of[id][1] : pre_pop
        pre_local(id) = pre_pop == :v1 ? local_of[id][2] : id + 1
        for pk in (pre_pop == :v1 ? (:class1, :class2, :class3) : (pre_pop,)), tk in (:class1, :class2, :class3)
            sel = [e for e in eachindex(edges.sources) if pre_key(edges.sources[e]) == pk && local_of[edges.targets[e]][1] == tk]
            isempty(sel) && continue
            w = [factor === :nsyns ? Float64(Float32(edges.weights[e])) * edges.nsyns[e] : edges.weights[e] for e in sel]
            name = Symbol(pop, "__", pk, "__", tk)
            syns[name] = SpikingSynapse(pops[pk], pops[tk]; i = [local_of[edges.targets[e]][2] for e in sel],
                                        j = [pre_local(edges.sources[e]) for e in sel], w = Float32.(w),
                                        receptor = [port_of(edges.types[e]) for e in sel],
                                        delaytime = [floor(Int, edges.delays[e] * (1 / dt) + 0.5) * dt for e in sel],
                                        name = String(name))
        end
    end
    stims = Dict{Symbol,Any}()
    for (name, data) in spikes
        order = sortperm(data.timestamps; alg = Base.Sort.DEFAULT_STABLE)
        stims[Symbol(name, "_input")] = SpikeTimeStimulusIdentity(pops[Symbol(name)], :g;
            param = SpikeTimeParameter(; spiketimes = Float32.(data.timestamps[order]),
                                       neurons = Int.(data.node_ids[order]) .+ 1), name = name * "_input")
    end
    return compose(pops, syns, stims; name = "reference", silent = true)
end

@testset "merged import equals a network assembled by hand from the edge lists" begin
    net = glif_import()
    ref = glif_reference_network(GLIF_FX, GLIF_VARS)
    @test keys(ref.syn) == keys(net.model.syn) || sort(collect(keys(ref.syn))) == sort(collect(keys(net.model.syn)))
    for model in (net.model, ref)
        monitor!(model.pop, [:fire])
        sim!(model, 200.0; dt = 0.25f0)
    end
    total = 0
    for key in (:class1, :class2, :class3)
        a, b = net.model.pop[key], ref.pop[key]
        @test a.v == b.v && a.asc == b.asc && a.syn_curr == b.syn_curr && a.θ == b.θ
        @test SNNModels.spiketimes(a) == SNNModels.spiketimes(b)
        total += sum(length, SNNModels.spiketimes(a))
    end
    @test total > 0
end

# ---------------------------------------------------------------------------------------
# Single-neuron checks against closed forms
# ---------------------------------------------------------------------------------------

# One GLIF neuron of fixture type `index` with synaptic port 1 driven by one input spike at
# `t_in` (ms) through a connection of weight `w` pA and delay `d_steps` steps. Returns the
# recorded synaptic current (pA, depolarising positive), the membrane potential and the type.
function glif_single_response(index; dt, t_in, d_steps, w = 100.0, nsteps)
    dyn = glif_fixture_dynamics(index)
    spec = SNNSonata._glif_type_spec(dyn, "test")
    glif = SNNSonata._glif_class([spec], ["1"], [1], nothing, "test")
    post = GLIF(N = 1, param = glif.param, synapse = glif.synapse, VFT = Vector{Float32}, name = "post")
    post.v .= Float32(dyn["V_m"])
    src = Identity(N = 1, name = "src")
    stim = SpikeTimeStimulusIdentity(src, :g; param = SpikeTimeParameter(Float32[t_in], [1]), name = "stim")
    syn = SpikingSynapse(src, post; i = [1], j = [1], w = [w], receptor = 1, delaytime = [d_steps * dt], name = "syn")
    model = compose(; src, post, syn, stim, silent = true)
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
        glif = SNNSonata._glif_class([SNNSonata._glif_type_spec(dyn, "test")], ["1"], [1], nothing, "test")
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
# Errors, config forms
# ---------------------------------------------------------------------------------------

@testset "receptor array errors" begin
    where = "test"
    dyn = glif_fixture_dynamics(1)
    @test throws_with(() -> SNNSonata._glif_type_spec(merge(dyn, Dict("amp_slow" => [0.3])), where), "same")
    @test throws_with(() -> SNNSonata._glif_type_spec(merge(dyn, Dict("amp_slow" => [0.3, 0.0])), where), "slow synaptic amplitudes")
    @test throws_with(() -> SNNSonata._glif_type_spec(merge(dyn, Dict("tau_syn_fast" => [2.0, -1.0])), where), "strictly positive")
    # NEST defaults for absent arrays: one port, tau 2 and 6 ms, amp_slow 0.3.
    bare = SNNSonata._glif_type_spec(Dict{String,Any}(), where)
    @test SNNSonata.n_ports(bare) == 1 && bare.tau_fast == [2.0] && bare.tau_slow == [6.0] && bare.amp_slow == [0.3]
    # Without the ASC flag NEST (and the importer) has no after-spike currents.
    flagless = SNNSonata._glif_type_spec(Dict{String,Any}("asc_amps" => [-1.0, -2.0]), where)
    @test !flagless.param.after_spike_currents
    # Types with different level flags do not merge.
    with_asc = SNNSonata._glif_type_spec(dyn, where)
    @test throws_with(() -> SNNSonata._glif_class([with_asc, flagless], ["a", "b"], [1, 2], nothing, where), "cannot be merged")
end

@testset "port out of range, multapse kept, delay below one step" begin
    # A copy of the fixture whose first v1 edge type points to receptor 3 of a 2-port target.
    dir = mktempdir()
    fx = write_glif_psc_network(dir)
    write_json(joinpath(dir, "components", "synaptic_models", "rec1.json"), Dict("receptor_type" => 3))
    @test throws_with(() -> import_bmtk_config(fx.config; class_column = "pop_name", variables = JSON.parsefile(fx.variables)), "ports")

    # A repeated edge stays a separate synapse (nothing is merged): the file count.
    dir = mktempdir()
    fx = write_glif_psc_network(dir; multapse = true)
    net = quiet(() -> import_bmtk_config(fx.config; dt = 0.25, class_column = "pop_name", variables = JSON.parsefile(fx.variables)))
    @test sum(length(s.W) for s in values(net.model.syn)) ==
          length(fx.v1.sources) + length(fx.lgn.sources) + length(fx.bkg.sources)

    # A delay that rounds to zero steps is refused (NEST BadDelay).
    @test throws_with(() -> quiet(() -> import_bmtk_config(GLIF_FX.config; dt = 3.0, class_column = "pop_name", variables = GLIF_VARS)),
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
        GLIF_FX.config; dt = 0.3, class_column = "pop_name", variables = GLIF_VARS)
end

# ---------------------------------------------------------------------------------------
# Import descriptor (<circuit>.snn.yaml)
# ---------------------------------------------------------------------------------------

# Descriptor text of the fixture. `merge` is the nodes.v1.merge text, `bkg_multiply` the nsyns rule of bkg_to_v1.
# YAML anchors and merge keys are used on purpose.
function glif_descriptor_text(; group_by = "[model_template]", merge = "{}", bkg_multiply = true,
                              bkg_format = "sonata_spikes", ignore_v1 = "[weight_function_recurrent]", refractory = "round")
    return """
    nodes:
      v1: {model: glif_psc_double_alpha, population_by: pop_name, merge: $merge, parameters_from: dynamics_params, refractory_rounding: $refractory}
      lgn: {model: spike_source}
      bkg: {model: spike_source}
    edges:
      v1_to_v1: &glif_edges
        synapse: double_alpha_current
        receptor: {from: dynamics_params, key: receptor_type, base: 1}
        weight: {column: syn_weight, per_edge_overrides_type: true, multiply_by_nsyns: false}
        delay: {column: delay, rounding: nest_nearest}
        group_by: $group_by
        ignore_weight_function: $ignore_v1
      lgn_to_v1: {<<: *glif_edges, ignore_weight_function: [], keep_multi_edges: true}
      bkg_to_v1:
        <<: *glif_edges
        ignore_weight_function: []
        weight: {column: syn_weight, multiply_by_nsyns: $bkg_multiply}
    inputs:
      lgn: {format: sonata_spikes}
      bkg: {format: $bkg_format}
    simulation: {dt: 0.5, neurons_per_thread: auto}
    """
end

function glif_descriptor(dir; kwargs...)
    path = joinpath(dir, "fixture.snn.yaml")
    write(path, glif_descriptor_text(; kwargs...))
    return path
end

@testset "descriptor: whitelist grouping, anchors, one object per pair" begin
    dir = mktempdir()
    fx = write_glif_psc_network(dir; n_types = 6, classes = :by_base, variants = true, rich_synaptic = true)
    vars = JSON.parsefile(fx.variables)
    path = glif_descriptor(dir)
    d = read_descriptor(path)
    @test d.dt == 0.5 && d.neurons_per_thread === :auto
    @test d.edges["lgn_to_v1"].keep_multi_edges && d.edges["lgn_to_v1"].group_by == ["model_template"]   # merge key
    @test d.edges["bkg_to_v1"].multiply_by_nsyns && !d.edges["v1_to_v1"].multiply_by_nsyns
    @test d.edges["lgn_to_v1"].weight_column == "syn_weight" && d.edges["lgn_to_v1"].receptor_base == 1

    # No weight_functions keyword: the descriptor lists the function names. PSP_* columns differ in all 36 edge types.
    circuit = read_circuit(fx.config; variables = vars)
    logger = Test.TestLogger()
    net = Base.CoreLogging.with_logger(logger) do
        build_network(circuit; descriptor = path)
    end
    @test net.dt == 0.5                                           # simulation.dt of the descriptor
    @test net.report["v1_to_v1"]["edge_type_groups"] == 1
    @test length(net.model.syn) == 9 + 3 + 3
    warned = [string(r.message) for r in logger.logs if r.level == Base.CoreLogging.Warn]
    @test count(m -> occursin("PSP_correction, PSP_lognorm_scale, PSP_lognorm_shape, pop_descr", m) &&
                     occursin("v1_to_v1", m), warned) == 1
    @test !any(m -> occursin("no import descriptor", m), warned)
    # The same synapses as the keyword path.
    via_keywords = glif_import(fx, vars; dt = 0.5, weight_functions = Dict("weight_function_recurrent" => :syn_weight))
    @test glif_synapse_list(net) == glif_synapse_list(via_keywords)
    # Listing a column in group_by splits on it.
    split = quiet(() -> build_network(circuit; descriptor = glif_descriptor(mktempdir(); group_by = "[model_template, PSP_correction]")))
    @test split.report["v1_to_v1"]["edge_type_groups"] == 36
    # A weight function that the descriptor does not list is an error that names the descriptor key.
    @test throws_with(() -> quiet(() -> build_network(circuit; descriptor = glif_descriptor(mktempdir(); ignore_v1 = "[]"))),
                      "ignore_weight_function")
    # Without a descriptor the conservative default applies, with a warning.
    logger = Test.TestLogger()
    Base.CoreLogging.with_logger(logger) do
        build_network(circuit; class_column = "pop_name", weight_functions = Dict("weight_function_recurrent" => :syn_weight))
    end
    @test any(r -> occursin("no import descriptor", string(r.message)), logger.logs)
    # The dt keyword overrides the descriptor.
    @test quiet(() -> build_network(circuit; descriptor = path, dt = 0.25)).dt == 0.25
end

@testset "descriptor: node merge, nsyns rule, input formats, find_descriptor" begin
    dir = mktempdir()
    fx = write_glif_psc_network(dir; n_types = 4, classes = :per_type, variants = true, n_v1 = 40)
    vars = JSON.parsefile(fx.variables)
    circuit = read_circuit(fx.config; variables = vars)
    merged = quiet(() -> build_network(circuit; descriptor = glif_descriptor(mktempdir();
                                       merge = "{A: [class100, class103]}", ignore_v1 = "[]")))
    @test keys(merged.model.pop) == (:A, :bkg, :class101, :class102, :lgn)
    # nsyns present in bkg while the rule does not multiply: error, not a silent loss.
    @test throws_with(() -> quiet(() -> build_network(circuit; descriptor = glif_descriptor(mktempdir(); bkg_multiply = false,
                                                                                            ignore_v1 = "[]"))), "nsyns")
    # A spike file of the wrong format is refused.
    @test throws_with(() -> quiet(() -> build_network(circuit; descriptor = glif_descriptor(mktempdir(); bkg_format = "bmtk_legacy_spikes",
                                                                                            ignore_v1 = "[]"))), "legacy")
    # An edge population missing from the descriptor, and a descriptor name that is not in the circuit.
    text = replace(glif_descriptor_text(ignore_v1 = "[]"), "  bkg_to_v1:" => "  bkg_to_v1x:")
    bad = joinpath(mktempdir(), "bad.snn.yaml")
    write(bad, text)
    @test throws_with(() -> quiet(() -> build_network(circuit; descriptor = bad)), "bkg_to_v1x")
    # find_descriptor: <config without .json>.snn.yaml.
    @test find_descriptor(fx.config) === nothing
    alongside = replace(fx.config, r"\.json$" => ".snn.yaml")
    write(alongside, glif_descriptor_text(ignore_v1 = "[]"))
    @test find_descriptor(fx.config) == alongside
    # read_spikes layout assertion.
    spikes_file = joinpath(dir, "inputs", "lgn", "spikes.h5")
    @test throws_with(() -> read_spikes(spikes_file; layout = :bmtk_legacy), "bmtk_legacy_spikes")
    @test read_spikes(spikes_file; layout = :sonata)["lgn"] isa PopulationSpikes
end

@testset "descriptor: strict schema" begin
    base = glif_descriptor_text()
    parsed(text) = SNNSonata.parse_descriptor(SNNSonata.YAML.load(text))
    @test parsed(base) isa SnnDescriptor
    err(text, needle) = @test throws_with(() -> parsed(text), needle)
    err(replace(base, "synapse: double_alpha_current" => "synapse: double_alpha_current\n    wieght_typo: 1"), "wieght_typo")
    err(replace(base, r"\n *synapse: double_alpha_current" => ""), "synapse")                       # required key
    err(replace(base, "multiply_by_nsyns: false" => "multiply_by_nsyns: maybe"), "multiply_by_nsyns")
    err(replace(base, "model: spike_source" => "model: izhikevich"), "model")
    err(replace(base, "rounding: nest_nearest" => "rounding: floor"), "rounding")
    err(replace(base, "format: sonata_spikes" => "format: csv"), "format")
    err(replace(base, "neurons_per_thread: auto" => "neurons_per_thread: many"), "neurons_per_thread")
    err(replace(base, "keep_multi_edges: true" => "keep_multi_edges: false"), "keep_multi_edges")
    err(replace(base, "base: 1" => "base: 2"), "base")
    err("edges: 3", "edges")
    err("nodes: {}", "edges")                                                                   # required top-level key
    err(replace(base, "inputs:\n  lgn: {format: sonata_spikes}" => "inputs:\n  v1: {format: sonata_spikes}"), "spike_source")
    @test throws_with(() -> read_descriptor(joinpath(mktempdir(), "missing.snn.yaml")), "not found")
end

@testset "refractory steps: NEST count, ceil option of the descriptor" begin
    # NEST 3.6: Time(Time::ms(t_ref)).get_steps(): integer 1 us tics, ceil to steps. Expected counts by hand.
    expected = Dict((2.0, 0.25) => 8, (2.1, 0.25) => 9, (2.4, 0.25) => 10, (3.0, 0.25) => 12,
                    (2.0, 0.1) => 20, (2.1, 0.1) => 21, (2.4, 0.1) => 24, (3.0, 0.1) => 30)
    for ((t, dt), n) in expected
        @test SNNSonata.nest_refractory_steps(t, dt) == n
        shifted = SNNSonata.nest_refractory_ms(t, dt)
        @test shifted ≈ n * dt
        # What SNNModels counts for the shifted value, in the Float32 of the parameter and of sim!.
        nabs = SNNModels._glif_coeffs_values(100.0, 5.0, -70.0, -50.0, -70.0, Float32(shifted), 0.0, 0.0, 0.0, 0.0, 0.0,
                                             0.0, false, false, Float32(dt), Float32).nabs
        @test nabs == n
    end
    # Float edge cases: 2.1/0.3 = 7.000000000000001 (a floating-point ceil gives 8, NEST 7); 8.0000001 and 7.9999999 steps.
    @test ceil(2.1 / 0.3) == 8 && SNNSonata.nest_refractory_steps(2.1, 0.3) == 7
    @test SNNSonata.nest_refractory_steps(2.7, 0.3) == 9
    @test SNNSonata.nest_refractory_steps(2.0000001, 0.25) == 8
    @test SNNSonata.nest_refractory_steps(1.9999999, 0.25) == 8

    # Importer: default keeps t_ref and warns; `refractory_rounding: ceil` shifts it and the warning is gone.
    dir = mktempdir()
    fx = write_glif_psc_network(dir; n_types = 3, classes = :by_base, variants = false)
    vars = JSON.parsefile(fx.variables)
    circuit = read_circuit(fx.config; variables = vars)
    d_round = joinpath(mktempdir(), "r.snn.yaml"); write(d_round, glif_descriptor_text(ignore_v1 = "[]"))
    d_ceil = joinpath(mktempdir(), "c.snn.yaml"); write(d_ceil, glif_descriptor_text(ignore_v1 = "[]", refractory = "ceil"))
    logger = Test.TestLogger()
    plain = Base.CoreLogging.with_logger(() -> build_network(circuit; descriptor = d_round, dt = 0.3), logger)
    @test any(r -> occursin("ceil(t_ref/dt)", string(r.message)) && occursin("refractory_rounding", string(r.message)), logger.logs)
    logger = Test.TestLogger()
    shifted = Base.CoreLogging.with_logger(() -> build_network(circuit; descriptor = d_ceil, dt = 0.3), logger)
    @test !any(r -> occursin("ceil(t_ref/dt)", string(r.message)), logger.logs)
    at(x, i) = x isa AbstractVector ? x[i] : x
    for key in (:class1, :class2, :class3)
        t_nominal = Float64(at(plain.model.pop[key].param.t_ref, 1))
        t_shifted = Float64(at(shifted.model.pop[key].param.t_ref, 1))
        @test t_shifted ≈ SNNSonata.nest_refractory_ms(t_nominal, 0.3) atol = 1e-5
        @test round(Int, t_shifted / 0.3) == SNNSonata.nest_refractory_steps(t_nominal, 0.3)
    end
    # Only glif nodes take the key; a bad value is an error.
    text = glif_descriptor_text(refractory = "floor")
    @test throws_with(() -> SNNSonata.parse_descriptor(SNNSonata.YAML.load(text)), "refractory_rounding")
end

@testset "run script: single-thread auto tuning is skipped, JSON has no NaN" begin
    script = joinpath(@__DIR__, "..", "examples", "run_import.jl")
    m = Module(:SmallNll)
    Core.eval(m, :(const RUN_IMPORT_NO_MAIN = true))
    Base.include(m, script)
    # One thread: no tuning (the tuner would return NaN), threading off, recorded.
    result = Dict{String,Any}()
    net = glif_import()
    SNNModels.set_neurons_per_thread!(512)
    m.apply_neurons_per_thread!(result, net.model, "auto", 1)
    @test result["neurons_per_thread_tuning"] == "skipped: single thread"
    @test SNNModels.neurons_per_thread() == 0
    # The tuner's own single-thread table has NaN: the writer turns it into null.
    table = Dict("rows" => [Dict("us_per_step" => NaN, "speedup" => Inf, "n" => 1)], "x" => NaN32)
    text = JSON.json(m.json_safe(table))
    @test occursin("\"us_per_step\":null", text) && occursin("\"speedup\":null", text) && occursin("\"x\":null", text)
    SNNModels.set_neurons_per_thread!(0)
end

@testset "no dataset defaults: classes need an explicit column" begin
    dir = mktempdir()
    fx = write_glif_psc_network(dir; n_types = 4, classes = :by_base, variants = true, n_v1 = 40)
    circuit = read_circuit(fx.config; variables = JSON.parsefile(fx.variables))
    # Without class_column (and without a descriptor) every node type is a class of its own.
    net = quiet(() -> build_network(circuit))
    @test keys(net.model.pop) == (:bkg, :lgn, :v1_100, :v1_101, :v1_102, :v1_103)
    # merge_classes without a column to merge on is an error, not a silent guess.
    @test throws_with(() -> quiet(() -> build_network(circuit; merge_classes = Dict("class1" => "A"))), "class_column")
    # A descriptor merge needs population_by.
    text = replace(glif_descriptor_text(merge = "{A: [class1, class2]}"), "population_by: pop_name, " => "")
    @test throws_with(() -> SNNSonata.parse_descriptor(SNNSonata.YAML.load(text)), "population_by")
end

@testset "shipped descriptor examples/small_nll/small_nll.snn.yaml parses" begin
    path = joinpath(@__DIR__, "..", "examples", "small_nll", "small_nll.snn.yaml")
    d = read_descriptor(path)
    @test sort!(collect(keys(d.nodes))) == ["bkg", "lgn", "v1"]
    @test d.nodes["v1"].population_by == "pop_name"
    @test d.nodes["v1"].merge == Dict(label => "L4_Exc" for label in ("e4Nr5a1", "e4Rorb", "e4Scnn1a", "e4other"))
    @test d.nodes["v1"].refractory_rounding == "round" && d.nodes["lgn"].model == "spike_source"
    @test sort!(collect(keys(d.edges))) == ["bkg_to_v1", "lgn_to_v1", "v1_to_v1"]
    e = d.edges["v1_to_v1"]
    @test e.group_by == ["model_template"] && !e.multiply_by_nsyns && e.receptor_base == 1 && e.rounding == "nest_nearest"
    @test d.edges["lgn_to_v1"].ignore_weight_function == ["weight_function_lgn"] && d.edges["lgn_to_v1"].keep_multi_edges
    @test d.edges["bkg_to_v1"].group_by == ["model_template"]                      # inherited through the merge key
    @test d.inputs == Dict("lgn" => "sonata_spikes", "bkg" => "bmtk_legacy_spikes")
    @test d.dt == 0.25 && d.neurons_per_thread === :auto
    @test d.analysis.population == "v1" && d.analysis.core_columns == ["x", "z"] &&
          d.analysis.core_radius == 100.0 && d.analysis.transient == 500.0
    # The analysis block is strict.
    bad(text) = SNNSonata.parse_descriptor(SNNSonata.YAML.load(text))
    base = glif_descriptor_text()
    @test bad(base * "analysis: {population: v1, core: {columns: [x], radius: 5}, transient: 10}").analysis.core_radius == 5.0
    @test throws_with(() -> bad(base * "analysis: {pop: v1}"), "pop")
    @test throws_with(() -> bad(base * "analysis: {core: {columns: [x]}}"), "radius")
    @test throws_with(() -> bad(base * "analysis: {core: {columns: [x], radius: -1}}"), "radius")
end

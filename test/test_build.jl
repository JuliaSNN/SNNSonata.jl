# Tests of build_network on the small hand-written circuit.

using SNNModels
using HDF5
using JSON
using Random
using SparseArrays

# Every synapse of the model as SONATA (source id, target id) => (signed weight, delay).
# Weights on :gaba are given back their negative sign
# (the builder makes inhibitory weights positive).
function synapse_table(net)
    table = Dict{Tuple{Int,Int},Tuple{Float64,Float64}}()
    pops = net.model.pop
    for syn in values(net.model.syn)
        pre = only(k for k in keys(pops) if pops[k].id == syn.targets[:pre])
        post = only(k for k in keys(pops) if pops[k].id == syn.targets[:post])
        sign = syn.targets[:sym] == :gaba ? -1.0 : 1.0
        delays = syn.param isa SNNModels.SpikingSynapseDelayParameter ? syn.param.delaytime : [NaN]
        for j in 1:length(syn.colptr)-1, s in syn.colptr[j]:syn.colptr[j+1]-1
            src = net.node_map[pre][2][j]
            tgt = net.node_map[post][2][syn.I[s]]
            d = length(delays) == 1 ? delays[1] : delays[s]
            table[(src, tgt)] = (sign * syn.W[s], d)
        end
    end
    return table
end

expected_table(edges) = Dict((e[1], e[2]) => (Float64(e[3]), Float64(e[4])) for e in edges)

@testset "populations and node map" begin
    sim = write_small_circuit(mktempdir())
    net = quiet_build(sim)
    @test net isa SonataNetwork
    @test occursin("populations", sprint(show, net))

    # cortex has two node types: one IF per type; input is virtual: an Identity.
    @test keys(net.model.pop) == (:cortex_100, :cortex_101, :input)
    @test net.model.pop.cortex_100 isa SNNModels.IF && net.model.pop.cortex_100.N == 3
    @test net.model.pop.input isa SNNModels.Identity && net.model.pop.input.N == 3
    @test net.node_map[:cortex_100] == ("cortex", [0, 2, 4])
    @test net.node_map[:cortex_101] == ("cortex", [1, 3])
    @test net.node_map[:input] == ("input", [0, 1, 2])

    # Template parameters (nest:iaf_psc_exp, files exc.json / inh.json).
    @test net.model.pop.cortex_100.param.Vt == -50 && net.model.pop.cortex_101.param.Vt == -52
    @test net.model.pop.cortex_101.spike.τabs == 1

    # dt and tstop from the simulation config.
    @test net.dt == 0.1 && net.tstop == 100.0
    @test quiet_build(sim; dt = 0.05).dt == 0.05
end

@testset "synapses: CSC order, weights, delays, receptors" begin
    sim = write_small_circuit(mktempdir())
    net = quiet_build(sim)

    # Each edge population splits into blocks (pre key, post key, receptor).
    syn_keys = keys(net.model.syn)
    @test :cortex_to_cortex__cortex_101__cortex_100__glu in syn_keys
    @test :cortex_to_cortex__cortex_101__cortex_100__gaba in syn_keys
    @test :input_to_cortex__input__cortex_100__glu in syn_keys

    # Negative weights go to :gaba with |w|.
    s = net.model.syn.cortex_to_cortex__cortex_101__cortex_100__gaba
    @test s.targets[:sym] == :gaba && all(>(0), s.W)

    # A delay common to a block is stored once.
    s = net.model.syn.input_to_cortex__input__cortex_100__glu
    @test s.param.delaytime == [1.0f0]

    # CSC is sorted and delays follow the weights (block with two synapses: SONATA edges
    # 0 -> 1 (w 3.0, d 1.0) and 2 -> 1 (w 1.0, d 2.5), one per presynaptic column).
    s = net.model.syn.cortex_to_cortex__cortex_100__cortex_101__glu
    @test issorted(s.I[s.colptr[1]:s.colptr[2]-1])
    @test s.W == Float32[3.0, 1.0]
    @test s.param.delaytime == Float32[1.0, 2.5]
end

@testset "delay-free snn:SpikingSynapse edges" begin
    # Edges exported from delay-free SNNModels synapses: no delay dataset, template
    # snn:SpikingSynapse -> synapses without a delay parameter and no default_delay warning.
    types = ["edge_type_id population model_template",
             "1 cortex_to_cortex snn:SpikingSynapse", "2 input_to_cortex snn:SpikingSynapse"]
    sim = write_small_circuit(mktempdir(); edge_types = types, with_delays = false)
    net = @test_logs min_level = Base.CoreLogging.Warn match_mode = :all build_network(sim)
    @test !isempty(net.model.syn)
    @test all(s -> s.param isa SNNModels.SpikingSynapseParameter, values(net.model.syn))
end

@testset "_assemble_csc against sparse(I, J, V)" begin
    rng = Random.Xoshiro(20261204)
    for trial in 1:200
        npost, npre = rand(rng, 1:12), rand(rng, 1:12)
        # Duplicate-free random (post, pre) pairs in random order.
        pairs = unique([(rand(rng, 1:npost), rand(rng, 1:npre)) for _ in 1:rand(rng, 1:40)])
        Random.shuffle!(rng, pairs)
        post, pre = first.(pairs), last.(pairs)
        weights = randn(rng, length(pairs))
        delays = rand(rng, length(pairs))

        W, order = SNNSonata._assemble_csc(npost, npre, pre, post, weights, "random")
        reference = sparse(post, pre, weights, npost, npre)
        @test W.colptr == reference.colptr
        @test W.rowval == reference.rowval
        @test W.nzval == reference.nzval

        # `order` maps edges to CSC slots: the delay of slot s belongs to its (post, pre).
        delay_matrix = sparse(post, pre, delays, npost, npre)
        @test delays[order] == delay_matrix.nzval
    end
end

@testset "per-synapse delays are written only into a matching synapse" begin
    net = quiet_build(write_small_circuit(mktempdir()))
    delayed = net.model.syn.cortex_to_cortex__cortex_100__cortex_101__glu
    W = SparseMatrixCSC(2, 3, [1, 2, 3, 3], [1, 1], [3.0, 1.0])

    # Structure of the stored synapse vs the assembled matrix.
    @test SNNSonata._check_stored_structure(delayed, W, :b) === nothing
    other = SparseMatrixCSC(2, 3, [1, 2, 3, 3], [2, 1], [3.0, 1.0])
    @test throws_with(() -> SNNSonata._check_stored_structure(delayed, other, :b), "structure")

    # Delay count must be 1 or one per synapse.
    @test throws_with(() -> SNNSonata._set_delays!(delayed, [1.0, 2.0, 3.0], :b), "3 delays")
    SNNSonata._set_delays!(delayed, [4.0, 4.0], :b)
    @test delayed.param.delaytime == [4.0f0]

    # A synapse without a delay parameter cannot take delays.
    plain = SNNModels.SpikingSynapse(net.model.pop.cortex_100, net.model.pop.cortex_101, :glu; conn = W)
    @test throws_with(() -> SNNSonata._set_delays!(plain, [1.0, 2.0], :b), "delay parameter")
end

@testset "brute-force table, both edge populations" begin
    sim = write_small_circuit(mktempdir(); input_edges = [(0, 1, 10.0, 1.0), (2, 4, 3.0, 2.0)])
    net = quiet_build(sim)
    # Rebuild separately per edge population by source population.
    cortex = Dict{Tuple{Int,Int},Tuple{Float64,Float64}}()
    input = Dict{Tuple{Int,Int},Tuple{Float64,Float64}}()
    pops = net.model.pop
    for syn in values(net.model.syn)
        pre = only(k for k in keys(pops) if pops[k].id == syn.targets[:pre])
        one = synapse_table((model = (pop = pops, syn = (x = syn,)), node_map = net.node_map))
        merge!(pre == :input ? input : cortex, one)
    end
    @test cortex == expected_table(SMALL_CORTEX_EDGES)
    @test input == expected_table([(0, 1, 10.0, 1.0), (2, 4, 3.0, 2.0)])
end

@testset "snn_target column" begin
    types = ["edge_type_id population model_template snn_target",
             "1 cortex_to_cortex static_synapse gaba",
             "2 input_to_cortex static_synapse glu"]
    net = quiet_build(write_small_circuit(mktempdir(); edge_types = types))
    cortex_syns = [k for k in keys(net.model.syn) if startswith(String(k), "cortex_to_cortex")]
    @test all(net.model.syn[k].targets[:sym] == :gaba for k in cortex_syns)
    # With an explicit receptor the weight keeps its sign.
    @test any(any(<(0), net.model.syn[k].W) for k in cortex_syns)

    bad = ["edge_type_id population model_template snn_target",
           "1 cortex_to_cortex static_synapse glu;rm", "2 input_to_cortex static_synapse glu"]
    @test throws_with(() -> quiet_build(write_small_circuit(mktempdir(); edge_types = bad)), "snn_target")
end

@testset "snn_target with a trailing newline" begin
    # PCRE `$` also matches before a final "\n": the check must anchor at the string end.
    sim = write_small_circuit(mktempdir())
    h5open(joinpath(dirname(sim), "network", "edges.h5"), "r+") do file
        group = file["edges/cortex_to_cortex/0"]
        group["snn_target"] = fill("glu\n", length(SMALL_CORTEX_EDGES))
    end
    @test throws_with(() -> quiet_build(sim), "invalid snn_target")
end

@testset "non-contiguous node ids" begin
    sim = write_small_circuit(mktempdir(); cortex_node_ids = [10, 20, 30, 40, 50],
                              cortex_edges = [(20, 10, 1.0, 1.0), (10, 50, 2.0, 2.0)],
                              input_edges = [(0, 30, 1.0, 1.0)])
    net = quiet_build(sim)
    @test net.node_map[:cortex_100] == ("cortex", [10, 30, 50])
    @test net.node_map[:cortex_101] == ("cortex", [20, 40])
    table = synapse_table(net)
    @test table[(20, 10)] == (1.0, 1.0) && table[(10, 50)] == (2.0, 2.0) && table[(0, 30)] == (1.0, 1.0)
end

@testset "v_init" begin
    sim = write_small_circuit(mktempdir())
    @test all(==(-66.0f0), quiet_build(sim; v_init = -66.0).model.pop.cortex_100.v)

    sim = write_small_circuit(mktempdir(); extra_simulation = Dict("conditions" => Dict("v_init" => -61.0)))
    net = quiet_build(sim)
    @test all(==(-61.0f0), net.model.pop.cortex_101.v)
end

@testset "spike inputs" begin
    sim = write_small_circuit(mktempdir(); input_spikes = ([2, 0, 1], [15.0, 5.0, 10.0]))
    net = quiet_build(sim)
    st = net.model.stim.input_spikes
    @test st.param.spiketimes == Float32[5.0, 10.0, 15.0]
    @test st.param.neurons == [1, 2, 3]

    # The `spikes` keyword overrides the config inputs.
    override = Dict("input" => PopulationSpikes([1, 1], [3.0, 2.0]))
    net = quiet_build(sim; spikes = override)
    @test keys(net.model.stim) == (:input_input,)
    @test net.model.stim.input_input.param.spiketimes == Float32[2.0, 3.0]
    @test net.model.stim.input_input.param.neurons == [2, 2]
end

@testset "spike input times far from 0 stay Float64" begin
    # A SpikeTimeStimulus keeps a Float64 list only in SNNModels versions that record spikes in
    # Float64 (those with `spiketimes(Float64, pop)`); older ones narrow it to Float32 when they
    # build the stimulus, which is coarser than 0.1 ms beyond 2^20 ms.
    keeps_float64 = hasmethod(SNNModels.spiketimes, Tuple{Type{Float64},SNNModels.Identity})
    for offset_ms in (0.0, 6.0e5, 2.1e6, 8.64e7)
        sim = write_small_circuit(mktempdir(); input_spikes = ([0, 1], [offset_ms + 0.3, offset_ms + 10.1]))
        net = quiet_build(sim)
        st = net.model.stim.input_spikes
        expected = [offset_ms + 0.3, offset_ms + 10.1]
        if keeps_float64
            @test st.param.spiketimes isa Vector{Float64}
            @test st.param.spiketimes ≈ expected atol = 1e-6
        else
            @test st.param.spiketimes ≈ expected atol = 8.0
        end
    end
end

@testset "user template and from a SonataCircuit" begin
    types = ["node_type_id population model_type model_template dynamics_params ei",
             "100 cortex point_neuron my:lif exc.json e",
             "101 cortex point_neuron nest:iaf_psc_delta inh.json i",
             "200 input virtual NULL NULL e"]
    sim = write_small_circuit(mktempdir(); node_types = types)
    templates = default_templates()
    templates["my:lif"] = PointNeuronTemplate(; synapse = SingleExpSynapse,
        params = Dict("C_m" => (:neuron, :C), "tau_m" => (:neuron, :τm), "V_th" => (:neuron, :Vt)))
    net = quiet_build(read_circuit(sim); templates)
    @test net.model.pop.cortex_100.synapse isa SingleExpSynapse
    @test net.model.pop.cortex_100.param.Vt == -50

    # Delta template: weights onto cortex_101 are scaled by C / dt.
    s = net.model.syn.cortex_to_cortex__cortex_100__cortex_101__glu
    C = net.model.pop.cortex_101.param.C
    @test s.W[1] ≈ 3.0 * C / 0.1
end

@testset "simulation runs" begin
    net = quiet_build(write_small_circuit(mktempdir()); v_init = -70.0)
    SNNModels.monitor!(net.model.pop.input, [:fire])
    quiet(() -> SNNModels.sim!(net.model, 30.0; dt = Float32(net.dt)))
    # The relay fires its input spikes (5, 10, 15, 20 ms) one step later.
    @test sum(length, SNNModels.spiketimes(net.model.pop.input)) == 4
end

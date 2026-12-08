# Acceptance 4: a circuit with the layout of the BMTK 300_pointneurons example.

using SNNModels
using SNNSonata: _edge_float_attribute, _resolve_node_set

const P300_DIR = mktempdir()
const P300_EDGES = write_pointneurons300(P300_DIR)

@testset "read" begin
    circuit = read_circuit(joinpath(P300_DIR, "config.json"))
    internal = circuit.nodes["internal"]
    external = circuit.nodes["external"]

    # Nodes: 300 internal (80/80/80/30/30 per type 100-104), 100 virtual.
    @test length(internal.node_id) == P300_N_INTERNAL
    @test [count(==(t), internal.node_type_id) for t in 100:104] == [80, 80, 80, 30, 30]
    @test length(external.node_id) == P300_N_EXTERNAL
    @test external.types[100]["model_type"] == "virtual"
    @test internal.types[100]["dynamics_params"] == "472363762_point.json"
    # Group columns read; the types table without `population` column applies.
    @test length(internal.groups[0]["rotation_angle_yaxis"]) == P300_N_INTERNAL

    # Edges: counts per edge type, weights from group 0, delays from the internal types table.
    ii = circuit.edges["internal_to_internal"]
    ei = circuit.edges["external_to_internal"]
    @test [count(==(t), ii.edge_type_id) for t in 100:103] == [11428, 7188, 7171, 1801]
    @test [count(==(t), ei.edge_type_id) for t in 100:101] == [16669, 4175]
    @test ii.source == "internal" && ei.source == "external" && ei.target == "internal"
    @test ii.source_node_id == P300_EDGES[1].sources
    @test _edge_float_attribute(ii, "syn_weight") == P300_EDGES[1].weights
    @test _edge_float_attribute(ii, "delay") == fill(2.0, length(ii.source_node_id))
    @test _edge_float_attribute(ei, "delay") === nothing

    # Simulation config and node sets.
    @test circuit.simulation["run"]["dt"] == 0.01
    @test circuit.simulation["conditions"]["v_init"] == -80
    @test _resolve_node_set(circuit, "external") == Dict("external" => collect(0:99))
    @test _resolve_node_set(circuit, "recorded_cells") == Dict("internal" => vcat(0:79, 240:269))

    # Legacy input spikes, read with the population name.
    input = circuit.simulation["inputs"]["external_spike_trains"]["input_file"]
    spikes = read_spikes(input; population = "external")["external"]
    @test length(spikes.timestamps) == P300_N_INPUT_SPIKES
    @test spikes.sorting == :by_id
end

@testset "build and simulate" begin
    net = @test_logs((:warn, r"self-connections"), (:warn, r"default_delay"),
                     (:info, r"no numerical equivalence"), match_mode = :any,
                     build_network(joinpath(P300_DIR, "config.json")))

    # Five IF populations (one per node type) and one Identity relay for the virtual nodes.
    @test keys(net.model.pop) == (:external, :internal_100, :internal_101, :internal_102,
                                  :internal_103, :internal_104)
    @test net.model.pop.external isa SNNModels.Identity
    @test [net.model.pop[k].N for k in (:internal_100, :internal_101, :internal_102,
                                        :internal_103, :internal_104)] == [80, 80, 80, 30, 30]
    @test all(==(-80.0f0), net.model.pop.internal_100.v)   # conditions.v_init

    # Template parameters of node type 100 (original 472363762 set).
    p = net.model.pop.internal_100.param
    @test p.C ≈ 239 && p.τm ≈ 44.9 && p.El == -78 && p.Vt == -43 && p.Vr == -55
    @test net.model.pop.internal_100.spike.τabs == 3

    # Every edge is a synapse, except self-connections (dropped).
    internal, _ = P300_EDGES
    autapses = count(internal.sources .== internal.targets)
    @test autapses > 0
    @test sum(s -> length(s.W), values(net.model.syn)) == 27588 + 20844 - autapses

    # Delays: 2 ms from the internal types table, default_delay for the external edges.
    for (key, syn) in pairs(net.model.syn)
        expected = startswith(String(key), "internal_to_internal") ? 2.0f0 : 1.0f0
        @test syn.param.delaytime == [expected]
    end

    # Weights by receptor: inhibitory weights become positive on :gaba.
    weights(sym) = Set(Float64(w) for s in values(net.model.syn) if s.targets[:sym] == sym for w in s.W)
    @test weights(:glu) == Set([2.5, 7.0, 50.0, 65.0])
    @test weights(:gaba) == Set([7.5, 3.0])

    # The external input makes internal neurons fire within 200 ms.
    @test net.dt == 0.01
    internal_keys = (:internal_100, :internal_101, :internal_102, :internal_103, :internal_104)
    foreach(k -> SNNModels.monitor!(net.model.pop[k], [:fire]), internal_keys)
    quiet(() -> SNNModels.sim!(net.model, 200.0; dt = Float32(net.dt)))
    @test sum(k -> sum(length, SNNModels.spiketimes(net.model.pop[k])), internal_keys) > 0
end

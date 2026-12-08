# The real BMTK 300_pointneurons example of the SONATA repository (optional).
#
# Runs only if the environment variable SNNSONATA_EXAMPLE_DIR points to a checkout of
# `AllenInstitute/sonata/examples` containing `300_pointneurons/` and
# `shared_components/nest_models/`; nothing is downloaded. Otherwise the test is skipped.

using SNNModels

const REAL_EXAMPLE_DIR = get(ENV, "SNNSONATA_EXAMPLE_DIR", "")
const REAL_CONFIG = joinpath(REAL_EXAMPLE_DIR, "300_pointneurons", "config.json")

if isempty(REAL_EXAMPLE_DIR) || !isfile(REAL_CONFIG)
    @info "SNNSONATA_EXAMPLE_DIR not set or without 300_pointneurons/config.json: real example skipped"
    @test_skip "real 300_pointneurons example"
else
    @testset "read the real example" begin
        @test isempty(validate_sonata(REAL_CONFIG))
        circuit = read_circuit(REAL_CONFIG)
        internal = circuit.nodes["internal"]
        @test [count(==(t), internal.node_type_id) for t in 100:104] == [80, 80, 80, 30, 30]
        @test length(circuit.nodes["external"].node_id) == 100

        ii = circuit.edges["internal_to_internal"]
        ei = circuit.edges["external_to_internal"]
        @test [count(==(t), ii.edge_type_id) for t in 100:103] == [11428, 7188, 7171, 1801]
        @test [count(==(t), ei.edge_type_id) for t in 100:101] == [16669, 4175]

        input = circuit.simulation["inputs"]["external_spike_trains"]["input_file"]
        @test length(read_spikes(input; population = "external")["external"].timestamps) == 4334
    end

    @testset "build the real example" begin
        circuit = read_circuit(REAL_CONFIG)
        net = quiet(() -> build_network(circuit))
        @test keys(net.model.pop) == (:external, :internal_100, :internal_101, :internal_102,
                                      :internal_103, :internal_104)

        # nest:iaf_psc_alpha parameters of node type 100 (472363762_point.json).
        pop = net.model.pop.internal_100
        p = pop.param
        @test p.τm ≈ 44.9 && p.C ≈ 239 && p.El == -78 && p.Vt == -43 && p.Vr == -55
        @test pop.spike.τabs == 3

        # Every edge is a synapse, except the self-connections (dropped).
        ii = circuit.edges["internal_to_internal"]
        autapses = count(ii.source_node_id .== ii.target_node_id)
        @test sum(s -> length(s.W), values(net.model.syn)) == 27588 + 20844 - autapses
    end
end

# Failure modes of the builder (those not covered by the other test files).

using SNNModels
using HDF5
using JSON
using SNNSonata: _check_fits_int32

# Small circuit with node types replaced; `kwargs` go to write_small_circuit.
function circuit_with_node_types(rows; kwargs...)
    header = "node_type_id population model_type model_template dynamics_params ei"
    return write_small_circuit(mktempdir(); node_types = [header; rows], kwargs...)
end

const INPUT_TYPE_ROW = "200 input virtual NULL NULL e"

@testset "node models" begin
    sim = circuit_with_node_types(["100 cortex biophysical ctdb:Biophys1 exc.json e",
                                   "101 cortex point_neuron nest:iaf_psc_exp inh.json i", INPUT_TYPE_ROW])
    @test throws_with(() -> quiet_build(sim), "point neurons only")

    sim = circuit_with_node_types(["100 cortex point_neuron nest:hh_psc_alpha exc.json e",
                                   "101 cortex point_neuron nest:iaf_psc_exp inh.json i", INPUT_TYPE_ROW])
    @test throws_with(() -> quiet_build(sim), "nest:iaf_psc_alpha")

    sim = circuit_with_node_types(["100 cortex point_neuron nest:iaf_psc_exp exc.json e",
                                   "101 cortex virtual NULL NULL i", INPUT_TYPE_ROW])
    @test throws_with(() -> quiet_build(sim), "virtual")

    sim = circuit_with_node_types(["100 cortex point_neuron nest:iaf_psc_exp absent.json e",
                                   "101 cortex point_neuron nest:iaf_psc_exp inh.json i", INPUT_TYPE_ROW])
    @test throws_with(() -> quiet_build(sim), "absent.json")

    sim = circuit_with_node_types(["100 cortex NULL nest:iaf_psc_exp exc.json e",
                                   "101 cortex point_neuron nest:iaf_psc_exp inh.json i", INPUT_TYPE_ROW])
    @test throws_with(() -> quiet_build(sim), "model_type")
end

@testset "dynamics parameters" begin
    # Unmapped parameters are warned about, once per population, by name.
    dir = mktempdir()
    sim = write_small_circuit(dir)
    write_json(joinpath(dir, "components", "cell_models", "exc.json"), merge(SMALL_EXC_PARAMS, Dict("V_m" => -70.0)))
    @test_logs (:warn, r"V_m") match_mode = :any build_network(sim)

    # Per-node values must be uniform within a node type.
    dir = mktempdir()
    sim = write_small_circuit(dir)
    h5open(joinpath(dir, "network", "nodes.h5"), "r+") do f
        f["nodes/cortex/0/dynamics_params/C_m"] = [100.0, 100.0, 200.0, 100.0, 100.0]
    end
    @test throws_with(() -> quiet_build(sim), "varies within node type")

    # Uniform per-node values override the file.
    h5open(joinpath(dir, "network", "nodes.h5"), "r+") do f
        delete_object(f, "nodes/cortex/0/dynamics_params/C_m")
        f["nodes/cortex/0/dynamics_params/V_th"] = fill(-45.0, 5)
    end
    @test quiet_build(sim).model.pop.cortex_100.param.Vt == -45

    # Non-numeric parameter in the dynamics file.
    dir = mktempdir()
    sim = write_small_circuit(dir)
    write_json(joinpath(dir, "components", "cell_models", "exc.json"), Dict("C_m" => "big"))
    @test throws_with(() -> quiet_build(sim), "C_m")
end

@testset "edges" begin
    plastic = ["edge_type_id population model_template", "1 cortex_to_cortex stdp_synapse",
               "2 input_to_cortex static_synapse"]
    @test throws_with(() -> quiet_build(write_small_circuit(mktempdir(); edge_types = plastic)),
                      "plasticity is not supported")

    # No syn_weight anywhere.
    dir = mktempdir()
    sim = write_small_circuit(dir)
    h5open(f -> delete_object(f, "edges/input_to_cortex/0/syn_weight"), joinpath(dir, "network", "edges.h5"), "r+")
    @test throws_with(() -> quiet_build(sim), "syn_weight")

    # Foreign edges without delay: default_delay with a warning.
    sim = write_small_circuit(mktempdir(); with_delays = false)
    net = @test_logs (:warn, r"default_delay") (:warn, r"default_delay") match_mode = :any build_network(sim; default_delay = 1.5)
    @test all(s -> s.param.delaytime == [1.5f0], values(net.model.syn))

    for bad in (-1.0, Inf)
        sim = write_small_circuit(mktempdir(); input_edges = [(0, 0, 1.0, bad)])
        @test throws_with(() -> quiet_build(sim), "delay")
    end
    sim = write_small_circuit(mktempdir(); input_edges = [(0, 0, NaN, 1.0)])
    @test throws_with(() -> quiet_build(sim), "syn_weight")

    # Unknown node id.
    sim = write_small_circuit(mktempdir(); input_edges = [(0, 9, 1.0, 1.0)])
    @test throws_with(() -> quiet_build(sim), "9")

    # Multapses.
    sim = write_small_circuit(mktempdir(); input_edges = [(0, 0, 1.0, 1.0), (0, 0, 2.0, 1.0)])
    @test throws_with(() -> quiet_build(sim), "multapses are not supported")

    # Non-empty synaptic dynamics file: warned as ignored.
    dir = mktempdir()
    types = ["edge_type_id population model_template dynamics_params",
             "1 cortex_to_cortex static_synapse stdp.json", "2 input_to_cortex static_synapse NULL"]
    sim = write_small_circuit(dir; edge_types = types)
    write_json(joinpath(dir, "components", "synaptic_models", "stdp.json"), Dict("tau_plus" => 20.0))
    @test_logs (:warn, r"tau_plus") match_mode = :any build_network(sim)
end

@testset "component file names" begin
    # Names in the types tables must stay inside their component directory. The target
    # file exists, so only the containment check can reject it.
    dir = mktempdir()
    secret = write_json(joinpath(dir, "secret.json"), SMALL_EXC_PARAMS)
    for name in ("../../secret.json", secret)
        sim = write_small_circuit(dir; node_types = [
            "node_type_id population model_type model_template dynamics_params ei",
            "100 cortex point_neuron nest:iaf_psc_exp $name e",
            "101 cortex point_neuron nest:iaf_psc_exp inh.json i", INPUT_TYPE_ROW])
        @test throws_with(() -> quiet_build(sim), "component directory")
    end

    # Same rule for synaptic dynamics files.
    for name in ("../../secret.json", secret)
        types = ["edge_type_id population model_template dynamics_params",
                 "1 cortex_to_cortex static_synapse $name", "2 input_to_cortex static_synapse NULL"]
        sim = write_small_circuit(dir; edge_types = types)
        @test throws_with(() -> quiet_build(sim), "component directory")
    end

    # A name that goes up and comes back into the directory is accepted.
    sim = write_small_circuit(dir; node_types = [
        "node_type_id population model_type model_template dynamics_params ei",
        "100 cortex point_neuron nest:iaf_psc_exp ../cell_models/exc.json e",
        "101 cortex point_neuron nest:iaf_psc_exp inh.json i", INPUT_TYPE_ROW])
    @test quiet_build(sim).model.pop.cortex_100 isa SNNModels.IF

    # Helper: a sibling directory sharing the prefix, the directory itself (`./`) and a
    # name that normalises back to the directory (`x/..`) are not files inside it.
    for name in ("../cell_models_evil/x.json", "./", ".", "x/..")
        @test throws_with(() -> SNNSonata._component_file(joinpath(dir, "cell_models"), name, "x"),
                          "leaves the component directory")
    end

    # Helper: NUL bytes and empty names are rejected.
    @test throws_with(() -> SNNSonata._component_file(dir, "a\0b.json", "x"), "invalid file name")
    @test throws_with(() -> SNNSonata._component_file(dir, "", "x"), "invalid file name")
    @test throws_with(() -> SNNSonata._component_file(dir, ".", "x"), "component directory")

    # A referenced synaptic dynamics file needs components.synaptic_models_dir.
    types = ["edge_type_id population model_template dynamics_params",
             "1 cortex_to_cortex static_synapse stdp.json", "2 input_to_cortex static_synapse NULL"]
    no_synaptic_dir = Dict("components" => Dict("point_neuron_models_dir" => "\$COMPONENT_DIR/cell_models"))
    sim = write_small_circuit(mktempdir(); edge_types = types, extra_circuit = no_synaptic_dir)
    @test throws_with(() -> quiet_build(sim), "synaptic_models_dir")

    # Not needed when no edge type references a dynamics file.
    sim = write_small_circuit(mktempdir(); extra_circuit = no_synaptic_dir)
    @test !isempty(quiet_build(sim).model.syn)
end

@testset "population keys" begin
    # Population A with node types 100 and 101 gives keys A_100 and A_101: a SONATA
    # population really named A_100 would be overwritten.
    # (Extra populations get their own virtual node type 300 in the types table.)
    extra_type(popname) = [default_node_types(); "300 $popname virtual NULL NULL e"]
    dir = mktempdir()
    sim = write_small_circuit(dir; node_types = extra_type("cortex_100"))
    h5open(joinpath(dir, "network", "nodes.h5"), "r+") do f
        write_node_population!(f, "cortex_100"; type_ids = [300])
    end
    @test throws_with(() -> quiet_build(sim), "SNN key cortex_100 is already used")

    # Keys that are keywords of SNNModels `compose` are refused.
    for reserved in ("name", "silent", "time")
        dir = mktempdir()
        sim = write_small_circuit(dir; node_types = extra_type(reserved))
        h5open(joinpath(dir, "network", "nodes.h5"), "r+") do f
            write_node_population!(f, reserved; type_ids = [300])
        end
        @test throws_with(() -> quiet_build(sim), "reserved")
    end
end

@testset "build options" begin
    sim = write_small_circuit(mktempdir())
    for dt in (0.0, -0.1, NaN, Inf)
        @test throws_with(() -> quiet_build(sim; dt), "dt")
    end
    for default_delay in (-1.0, NaN, Inf)
        @test throws_with(() -> quiet_build(sim; default_delay), "default_delay")
    end
    # dt from the simulation config is checked too.
    sim = write_small_circuit(mktempdir(); extra_simulation = Dict("run" => Dict("tstop" => 10.0, "dt" => -1.0)))
    @test throws_with(() -> quiet_build(sim), "dt")
end

@testset "non-finite parameters" begin
    # In a dynamics file (1e999 parses as Inf).
    dir = mktempdir()
    sim = write_small_circuit(dir)
    write(joinpath(dir, "components", "cell_models", "exc.json"), "{\"C_m\": 1e999, \"tau_m\": 20.0}")
    @test throws_with(() -> quiet_build(sim), r"C_m.*finite")

    # As a per-node HDF5 override.
    dir = mktempdir()
    sim = write_small_circuit(dir)
    h5open(joinpath(dir, "network", "nodes.h5"), "r+") do f
        f["nodes/cortex/0/dynamics_params/V_th"] = fill(NaN, 5)
    end
    @test throws_with(() -> quiet_build(sim), r"V_th.*finite")
end

@testset "autapses" begin
    edges = [(0, 0, 1.0, 1.0), (2, 2, 1.0, 1.0), (0, 2, 1.0, 1.0), (1, 3, 1.0, 1.0)]
    sim = write_small_circuit(mktempdir(); cortex_edges = edges)
    net = @test_logs (:warn, r"dropped 2 self-connections") match_mode = :any build_network(sim)
    cortex = [s for (k, s) in pairs(net.model.syn) if startswith(String(k), "cortex_to_cortex")]
    @test sum(s -> length(s.W), cortex) == length(edges) - 2
end

@testset "inputs" begin
    # Virtual population without input: info, no stimulus.
    sim = write_small_circuit(mktempdir(); inputs = Dict{String,Any}())
    net = @test_logs (:info, r"no spike input") match_mode = :any build_network(sim)
    @test isempty(keys(net.model.stim))

    current = Dict("clamp" => Dict("input_type" => "current_clamp", "module" => "IClamp",
                                   "node_set" => "input_nodes"))
    @test throws_with(() -> quiet_build(write_small_circuit(mktempdir(); inputs = current)),
                      "spike inputs only")

    odd_module = Dict("s" => Dict("input_type" => "spikes", "module" => "nwb",
                                  "input_file" => "./inputs/input_spikes.h5", "node_set" => "input_nodes"))
    @test throws_with(() -> quiet_build(write_small_circuit(mktempdir(); inputs = odd_module)), "nwb")

    # Input spikes from a node id outside the virtual population.
    sim = write_small_circuit(mktempdir(); input_spikes = ([0, 7], [1.0, 2.0]))
    @test throws_with(() -> quiet_build(sim), "7")

    # Spike inputs targeting a simulated population.
    to_cortex = Dict("s" => Dict("input_type" => "spikes", "module" => "sonata",
                                 "input_file" => "./inputs/input_spikes.h5", "node_set" => "excitatory"))
    @test throws_with(() -> quiet_build(write_small_circuit(mktempdir(); inputs = to_cortex)), "virtual")
end

@testset "snn:IF node types" begin
    # Per-node overrides are not allowed for exact snn: types.
    dir = mktempdir()
    rows = ["100 cortex point_neuron snn:IF e.json e", "101 cortex point_neuron snn:IF e.json i", INPUT_TYPE_ROW]
    sim = circuit_with_node_types(rows)
    dir = dirname(sim)
    write_json(joinpath(dir, "components", "cell_models", "e.json"),
               SNNSonata._serialize_if(SNNModels.IF(; N = 1, name = "x")))
    @test quiet_build(sim).model.pop.cortex_100 isa SNNModels.IF
    h5open(joinpath(dir, "network", "nodes.h5"), "r+") do f
        f["nodes/cortex/0/dynamics_params/C"] = fill(1.0, 5)
    end
    @test throws_with(() -> quiet_build(sim), "snn:IF")
end

@testset "Int32 limits" begin
    @test _check_fits_int32(typemax(Int32), "x") === nothing
    @test throws_with(() -> _check_fits_int32(Int(typemax(Int32)) + 1, "synapses of block B"), "block B")
end

# ---------------------------------------------------------------------------------------
# Exporter (failure modes of export_network)
# ---------------------------------------------------------------------------------------

# A connection and a stimulus type that SNNModels compose accepts but SNNSonata cannot write.
struct OtherConnection <: SNNModels.AbstractConnection
    name::String
    id::String
    targets::Dict
end
struct OtherStimulus <: SNNModels.AbstractStimulus
    name::String
    id::String
    targets::Dict
end

# Export `model` into a fresh directory; the directory must stay empty when it fails.
function failed_export(model, pattern)
    dir = mktempdir()
    ok = throws_with(() -> export_network(model, dir), pattern)
    return ok && isempty(readdir(dir))
end

@testset "exporter: populations" begin
    E = IF(N = 3, name = "E")
    for (pop, type_name) in ((AdEx(N = 3), "AdEx"),
                             (PoissonPopulation(N = 3, param = PoissonParameter(10.0)), "PoissonPopulation"))
        model = compose(; E, X = pop, silent = true)
        @test failed_export(model, "population X of type $type_name cannot be exported")
        @test failed_export(model, "IF and Identity")
    end

    # Heterogeneous external current.
    H = IF(N = 3, name = "H")
    H.I .= [0.0f0, 1.0f0, 0.0f0]
    @test failed_export(compose(; H, silent = true), "heterogeneous external current")

    # Float16 populations (and a Float64 Identity, which would come back as Float32).
    F = IF(N = 2, param = IFParameter(FT = Float16), synapse = DoubleExpSynapse(FT = Float16),
           spike = PostSpike(FT = Float16), VFT = Vector{Float16}, name = "F")
    @test failed_export(compose(; F, silent = true), "Float16")
    V64 = Identity(N = 2, name = "V", VFT = Vector{Float64})
    @test failed_export(compose(; V64, silent = true), "Float64")

    # Keys must be plain identifiers (they become file and HDF5 group names).
    for key in (:_E, Symbol("E-1"), Symbol("é"), Symbol("E\n"), Symbol("E\r\n"))
        model = compose(; (key => IF(N = 2, name = "x"),)..., silent = true)
        @test failed_export(model, "invalid")
    end

    # Keys that differ only in case would collide as file names on case-insensitive
    # file systems (macOS, Windows).
    model = compose(; E = IF(N = 2, name = "E"), e = IF(N = 2, name = "e"), silent = true)
    @test failed_export(model, "differ only in case")
end

@testset "exporter: synapses" begin
    E = IF(N = 4, name = "E")
    conn = (p = 0.5, μ = 1.0)

    # Plasticity is not representable.
    EE = SpikingSynapse(E, E, :ge; conn, LTPParam = STDPSymmetric())
    @test failed_export(compose(; E, EE, silent = true), "plasticity is not representable")
    EE = SpikingSynapse(E, E, :ge; conn, STPParam = MarkramSTPParameter())
    @test failed_export(compose(; E, EE, silent = true), "plasticity is not representable")

    # A connection that is not a SpikingSynapse is named with its type.
    X = OtherConnection("X", "id", Dict{Symbol,Any}())
    @test failed_export(compose(; E, X, silent = true), "OtherConnection")

    # A key shared by a population and a synapse would not re-import (one namespace).
    EE = SpikingSynapse(E, E, :ge; conn)
    @test failed_export(compose((pop = (E = E,), syn = (E = EE,)); silent = true),
                        "more than one kind of component")

    # A receptor name with a trailing newline cannot be written to the snn_target column.
    EE = SpikingSynapse(E, E, :ge; conn)
    EE.targets[:sym] = Symbol("ge\n")
    @test failed_export(compose(; E, EE, silent = true), "receptor")

    # An empty synapse has no edge to write (and no syn_weight to read back).
    E0 = SpikingSynapse(E, E, :ge; conn = (p = 0.0, μ = 1.0))
    @test failed_export(compose(; E, E0, silent = true), "synapse E0 has no connections")

    # A synapse from a population that is not in the model.
    outside = IF(N = 4, name = "outside")
    OE = SpikingSynapse(outside, E, :ge; conn)
    @test failed_export(compose(; E, OE, silent = true), "not in the model")
end

@testset "exporter: stimuli" begin
    E = IF(N = 4, name = "E")
    V = Identity(N = 4, name = "V")
    param = SpikeTimeParameter(Float32[1.0, 2.0], [1, 2])

    # Spike times onto a simulated population (Tier 2: direct inputs).
    s = SpikeTimeStimulusIdentity(E, :ge; param)
    @test failed_export(compose(; E, s, silent = true), "Identity")

    # Non-identity connectivity onto an Identity.
    s = SpikeTimeStimulus(V, :g; param, conn = (p = 1.0, μ = 2.0))
    @test failed_export(compose(; V, s, silent = true), "identity connectivity")

    # Two stimuli on one Identity.
    a = SpikeTimeStimulusIdentity(V, :g; param, name = "a")
    b = SpikeTimeStimulusIdentity(V, :g; param, name = "b")
    @test failed_export(compose(; V, a, b, silent = true), "more than one")

    # Other stimulus types.
    X = OtherStimulus("X", "id", Dict{Symbol,Any}())
    @test failed_export(compose(; V, X, silent = true), "OtherStimulus")

    # Stimulus of a population outside the model.
    W = Identity(N = 4, name = "W")
    s = SpikeTimeStimulusIdentity(W, :g; param)
    @test failed_export(compose(; V, s, silent = true), "not in the model")
end

@testset "exporter: directory checks precede every write" begin
    model = compose(; E = IF(N = 2, name = "E"), silent = true)

    # A file where a subdirectory must go: refused before anything is written.
    dir = mktempdir()
    touch(joinpath(dir, "inputs"))
    @test throws_with(() -> export_network(model, dir), "not a directory")
    @test readdir(dir) == ["inputs"]

    # A dangling symbolic link counts as an existing output file.
    dir = mktempdir()
    symlink(joinpath(dir, "nowhere"), joinpath(dir, "circuit_config.json"))
    @test throws_with(() -> export_network(model, dir), "circuit_config.json")
    @test readdir(dir) == ["circuit_config.json"]
end

@testset "exporter: options" begin
    model = compose(; E = IF(N = 2, name = "E"), silent = true)
    for duration in (0.0, -1.0, NaN, Inf)
        dir = mktempdir()
        @test throws_with(() -> export_network(model, dir; duration), "duration")
        @test isempty(readdir(dir))
    end
    for dt in (0.0, -0.1, NaN, Inf)
        @test throws_with(() -> export_network(model, mktempdir(); dt), "dt")
    end
end

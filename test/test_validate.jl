# Acceptance 3 (reader part): structural validation of SONATA directories and spike files.

using HDF5
using JSON

# Copy of a fresh small circuit; returns (dir, simulation config path).
function fresh_small_circuit()
    dir = mktempdir()
    return dir, write_small_circuit(dir)
end

# True if some message mentions every one of `words`.
mentions(messages, words...) = any(m -> all(w -> occursin(w, m), words), messages)

@testset "valid circuits" begin
    dir, sim = fresh_small_circuit()
    @test validate_sonata(sim) == String[]
    @test validate_sonata(joinpath(dir, "circuit_config.json")) == String[]
    @test validate_sonata(joinpath(dir, "inputs", "input_spikes.h5")) == String[]

    # The 300 fixture validates through its top-level config; the legacy input is accepted.
    p300 = mktempdir()
    write_pointneurons300(p300)
    @test validate_sonata(joinpath(p300, "config.json")) == String[]
    # Its simulation config has no `network` key: alone it is not a complete config.
    @test mentions(validate_sonata(joinpath(p300, "simulation_config.json")), "not a SONATA")

    # Files written by write_spikes validate.
    path = write_spikes(joinpath(mktempdir(), "s.h5"),
                        Dict("E" => PopulationSpikes([2, 0, 1], [3.0, 1.0, 2.0])); sorting = :by_id)
    @test validate_sonata(path) == String[]
end

@testset "interrupts are not turned into messages" begin
    messages = String[]
    @test_throws InterruptException SNNSonata._guard!(() -> throw(InterruptException()), messages, "f")
    @test isempty(messages)
    SNNSonata._guard!(() -> error("boom"), messages, "f")
    @test messages == ["f: boom"]
end

@testset "missing path" begin
    @test_throws ArgumentError validate_sonata(joinpath(mktempdir(), "absent.json"))
end

# Apply `mutate` to an HDF5 file of a fresh small circuit and validate the simulation config.
function mutated_h5(mutate, relative)
    dir, sim = fresh_small_circuit()
    h5open(mutate, joinpath(dir, relative), "r+")
    return validate_sonata(sim)
end

@testset "HDF5 structure problems" begin
    m = mutated_h5("network/edges.h5") do f
        delete_attribute(f["edges/input_to_cortex/source_node_id"], "node_population")
    end
    @test mentions(m, "input_to_cortex", "node_population")

    m = mutated_h5(f -> delete_object(f, "edges/cortex_to_cortex/edge_group_id"), "network/edges.h5")
    @test mentions(m, "cortex_to_cortex", "edge_group_id")

    m = mutated_h5("network/nodes.h5") do f
        delete_attribute(f, "magic")
        attributes(f)["magic"] = UInt32(1)
    end
    @test mentions(m, "nodes.h5", "magic")

    m = mutated_h5("network/nodes.h5") do f
        delete_object(f, "nodes/cortex/node_group_index")
        f["nodes/cortex/node_group_index"] = UInt64[0, 1, 2, 3, 99]
    end
    @test mentions(m, "cortex", "out of range")

    m = mutated_h5("network/edges.h5") do f
        delete_object(f, "edges/input_to_cortex/edge_type_id")
        f["edges/input_to_cortex/edge_type_id"] = UInt32[2, 2, 42]
    end
    @test mentions(m, "input_to_cortex", "edge_type_id 42")

    m = mutated_h5("network/edges.h5") do f
        delete_object(f, "edges/input_to_cortex/target_node_id")
        f["edges/input_to_cortex/target_node_id"] = UInt64[0, 1, 77]
        attributes(f["edges/input_to_cortex/target_node_id"])["node_population"] = "cortex"
    end
    @test mentions(m, "input_to_cortex", "77")

    m = mutated_h5("network/nodes.h5") do f
        delete_object(f, "nodes/input/node_id")
        f["nodes/input/node_id"] = UInt64[0, 0, 1]
    end
    @test mentions(m, "input", "unique")

    m = mutated_h5(f -> delete_object(f, "nodes/cortex/0"), "network/nodes.h5")
    @test mentions(m, "cortex", "group 0")

    m = mutated_h5(f -> delete_object(f, "nodes/input/node_type_id"), "network/nodes.h5")
    @test mentions(m, "input", "node_type_id")

    m = mutated_h5(f -> delete_object(f, "edges"), "network/edges.h5")
    @test mentions(m, "edges.h5", "/edges")
end

@testset "config problems" begin
    # Missing run.dt.
    dir, sim = fresh_small_circuit()
    config = JSON.parsefile(sim)
    delete!(config["run"], "dt")
    write_json(sim, config)
    @test mentions(validate_sonata(sim), "run.dt")

    # Missing file, no node entries, bad JSON, unknown kind, undefined variable.
    dir, sim = fresh_small_circuit()
    rm(joinpath(dir, "network", "node_types.csv"))
    @test mentions(validate_sonata(sim), "node_types.csv", "not found")

    dir, _ = fresh_small_circuit()
    path = joinpath(dir, "circuit_config.json")
    config = JSON.parsefile(path)
    config["networks"]["nodes"] = Any[]
    write_json(path, config)
    @test mentions(validate_sonata(path), "networks.nodes")

    bad = joinpath(mktempdir(), "bad.json")
    write(bad, "{not json")
    @test mentions(validate_sonata(bad), "JSON")
    @test mentions(validate_sonata(write_json(joinpath(mktempdir(), "x.json"), Dict("a" => 1))),
                   "not a SONATA")

    dir, _ = fresh_small_circuit()
    path = joinpath(dir, "circuit_config.json")
    config = JSON.parsefile(path)
    config["manifest"]["\$NETWORK_DIR"] = "\$UNDEFINED"
    write_json(path, config)
    @test mentions(validate_sonata(path), "UNDEFINED")

    # Input entry without node_set, and a missing input file.
    dir, sim = fresh_small_circuit()
    config = JSON.parsefile(sim)
    delete!(config["inputs"]["input_spikes"], "node_set")
    config["inputs"]["more"] = Dict("input_type" => "spikes", "node_set" => "input_nodes",
                                    "input_file" => "./inputs/none.h5")
    write_json(sim, config)
    m = validate_sonata(sim)
    @test mentions(m, "input_spikes", "node_set")
    @test mentions(m, "none.h5", "not found")

    # Duplicate id in a types table.
    dir, sim = fresh_small_circuit()
    open(joinpath(dir, "network", "node_types.csv"), "a") do io
        println(io, "100 cortex point_neuron nest:iaf_psc_exp exc.json e")
    end
    @test mentions(validate_sonata(sim), "node_types.csv", "duplicate")
end

# A spike file with one population written by hand.
function handmade_spike_file(; ids = UInt64[0, 1], times = [1.0, 2.0], units = "ms",
                             sorting = nothing)
    path = joinpath(mktempdir(), "s.h5")
    h5open(path, "w") do file
        attributes(file)["magic"] = UInt32(0x0A7A)
        attributes(file)["version"] = UInt32[0, 1]
        group = create_group(file, "spikes/P")
        group["node_ids"] = ids
        group["timestamps"] = times
        units === nothing || (attributes(group["timestamps"])["units"] = units)
        sorting === nothing || (attributes(group)["sorting"] = sorting)
    end
    return path
end

@testset "spike file problems" begin
    @test validate_sonata(handmade_spike_file(sorting = "by_time")) == String[]
    @test mentions(validate_sonata(handmade_spike_file(times = [1.0])), "P", "length")
    @test mentions(validate_sonata(handmade_spike_file(units = nothing)), "P", "units")
    @test mentions(validate_sonata(handmade_spike_file(times = [2.0, 1.0], sorting = "by_time")),
                   "P", "sorting")
    @test mentions(validate_sonata(handmade_spike_file(ids = UInt64[1, 0], sorting = "by_id")),
                   "P", "sorting")
    @test mentions(validate_sonata(handmade_spike_file(sorting = "shuffled")), "P", "sorting")
    @test mentions(validate_sonata(handmade_spike_file(times = ["a", "b"])), "P", "timestamps")

    # A legacy file passed directly is reported (accepted only as a simulation input).
    path = joinpath(mktempdir(), "legacy.h5")
    h5open(path, "w") do file
        group = create_group(file, "spikes")
        group["gids"] = UInt64[0]
        group["timestamps"] = [1.0]
    end
    @test mentions(validate_sonata(path), "legacy")
end

# ---------------------------------------------------------------------------------------
# Exported directories (Acceptance 3 on the exporter output)
# ---------------------------------------------------------------------------------------

# Export the balanced network into a fresh directory; apply `mutate(dir)` and validate.
function mutated_export(mutate)
    dir = mktempdir()
    cfg = export_network(balanced_network(), dir; duration = 500.0, dt = 0.1)
    mutate(dir)
    return validate_sonata(cfg)
end

@testset "exported directory" begin
    dir = mktempdir()
    cfg = export_network(balanced_network(), dir; duration = 500.0, dt = 0.1)
    @test validate_sonata(cfg) == String[]
    @test validate_sonata(joinpath(dir, "circuit_config.json")) == String[]
    @test validate_sonata(joinpath(dir, "inputs", "V_spikes.h5")) == String[]

    # Corrupted copies are reported, naming the object, without throwing.
    h5(f, dir, relative) = h5open(f, joinpath(dir, relative), "r+")

    m = mutated_export(d -> h5(f -> delete_attribute(f["edges/VE/source_node_id"], "node_population"),
                               d, "network/edges.h5"))
    @test mentions(m, "VE", "node_population")

    m = mutated_export(d -> h5(f -> delete_object(f, "edges/EE/edge_group_id"), d, "network/edges.h5"))
    @test mentions(m, "EE", "edge_group_id")

    m = mutated_export(d -> h5(d, "network/nodes.h5") do f
        delete_attribute(f, "magic")
        attributes(f)["magic"] = UInt32(7)
    end)
    @test mentions(m, "nodes.h5", "magic")

    m = mutated_export(d -> h5(d, "network/edges.h5") do f
        n = length(f["edges/II/edge_type_id"])
        delete_object(f, "edges/II/edge_type_id")
        f["edges/II/edge_type_id"] = fill(UInt32(999), n)
    end)
    @test mentions(m, "II", "edge_type_id 999")

    # (Exported node groups are empty, so their indices select nothing: use an edge group.)
    m = mutated_export(d -> h5(d, "network/edges.h5") do f
        n = length(f["edges/EI/edge_group_index"])
        delete_object(f, "edges/EI/edge_group_index")
        f["edges/EI/edge_group_index"] = fill(UInt32(n), n)
    end)
    @test mentions(m, "EI", "out of range")

    m = mutated_export(d -> h5(d, "inputs/V_spikes.h5") do f
        times = read(f["spikes/V/timestamps"])
        delete_object(f, "spikes/V/timestamps")
        f["spikes/V/timestamps"] = reverse(times)
        attributes(f["spikes/V/timestamps"])["units"] = "ms"
    end)
    @test mentions(m, "V_spikes.h5", "sorting")

    m = mutated_export(d -> h5(f -> delete_attribute(f["spikes/V/timestamps"], "units"),
                               d, "inputs/V_spikes.h5"))
    @test mentions(m, "V_spikes.h5", "units")

    m = mutated_export() do d
        path = joinpath(d, "simulation_config.json")
        config = JSON.parsefile(path)
        delete!(config["run"], "dt")
        write_json(path, config)
    end
    @test mentions(m, "run.dt")
end

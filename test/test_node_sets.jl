# Tests of node-set resolution (basic and compound sets).

using SNNSonata: _resolve_node_set

@testset "node sets" begin
    c = read_circuit(write_small_circuit(mktempdir()))

    # Basic sets: population; population + types-table column; node_type_id; node_id list.
    @test _resolve_node_set(c, "input_nodes") == Dict("input" => [0, 1, 2])
    @test _resolve_node_set(c, "excitatory") == Dict("cortex" => [0, 2, 4])
    @test _resolve_node_set(c, "type101") == Dict("cortex" => [1, 3])
    @test _resolve_node_set(c, "some_ids") == Dict("cortex" => [0, 4])

    # A column rule without population spans all populations.
    @test _resolve_node_set(c, "all_e") == Dict("cortex" => [0, 2, 4], "input" => [0, 1, 2])

    # Compound set: union of its members.
    @test _resolve_node_set(c, "union") == Dict("cortex" => [1, 3], "input" => [0, 1, 2])

    # Errors: unknown key, self reference, unknown set name.
    @test throws_with(() -> _resolve_node_set(c, "bad_key"), "layer")
    @test throws_with(() -> _resolve_node_set(c, "self_loop"), "recursi")
    @test throws_with(() -> _resolve_node_set(c, "nope"), "nope")
end

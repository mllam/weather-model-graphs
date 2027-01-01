import networkx as nx

from weather_model_graphs.diagnostics import GraphDiagnostics, graph_diagnostics


def test_empty_graph():
    assert graph_diagnostics(nx.DiGraph()) == GraphDiagnostics(0, 0, 0, {}, {})


def test_directed_components_and_isolates():
    graph = nx.DiGraph()
    graph.add_edges_from([("a", "b"), ("b", "a"), ("a", "c")])
    graph.add_node("isolated")

    assert graph_diagnostics(nx.freeze(graph)) == GraphDiagnostics(
        weak_components=2,
        strong_components=3,
        isolated_nodes=1,
        in_degree_counts={0: 1, 1: 3},
        out_degree_counts={0: 2, 1: 1, 2: 1},
    )


def test_one_way_grid_to_mesh_edges():
    graph = nx.DiGraph()
    graph.add_edges_from([("grid1", "mesh"), ("grid2", "mesh")])
    summary = graph_diagnostics(graph)
    assert summary.weak_components == 1
    assert summary.strong_components == 3
    assert summary.isolated_nodes == 0
    assert summary.in_degree_counts == {0: 2, 2: 1}
    assert summary.out_degree_counts == {0: 1, 1: 2}

def second_neighbors(edge_index, num_nodes, exclude_direct=True):
    neighbors = [set() for _ in range(num_nodes)]
    for source, target in edge_index.t().tolist():
        neighbors[source].add(target)

    second = []
    for i in range(num_nodes):
        two_hop = set()
        for j in neighbors[i]:
            two_hop.update(neighbors[j])
        two_hop.discard(i)
        if exclude_direct:
            two_hop.difference_update(neighbors[i])
        second.append(torch.tensor(sorted(two_hop), dtype=torch.long))
    return second


def second_neighbor_edge_index(edge_index, num_nodes,
                               exclude_direct=True):
    second = second_neighbors(edge_index, num_nodes, exclude_direct)
    sources, targets = [], []
    for i, nodes in enumerate(second):
        sources.extend(nodes.tolist())
        targets.extend([i] * len(nodes))
    return torch.tensor([sources, targets], dtype=torch.long)


def get_nn_nnn_edges(edge_index_nearest, num_nodes):
    edge_index_second = second_neighbor_edge_index(
        edge_index_nearest, num_nodes, exclude_direct=False)
    edge_index = torch.cat([edge_index_nearest, edge_index_second], dim=1)
    edge_type = torch.cat([
        torch.zeros(edge_index_nearest.size(1), dtype=torch.long),
        torch.ones(edge_index_second.size(1), dtype=torch.long)
    ])
    return edge_index, edge_type


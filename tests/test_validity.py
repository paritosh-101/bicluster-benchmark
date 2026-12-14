from bench.validity import is_valid, split_valid


def test_two_column_bicluster_invalid():
    assert not is_valid(([0, 1, 2, 3], [0, 1]))


def test_one_row_bicluster_invalid():
    assert not is_valid(([5], [0, 1, 2, 3]))


def test_three_by_three_valid():
    assert is_valid(([0, 1, 2], [3, 4, 5]))


def test_split_valid_counts():
    sol = [([0, 1, 2], [0, 1, 2]), ([0, 1], [0, 1, 2]), ([0, 1, 2, 3], [7, 8])]
    valid, n_invalid = split_valid(sol)
    assert valid == [([0, 1, 2], [0, 1, 2])] and n_invalid == 2


def test_empty_solution():
    assert split_valid([]) == ([], 0)

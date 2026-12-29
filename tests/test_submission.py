import csv
import numpy as np
import pytest
from src.submission import read_candidate


def test_candidate_reader(tmp_path):
    path = tmp_path/'candidate.csv'
    with path.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['square_id','x','y','angle'])
        w.writerow([1, 2, 0, 0])
        w.writerow([0, 0, 0, 0])
    a = read_candidate(path, 2)
    assert a.shape == (2,3)
    assert np.allclose(a[:,0], [0,2])
    with pytest.raises(ValueError):
        read_candidate(path, 3)

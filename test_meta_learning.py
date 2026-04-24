import pandas as pd
from fingerprint import generate_detailed_fingerprint

def test_fingerprint_generation():
    df = pd.DataFrame({"A": [1, 2, 3, None, 5]})
    fp = generate_detailed_fingerprint(df)
    
    assert "hash" in fp
    assert fp["metrics"]["n_rows"] == 5
    assert fp["metrics"]["missing_ratio"] == 0.2
"""Dữ liệu giả có dạng dataset2 (cột URL, Label: 0 = hợp lệ, 1 = phishing). Chỉ để kiểm thử."""
from __future__ import annotations

import random
import string

import pandas as pd


def _word(rng, n=None):
    return "".join(rng.choices(string.ascii_lowercase, k=n or rng.randint(4, 10)))


def make_synthetic_raw(n_domains: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for i in range(n_domains):
        legit = i % 2 == 0
        dom = _word(rng) + str(i)
        for _ in range(rng.randint(1, 4)):
            if legit:
                url = f"https://www.{dom}.{rng.choice(['com', 'org', 'net'])}"
                if rng.random() < 0.2:
                    url += "/" + _word(rng)
            else:
                scheme = rng.choice(["http", "https"])
                host = (f"{rng.randint(1, 255)}.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 255)}"
                        if rng.random() < 0.15 else f"{_word(rng)}-{_word(rng)}.{dom}.{rng.choice(['xyz', 'top', 'com'])}")
                url = (f"{scheme}://{host}/{_word(rng)}/{_word(rng)}.php"
                       f"?id={rng.randint(1000, 99999)}&session={_word(rng, 12)}")
            rows.append((url, 0 if legit else 1))
    rows += [("", 0), ("not a url", 1), (rows[0][0], 1)]  # rỗng, khoảng trắng, nhãn mâu thuẫn
    df = pd.DataFrame(rows, columns=["URL", "Label"])
    df.insert(0, "FILENAME", range(len(df)))
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)

import unittest

import numpy as np
import pandas as pd

from credit_risk.data import make_split
from credit_risk.features import RAW_FEATURES, CreditFeatures


def fixture():
    values = {column: 1 for column in RAW_FEATURES}
    values.update({"LIMIT_BAL": 50000, "AGE": 30, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1})
    return pd.DataFrame([values])


class InputContractTests(unittest.TestCase):
    def test_original_uci_aliases_and_reordered_columns(self):
        raw = fixture()
        expected = CreditFeatures().fit_transform(raw)
        aliases = raw.rename(columns=dict(zip(RAW_FEATURES, [f"X{i}" for i in range(1, 24)])))
        aliases = aliases[aliases.columns[::-1]]
        pd.testing.assert_frame_equal(expected, CreditFeatures().fit_transform(aliases))

    def test_missing_column_and_invalid_limit_fail_explicitly(self):
        with self.assertRaisesRegex(ValueError, "Missing required"):
            CreditFeatures().fit_transform(fixture().drop(columns="AGE"))
        raw = fixture()
        raw["LIMIT_BAL"] = 0
        with self.assertRaisesRegex(ValueError, "positive"):
            CreditFeatures().fit_transform(raw)

    def test_duplicate_inputs_stay_in_one_split(self):
        records = pd.concat([fixture()] * 400, ignore_index=True)
        records["AGE"] = np.repeat(np.arange(200), 2)
        records["DEFAULT"] = np.repeat(np.arange(200) % 2, 2)
        parts, keys = make_split(records)
        membership = {}
        for name, indices in parts.items():
            for key in keys.loc[indices]:
                membership.setdefault(key, set()).add(name)
        self.assertTrue(all(len(names) == 1 for names in membership.values()))
        self.assertEqual(sum(map(len, parts.values())), len(records))


if __name__ == "__main__":
    unittest.main()


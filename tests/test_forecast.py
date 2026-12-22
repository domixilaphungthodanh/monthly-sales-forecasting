import unittest
import hashlib
import numpy as np
import pandas as pd
import forecast as f


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.y = f.load()
        cls.result = f.evaluate(cls.y)

    def test_snapshot(self):
        raw = (f.ROOT/"data/table.txt").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "3a31546f25e70a3d266c44b401f604d328c214e25d65e03046b290f07e27adf8")
        self.assertEqual(self.y.iloc[-1],664718)

    def test_horizons(self):
        _,log,scores,rank,test,future = self.result
        self.assertEqual(len(log),1080)
        self.assertTrue((log.groupby(["model","h"]).size()==60).all())
        self.assertTrue((log.month < test.index.min()).all())
        self.assertTrue(((log.month.dt.to_period("M").astype(int) -
                          log.origin.dt.to_period("M").astype(int))==log.h).all())
        self.assertTrue((scores.RMSE >= scores.MAE).all())
        self.assertEqual(rank.index[0],"Holt-Winters")
        self.assertTrue(future.index.equals(pd.date_range("2026-11-01",periods=3,freq="MS")))
        np.testing.assert_allclose(future,[664852.15,733063.76,599840.06],atol=.01,rtol=0)

    def test_no_holdout_leakage(self):
        modified = self.y.copy()
        modified.iloc[-3:] *= 2
        p,log,_,rank,test,_ = f.evaluate(modified)
        self.assertEqual(p,self.result[0])
        pd.testing.assert_frame_equal(log,self.result[1])
        pd.testing.assert_series_equal(rank,self.result[3])
        pd.testing.assert_frame_equal(test.iloc[:,1:],self.result[4].iloc[:,1:])

    def test_seasonal_reference(self):
        _,log,*_ = self.result
        ref = log[log.model=="Seasonal Naive"]
        np.testing.assert_array_equal(ref.prediction,self.y.loc[ref.month-pd.DateOffset(years=1)])


if __name__ == "__main__":
    unittest.main()

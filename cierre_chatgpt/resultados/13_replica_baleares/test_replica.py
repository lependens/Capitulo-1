"""Controles sintéticos, sin acceder a ficheros de estudios."""
import unittest
import numpy as np
import pandas as pd
from replica import weekly, contrast, LIMIT, add_mixes

class TestReplica(unittest.TestCase):
    def test_week_only_complete(self):
        d=pd.DataFrame({'station_code':['A']*13,'date':pd.date_range('2026-01-05',periods=13),'pm':1.,'HGB':2.})
        w=weekly(d,['HGB']); self.assertEqual(len(w),1); self.assertEqual(w.pm.iloc[0],7); self.assertEqual(w.HGB.iloc[0],14)
    def test_paired_constant_errors(self):
        d=pd.DataFrame([(str(s),pd.Timestamp('2026-01-01'),1.,2.,3.) for s in range(9)],columns=['station_code','date','pm','a','b'])
        r=contrast(d,'a','b','2026'); self.assertEqual(r['n_blocks'],9); self.assertEqual(r['wins'],9)
        for k in ('delta','block_lo','block_hi','jack_lo','jack_hi'): self.assertAlmostEqual(r[k],-1.)
    def test_mixes(self):
        d=add_mixes(pd.DataFrame({'HGB':[2.], 'IDW':[4.], 'AHC':[6.], 'OM':[8.]})); self.assertEqual(d.MEDIA.iloc[0],3.); self.assertEqual(d.MIX_AHC.iloc[0],5.); self.assertEqual(d.MIX_CRUDO.iloc[0],6.)
    def test_cutoff(self): self.assertEqual(str(LIMIT.date()),'2026-10-31')

if __name__=='__main__': unittest.main()

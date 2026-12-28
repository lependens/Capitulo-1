import unittest
from extremadura_noche import normalize,COLUMNS
from test_extremadura_noche import ConversionTests
class SoilTests(unittest.TestCase):
 def test_soil_and_base_mapping(self):
  fixture=ConversionTests();fixture.setUp(); row=fixture.row+['11,26'];headers=fixture.h+['Tª S. 10 cm (ºC)']; result=dict(zip(COLUMNS,normalize('BA206',headers,row)))
  self.assertEqual(result['TempSuelo1'],'11.26');self.assertEqual(result['TempSuelo2'],'');self.assertEqual(result['EtPMon'],'3.08');self.assertEqual(result['PePMon'],'0.10');self.assertEqual(result['Estacion'],'BA206')
 def test_unknown_extra_rejected(self):
  fixture=ConversionTests();fixture.setUp()
  with self.assertRaises(ValueError): normalize('BA206',fixture.h+['Otra variable'],fixture.row+['3'])
if __name__=='__main__': unittest.main()

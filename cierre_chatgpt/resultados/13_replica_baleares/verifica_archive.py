"""Compara la entrada histórica original (03.2) con la extendida de 03.5, sin usar datos posteriores al corte."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd

p=argparse.ArgumentParser()
p.add_argument('original',type=Path)
p.add_argument('actual',type=Path)
a=p.parse_args()
old=pd.read_csv(a.original).query('date <= "2025-12-31"').sort_values(['station_code','date']).reset_index(drop=True)
new=pd.read_csv(a.actual).query('date <= "2025-12-31"').sort_values(['station_code','date']).reset_index(drop=True)
result={'original_sha256':hashlib.sha256(a.original.read_bytes()).hexdigest(),'actual_sha256':hashlib.sha256(a.actual.read_bytes()).hexdigest(),'n_original':len(old),'n_actual':len(new),'identicos_todas_columnas':old.equals(new)}
assert result['original_sha256']=='41a790d69617aad44458d5314195023e301d26fa2eda6378e3678f51f05ba660'
assert old.equals(new)
print(json.dumps(result,indent=2))

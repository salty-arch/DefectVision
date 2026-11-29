"""Known dataset references for explicit demos; never used to compute predictions."""
import json
from pathlib import Path
from src.config import ROOT


def demo_reference(source,category,data_root=None):
    if not isinstance(source,Path):return None  # Arbitrary uploads have no known truth.
    source = source.resolve()
    path = ROOT/'assets/examples/manifest.json'
    if path.exists():
        records = json.loads(path.read_text(encoding='utf-8'))['examples']
        for record in records:
            if (ROOT/record['path']).resolve()==source and record['category']==category:
                return dict(reference_label=int(record['known_label']),reference_defect=record['defect_type'],
                    reference_source='Fixed MVTec AD demonstration annotation')
    if data_root is not None:
        test = (Path(data_root)/category/'test').resolve()
        if test in source.parents and len(source.relative_to(test).parts)==2:
            defect = source.parent.name
            return dict(reference_label=int(defect!='good'),reference_defect=defect,
                reference_source='Original MVTec AD test annotation')
    return None

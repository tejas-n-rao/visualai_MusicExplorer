"""Extend the foundation report with CLAP semantic experiments."""
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE","1")
from music_genome.settings import CACHE
from music_genome.dataset import load_manifest, manifest_fingerprint, file_hash
from music_genome.features import load_features, cache_path
from music_genome.analysis.foundation import semantic
from music_genome.encoders import AudioEncoder

if __name__ == "__main__":
    path=CACHE/'analysis/foundation.json'
    report=json.loads(path.read_text())
    tracks=load_manifest()
    if report['manifest_sha256']!=manifest_fingerprint(tracks): raise ValueError('Recompute foundation analysis first.')
    for name in ('CLAP',):
        print('Extending',name,flush=True)
        matrix,config=load_features(name,tracks)
        if report['models'][name]['feature_sha256']!=file_hash(cache_path(name)): raise ValueError('Features changed.')
        if name=='CLAP':
            encoder=AudioEncoder('CLAP')
            if any(encoder.config[k]!=config[k] for k in encoder.config): raise ValueError('Text encoder differs from corpus.')
            result,prompts,bank=semantic.prepare(matrix,tracks,encoder)
            bank_path=path.parent/'clap_text_bank.npz'
            temporary=bank_path.with_suffix('.tmp')
            with temporary.open('wb') as stream:
                np.savez_compressed(stream,prompts=prompts,vectors=bank,manifest_sha256=report['manifest_sha256'],feature_sha256=report['models'][name]['feature_sha256'])
            temporary.replace(bank_path)
            result['bank_sha256']=file_hash(bank_path)
            report['models'][name]['semantic']=result
            del encoder
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)
    print('Saved extended experiments.',flush=True)

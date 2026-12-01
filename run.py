from pathlib import Path
import os,runpy
r=Path(__file__).resolve().parent
os.environ.setdefault('OR_EMBEDDING_DIR',str(r/'models/e5'))
os.environ.setdefault('OR_STUDIO_STATE',str(r/'runtime'))
if not (Path(os.environ['OR_EMBEDDING_DIR'])/'model.onnx').is_file():
    raise SystemExit('Missing E5 model. Run python scripts/download_models.py --embedding-only or set OR_EMBEDDING_DIR.')
import sys
sys.path.insert(0,str(r/'app'))
runpy.run_path(str(r/'app/server.py'),run_name='__main__')

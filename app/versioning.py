from pathlib import Path
import hashlib
def release_fingerprint(folder):
    digest=hashlib.sha256()
    for path in sorted(Path(folder).iterdir(),key=lambda p:p.name):
        if path.is_file() and path.suffix in {'.py','.html','.css','.js'}:
            digest.update(path.name.encode());digest.update(path.read_bytes())
    return digest.hexdigest()
def instance_id(folder):return hashlib.sha256(str(Path(folder).resolve()).casefold().encode()).hexdigest()[:16]

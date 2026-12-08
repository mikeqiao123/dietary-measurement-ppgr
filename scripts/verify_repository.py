"""Verify tracked release bytes and parse scripts without importing legacy runners."""
from pathlib import Path
import ast,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
def main():
 manifest=json.loads((ROOT/'provenance/release_file_manifest.json').read_text());bad=[]
 for name,digest in manifest.items():
  f=ROOT/name
  if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=digest:bad.append(name)
 for p in (ROOT/'src').rglob('*.py'):ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
 for p in (ROOT/'scripts').glob('*.py'):ast.parse(p.read_text(),filename=str(p))
 assert not bad,bad;print(f'{len(manifest)} release file hashes and source syntax verified')
if __name__=='__main__':main()

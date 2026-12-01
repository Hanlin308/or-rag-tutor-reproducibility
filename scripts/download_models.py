from pathlib import Path
import argparse,urllib.request,hashlib
r=Path(__file__).resolve().parents[1]/'models'
p=argparse.ArgumentParser();p.add_argument('--embedding-only',action='store_true');args=p.parse_args()
files=[('Xenova/multilingual-e5-small','761b726dd34fb83930e26aab4e9ac3899aa1fa78','onnx/model.onnx','e5/model.onnx','4aa845c27760e06e9a686b9d8b5d440eae4b6612cd09e5b522b716d3941f77ff'),('Xenova/multilingual-e5-small','761b726dd34fb83930e26aab4e9ac3899aa1fa78','tokenizer.json','e5/tokenizer.json','0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39')]
if not args.embedding_only:
    for n,h in [(1,'dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db'),(2,'539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a')]:
        name=f'qwen2.5-7b-instruct-q4_k_m-0000{n}-of-00002.gguf'
        files.append(('Qwen/Qwen2.5-7B-Instruct-GGUF','bb5d59e06d9551d752d08b292a50eb208b07ab1f',name,'qwen/'+name,h))
for repo,rev,name,relative,expected in files:
    target=r/relative;target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        print('Downloading',relative,flush=True)
        temporary=target.with_suffix(target.suffix+'.part')
        urllib.request.urlretrieve(f'https://huggingface.co/{repo}/resolve/{rev}/{name}',temporary)
        temporary.replace(target)
    h=hashlib.sha256()
    with target.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    if h.hexdigest()!=expected:raise SystemExit('Checksum mismatch: '+relative)
    print('Verified',relative,flush=True)

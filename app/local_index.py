"""Portable SQLite FTS5 + normalized E5 hybrid index, no staged-project imports."""
from pathlib import Path
import os,json,hashlib,sqlite3
import numpy as np
import jieba
import onnxruntime as ort
from tokenizers import Tokenizer
class LocalIndex:
    def __init__(self,storage):
        self.root=Path(storage);self.root.mkdir(parents=True,exist_ok=True)
        assets=Path(os.environ.get('OR_EMBEDDING_DIR',r'C:/deepseekworkplace/运筹学智能导学系统_交接资料/阶段成果/03_最小系统实现_20261106/models'))
        if not (assets/'model.onnx').is_file():raise RuntimeError('Set OR_EMBEDDING_DIR to the directory containing model.onnx and tokenizer.json')
        self.tokenizer=Tokenizer.from_file(str(assets/'tokenizer.json'));self.tokenizer.enable_padding();self.tokenizer.enable_truncation(max_length=480)
        options=ort.SessionOptions();options.intra_op_num_threads=2
        self.model=ort.InferenceSession(str(assets/'model.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
        self.records=[];self.vectors=None
    def encode(self,texts,query=False):
        tokens=self.tokenizer.encode_batch([('query: ' if query else 'passage: ')+t for t in texts])
        ids=np.array([t.ids for t in tokens],dtype=np.int64);mask=np.array([t.attention_mask for t in tokens],dtype=np.int64)
        feed={'input_ids':ids,'attention_mask':mask,'token_type_ids':np.zeros_like(ids)}
        output=self.model.run(None,{i.name:feed[i.name] for i in self.model.get_inputs()})[0]
        if output.ndim==3:output=(output*mask[:,:,None]).sum(1)/np.maximum(mask.sum(1)[:,None],1)
        output=output.astype('float32');return output/np.maximum(np.linalg.norm(output,axis=1,keepdims=True),1e-12)
    def build(self,records):
        self.records=records;self.vectors=self.encode([x['text'] for x in records])
        self.snapshot=hashlib.sha256(json.dumps(records,sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:16]
        with sqlite3.connect(self.root/'retrieval.sqlite') as c:
            c.execute('CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(id UNINDEXED,text)');c.execute('DELETE FROM passages')
            c.executemany('INSERT INTO passages VALUES(?,?)',[(x['chunk_id'],' '.join(jieba.cut(x['text']))) for x in records])
        (self.root/'corpus.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf8')
        np.save(self.root/'vectors.npy',self.vectors)
    def load(self,snapshot=None):
        if not self.records:raise ValueError('no published snapshot')
        if snapshot and snapshot!=self.snapshot:raise ValueError('index snapshot mismatch')
        return {'snapshot_id':self.snapshot,'records':self.records},self.vectors,None
    def search(self,query,mode,limit,snapshot):
        self.load(snapshot);scores=self.vectors@self.encode([query],True)[0]
        dense=list(np.argsort(-scores,kind='stable')[:20]);terms=[t.strip() for t in jieba.cut(query) if t.strip()]
        expression=' OR '.join('"'+t.replace('"','""')+'"' for t in terms)
        with sqlite3.connect(self.root/'retrieval.sqlite') as c:
            lexical=[row[0] for row in c.execute('SELECT id FROM passages WHERE passages MATCH ? ORDER BY bm25(passages) LIMIT 20',(expression,))] if expression else []
        merged={}
        for ids in [[self.records[i]['chunk_id'] for i in dense],lexical]:
            for rank,key in enumerate(ids,1):merged[key]=merged.get(key,0)+1/(60+rank)
        return self.snapshot,[{'chunk_id':key,'score':score} for key,score in sorted(merged.items(),key=lambda x:(-x[1],x[0]))[:limit]]

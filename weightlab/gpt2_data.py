"""Reproducible, bounded-memory GPT-2 data download/preparation (FineWeb-Edu).

Run `python -m weightlab.gpt2_data prepare --help`. No corpus is bundled.
The output is compatible with predict_gpt2's memory-mapped NPY loader.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
from importlib.metadata import version
from itertools import islice
from contextlib import contextmanager

import numpy as np

OFFICIAL = 'HuggingFaceFW/fineweb-edu'
PRETOKENIZED = 'gpjt/fineweb-edu-gpt2-tokens'
EOS = 50256
VOCAB = 50257
DTYPE = np.dtype('<u2')
CHUNK = 4_000_000  # 8 MB for uint16
FORMAT = 'weightlab-gpt2-data-v1'


def count_arg(text):
    if text.lower() == 'all':
        return None
    m = re.fullmatch(r'([0-9]+)([kKmMbB]?)', text)
    if not m or int(m[1]) == 0:
        raise argparse.ArgumentTypeError('positive integer, e.g. 100M, 1B, or all')
    return int(m[1]) * {'': 1, 'k': 10**3, 'm': 10**6, 'b': 10**9}[m[2].lower()]


def atomic_json(path, obj):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w') as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(temp, path)
    # Make rename durable on POSIX, too.
    fd = os.open(path.parent, os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def locked(root):
    # Linux/macOS; prevents concurrent writers to one data directory.
    import fcntl
    root.mkdir(parents=True, exist_ok=True)
    with (root/'.lock').open('a') as f:
        try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError(f'another preparation is using {root}')
        yield


def source_manifest(args):
    if args.source == 'local':
        files = [{'path': str(Path(p).resolve()), 'sha256': file_hash(p)} for p in args.local_jsonl]
        return {'kind': 'local-jsonl', 'files': files}
    from huggingface_hub import HfApi
    api = HfApi()
    repo = OFFICIAL if args.source == 'fineweb' else PRETOKENIZED
    sha = api.dataset_info(repo, revision=args.revision).sha
    if not sha:
        raise RuntimeError('could not resolve immutable dataset revision')
    if args.source == 'fineweb':
        prefix = 'sample/' + args.sample.removeprefix('sample-') + '/'
        files = sorted(f for f in api.list_repo_files(repo, repo_type='dataset', revision=sha)
                       if f.startswith(prefix) and f.endswith('.parquet'))
        if not files: raise RuntimeError(f'no Parquet shards under {prefix}')
        return {'kind': 'fineweb', 'repo': repo, 'revision': sha, 'sample': args.sample,
                'files': files, 'license': 'ODC-By-1.0'}
    return {'kind': 'pretokenized', 'repo': repo, 'revision': sha,
            'files': ['train.safetensors', 'validation.safetensors'], 'license': 'ODC-By-1.0'}


def fetch(source, name, cache):
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(source['repo'], name, repo_type='dataset',
                                revision=source['revision'], cache_dir=cache))


def doc_batches(source, item, cache, batch_size, skip):
    """Yield (next raw row offset, documents); resume by row within the pinned shard."""
    if source['kind'] == 'local-jsonl':
        with open(item['path'], encoding='utf-8') as f:
            rows = islice(f, skip, None)
            offset = skip
            while True:
                lines = list(islice(rows, batch_size))
                if not lines: break
                docs = [json.loads(line)['text'] for line in lines]
                offset += len(lines)
                yield offset, docs
        return
    import pyarrow.parquet as pq
    path = fetch(source, item, cache)
    pf = pq.ParquetFile(path)
    offset = 0
    # Skip complete row groups without reading their data; avoid re-tokenizing.
    for group in range(pf.num_row_groups):
        end = offset + pf.metadata.row_group(group).num_rows
        if end <= skip:
            offset = end; continue
        for batch in pf.iter_batches(batch_size=batch_size, row_groups=[group], columns=['text']):
            end = offset + batch.num_rows
            if end > skip:
                docs = batch.column(0).slice(max(0, skip-offset)).to_pylist()
                yield end, docs
            offset = end


def split_for(text, seed, validation_bps):
    # Exact duplicate text always belongs to the same split, even across shards.
    # Not near-duplicate removal. Stable across budgets, independent of Python hash().
    h = hashlib.blake2b(text.encode('utf-8'), digest_size=8,
                        key=seed.to_bytes(8, 'little')).digest()
    return 'val' if int.from_bytes(h, 'little') % 10_000 < validation_bps else 'train'


def reached(state, budgets):
    return all(budgets[k] is not None and state['counts'][k] >= budgets[k] for k in ('train','val'))


def commit(root, state, handles):
    for f in handles.values():
        f.flush(); os.fsync(f.fileno())
    atomic_json(root/'progress.json', state)


def process_documents(root, state, options, tokenizer, batches=doc_batches):
    """Append raw tokens and checkpoint only after both split files are durable.

    On restart, discard all uncommitted bytes before resuming at the saved cursor.
    A final document may be truncated to meet an exact token budget.
    """
    budgets = options['budgets']
    handles = {}
    try:
        for split in ('train', 'val'):
            p = root/f'{split}.partial.raw'
            f = p.open('r+b' if p.exists() else 'w+b'); handles[split] = f
            expected = state['counts'][split]*DTYPE.itemsize
            if f.seek(0, os.SEEK_END) < expected:
                raise RuntimeError(f'{p} shorter than committed progress; refusing to resume')
            f.truncate(expected); f.seek(expected)
        if reached(state,budgets): return
        source = state['source']
        for i in range(state['shard'], len(source['files'])):
            skip = state['row'] if i == state['shard'] else 0
            print(f'shard {i+1}/{len(source["files"])} row {skip}', flush=True)
            for offset, docs in batches(source, source['files'][i], options['cache'], options['batch_docs'], skip):
                for split in ('train', 'val'):
                    remaining = None if budgets[split] is None else budgets[split] - state['counts'][split]
                    if remaining == 0: continue
                    selected = [x for x in docs if isinstance(x,str) and x.strip() and
                                split_for(x,options['split_seed'],options['validation_bps']) == split]
                    if not selected: continue
                    for ids in tokenizer.encode_ordinary_batch(selected, num_threads=options['threads']):
                        n = len(ids)+1 if remaining is None else min(len(ids)+1,remaining)
                        if n == 0: break
                        # Ordinary encoding treats literal special-token strings as text.
                        a = np.asarray((ids+[EOS])[:n],dtype=DTYPE)
                        if int(a.max()) >= VOCAB: raise ValueError('unexpected tokenizer ID')
                        handles[split].write(a.tobytes())
                        state['counts'][split] += n
                        state['documents'][split] += 1
                        if remaining is not None:
                            remaining -= n
                            if remaining == 0: break
                state.update(shard=i,row=offset)
                commit(root,state,handles)
                if reached(state,budgets): return
            state.update(shard=i+1,row=0)
            commit(root,state,handles)
        state['exhausted'] = True
        commit(root,state,handles)
    finally:
        for f in handles.values(): f.close()


def safe_token_array(path):
    """Map the documented single-tensor U16 safetensors payload, without loading it.

    Strict header/offset validation; no pickle, torch allocation or unsafe deserialization.
    """
    size = path.stat().st_size
    with path.open('rb') as f:
        raw = f.read(8)
        if len(raw)!=8: raise ValueError('short safetensors header')
        n = struct.unpack('<Q',raw)[0]
        if not 2 <= n <= min(100_000_000,size-8): raise ValueError('invalid header length')
        header = json.loads(f.read(n))
    if set(header)-{'tokens','__metadata__'} or 'tokens' not in header:
        raise ValueError('expected only the tokens tensor')
    t=header['tokens']; shape=t['shape']; offsets=t['data_offsets']
    if (t['dtype']!='U16' or len(shape)!=1 or type(shape[0]) is not int or shape[0]<1
            or offsets != [0, shape[0]*2] or size != 8+n+shape[0]*2):
        raise ValueError('unexpected uint16 safetensors shape/offsets/size')
    return np.memmap(path,mode='r',dtype=DTYPE,offset=8+n,shape=(shape[0],))


def write_npy(root, split, a, budget):
    n = len(a) if budget is None else min(len(a),budget)
    if n < 2: raise ValueError(f'{split} has fewer than two tokens')
    tmp = root/f'{split}.npy.tmp'
    target = np.lib.format.open_memmap(tmp, mode='w+', dtype=DTYPE, shape=(n,))
    h=hashlib.sha256(); lo=VOCAB; hi=-1
    for off in range(0,n,CHUNK):
        arr=a[off:min(off+CHUNK,n)]
        lo=min(lo,int(arr.min())); hi=max(hi,int(arr.max()))
        if lo<0 or hi>=VOCAB: raise ValueError(f'{split}: invalid token ID')
        target[off:off+len(arr)]=arr
        h.update(arr.tobytes())
    target.flush(); del target
    with tmp.open('r+b') as f: os.fsync(f.fileno())
    os.replace(tmp,root/f'{split}.npy')
    return {'tokens':n,'payload_bytes':2*n,'sha256_uint16_le':h.hexdigest(),
            'min_id':lo,'max_id':hi,'file':f'{split}.npy'}


def publish(root,state,options):
    splits={}
    for split in ('train','val'):
        budget=options['budgets'][split]
        if state['source']['kind']=='pretokenized':
            name='train.safetensors' if split=='train' else 'validation.safetensors'
            a=safe_token_array(fetch(state['source'],name,options['cache']))
        else:
            n=state['counts'][split]
            if n<2: raise ValueError(f'{split} empty or too small; increase source size or change split')
            a=np.memmap(root/f'{split}.partial.raw',mode='r',dtype=DTYPE,shape=(n,))
        if budget is not None and len(a)<budget:
            raise ValueError(f'{split}: source exhausted with {len(a):,} tokens; requested {budget:,}. Use a larger sample or all; choose a new output directory.')
        splits[split]=write_npy(root,split,a,budget)
        del a
    manifest={'format':FORMAT,'tokenizer':'gpt2','vocab':VOCAB,'eos_id':EOS,'dtype':'<u2',
              'source':state['source'],'request':state['request'],'splits':splits,
              'split_policy':('upstream pretokenized split (not independently audited)' if state['source']['kind']=='pretokenized'
                              else 'BLAKE2b exact-text hash; document-level split, no near-dedup'),
              'documents':state['documents'] if state['source']['kind']!='pretokenized' else None,
              'tokenizer_version':state.get('tokenizer_version')}
    atomic_json(root/'data.json',manifest)  # completion marker, published last
    for split in ('train','val'):
        (root/f'{split}.partial.raw').unlink(missing_ok=True)
    (root/'progress.json').unlink(missing_ok=True)
    print(json.dumps(manifest,indent=2),flush=True)
    return manifest


def prepare(args):
    root=Path(args.out)
    if args.source=='pretokenized' and args.sample!='sample-10BT': raise ValueError('pretokenized release is the 10BT sample only')
    if args.source=='local' and not args.local_jsonl: raise ValueError('--source local requires --local-jsonl')
    if args.source!='local' and args.local_jsonl: raise ValueError('--local-jsonl is only for --source local')
    if not (0<args.validation_bps<10_000 and 0<=args.split_seed<2**64 and args.batch_docs>0 and args.threads>0):
        raise ValueError('invalid split, seed, batch-docs or threads')
    request={'source':args.source,'revision_requested':args.revision,'sample':args.sample,
             'local_jsonl':[str(Path(p).resolve()) for p in args.local_jsonl],
             'budgets':{'train':args.train_tokens,'val':args.val_tokens},
             'split_seed':args.split_seed,'validation_bps':args.validation_bps}
    options=request | {'threads':args.threads,'batch_docs':args.batch_docs,'cache':args.cache_dir}
    with locked(root):
        if (root/'data.json').exists():
            raise FileExistsError(f'{root} already completed; use verify or a new --out')
        p=root/'progress.json'
        if p.exists():
            state=json.loads(p.read_text())
            if state['request']!=request: raise ValueError('resume requires the same source and token budgets/split settings')
            if args.source=='local' and source_manifest(args)!=state['source']:
                raise ValueError('local source files changed since checkpoint')
        else:
            if any((root/f).exists() for f in ('train.npy','val.npy','train.partial.raw','val.partial.raw')):
                raise RuntimeError('unrecognized partial data; choose a fresh directory')
            state={'source':source_manifest(args),'request':request,'counts':{'train':0,'val':0},
                   'documents':{'train':0,'val':0},'shard':0,'row':0}
            atomic_json(p,state)
        if args.source!='pretokenized':
            import tiktoken
            state['tokenizer_version']=state.get('tokenizer_version',version('tiktoken'))
            if state['tokenizer_version']!=version('tiktoken'):
                raise ValueError('resume with the original tiktoken version')
            atomic_json(p,state)
            process_documents(root,state,options,tiktoken.get_encoding('gpt2'))
        return publish(root,state,options)


def verify(root):
    root=Path(root); m=json.loads((root/'data.json').read_text())
    if m.get('format')!=FORMAT: raise ValueError('unsupported manifest')
    for split in ('train','val'):
        a=np.load(root/f'{split}.npy',mmap_mode='r',allow_pickle=False); r=m['splits'][split]
        if a.dtype!=DTYPE or a.shape!=(r['tokens'],): raise ValueError(f'{split} shape/dtype mismatch')
        h=hashlib.sha256(); lo=VOCAB; hi=-1
        for i in range(0,len(a),CHUNK):
            v=a[i:i+CHUNK]; h.update(v.tobytes()); lo=min(lo,int(v.min())); hi=max(hi,int(v.max()))
        if h.hexdigest()!=r['sha256_uint16_le'] or lo<0 or hi>=VOCAB or (lo,hi)!=(r['min_id'],r['max_id']):
            raise ValueError(f'{split} integrity mismatch')
        print(f'{split}: {len(a):,} tokens verified')
    return m


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    d=sub.add_parser('prepare'); d.add_argument('--out',required=True)
    d.add_argument('--source',choices=['fineweb','pretokenized','local'],default='fineweb')
    d.add_argument('--sample',choices=['sample-10BT','sample-100BT','sample-350BT'],default='sample-10BT')
    d.add_argument('--revision',default='main',help='resolved to immutable commit on first run')
    d.add_argument('--train-tokens',type=count_arg,default=100_000_000)
    d.add_argument('--val-tokens',type=count_arg,default=1_000_000)
    d.add_argument('--validation-bps',type=int,default=100,help='1%% of documents by exact-text hash; fineweb/local only')
    d.add_argument('--split-seed',type=int,default=1234)
    d.add_argument('--cache-dir'); d.add_argument('--local-jsonl',nargs='+',default=[])
    d.add_argument('--batch-docs',type=int,default=512); d.add_argument('--threads',type=int,default=min(8,os.cpu_count() or 1))
    v=sub.add_parser('verify'); v.add_argument('--data',required=True)
    a=p.parse_args()
    if a.command=='prepare': prepare(a)
    else: verify(a.data)


if __name__=='__main__': main()

"""Download the THINGS derivatives and ORHA recordings; rerun to resume interrupted files."""
from pathlib import Path
import concurrent.futures as cf
import hashlib
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent / 'datasets'
ROOT.mkdir(exist_ok=True)
ARIA = next((ROOT.parent/'download_tools').glob('aria2*/aria2c.exe'), None)
LOCK = threading.Lock()
STATE = {}

def acquire_download_lock():
    """The OS releases this file lock if the owner exits or is terminated."""
    gate=(ROOT/'.download.lock').open('a+b')
    gate.seek(0,2)
    if gate.tell()==0:
        gate.write(b'0'); gate.flush()
    gate.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(gate.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(gate.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        gate.close()
        raise RuntimeError('Another dataset download or repair is already running.')
    return gate

def partial_bytes(p):
    part=p.with_name(p.name+'.part')
    if not part.exists(): return 0
    control=part.with_name(part.name+'.aria2')
    if not control.exists(): return min(part.stat().st_size, 16*1024*1024)
    log=p.with_name(p.name+'.download.log')
    if log.exists():
        with log.open('rb') as f:
            f.seek(max(0,log.stat().st_size-8192))
            tail=f.read().decode('utf-8',errors='replace')
        matches=re.findall(r'\[#[0-9a-f]+ ([0-9.]+)(B|KiB|MiB|GiB)/',tail)
        if matches:
            number,unit=matches[-1]
            return int(float(number)*{'B':1,'KiB':1024,'MiB':1024**2,'GiB':1024**3}[unit])
    return 0

def fetch(url):
    with urllib.request.urlopen(url, timeout=90) as r:
        return r.read()

def prepare():
    items = []
    osf = json.loads(fetch('https://api.osf.io/v2/nodes/anp5v/files/osfstorage/?page[size]=100'))
    for f in osf['data']:
        a = f['attributes']
        if re.fullmatch(r'sub-\d\d.zip', a['name']):
            items.append(dict(dataset='THINGS-EEG2_17ch_100Hz', path=a['name'],
                url=f['links']['download'], size=a['size'], sha256=a['extra']['hashes']['sha256']))
    assert len(items) == 10
    token = ''
    while True:
        u = 'https://s3.amazonaws.com/openneuro.org?list-type=2&prefix=ds005363/&max-keys=1000'
        if token:
            u += '&continuation-token='+urllib.parse.quote(token,safe='')
        x = ET.fromstring(fetch(u))
        ns = {'s':'http://s3.amazonaws.com/doc/2006-03-01/'}
        for f in x.findall('s:Contents',ns):
            key=f.findtext('s:Key',namespaces=ns)
            if key.endswith('/'):
                continue
            etag=f.findtext('s:ETag',namespaces=ns).strip('"')
            item=dict(dataset='ORHA_ds005363',path=key.removeprefix('ds005363/'),
                size=int(f.findtext('s:Size',namespaces=ns)),
                url='https://s3.amazonaws.com/openneuro.org/'+urllib.parse.quote(key,safe='/'))
            if re.fullmatch('[0-9a-f]{32}',etag):
                item['md5']=etag
            items.append(item)
        token=x.findtext('s:NextContinuationToken',namespaces=ns)
        if not token:
            break
    (ROOT/'download_manifest.json').write_text(json.dumps(items,indent=2),encoding='utf-8')
    return items

def verify(p,item):
    if not p.exists() or p.stat().st_size != item['size']:
        return False
    algo='sha256' if 'sha256' in item else 'md5' if 'md5' in item else None
    if algo:
        h=hashlib.new(algo)
        with p.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024*1024),b''):
                h.update(block)
        return h.hexdigest()==item[algo]
    return True

def download(item):
    key=item['dataset']+'/'+item['path']
    p=ROOT/item['dataset']/item['path']
    p.parent.mkdir(parents=True,exist_ok=True)
    part=p.with_name(p.name+'.part')
    with LOCK:
        STATE[key]='checking'
    if verify(p,item):
        with LOCK: STATE[key]='verified'
        return True
    if p.exists():
        raise RuntimeError('Existing final file failed validation: '+str(p))
    for attempt in range(4):
        with LOCK: STATE[key]='downloading'
        log=p.with_name(p.name+'.download.log')
        with log.open('ab') as err:
            command = [str(ARIA),'--continue=true','--auto-file-renaming=false','--allow-overwrite=true',
                '--stop-with-process='+str(os.getpid()),
                '--file-allocation=none','--split=8','--max-connection-per-server=8',
                '--min-split-size=8M','--max-tries=5','--retry-wait=5','--connect-timeout=30',
                '--timeout=90','--summary-interval=0','--console-log-level=warn',
                '--download-result=hide','--dir='+str(p.parent),'--out='+part.name,item['url']] if ARIA else ['curl','--fail','--location','--silent','--show-error',
                '--connect-timeout','30','--speed-limit','1024','--speed-time','90',
                '--retry','3','--retry-delay','3','--continue-at','-',
                '--output',str(part),item['url']]
            result=subprocess.run(command,stderr=err,stdout=err)
        with LOCK: STATE[key]='verifying'
        if result.returncode==0 and verify(part,item):
            part.replace(p)
            with LOCK: STATE[key]='verified'
            return True
        with LOCK: STATE[key]='retrying'
        time.sleep(3)
    with LOCK: STATE[key]='failed'
    return False

def main():
    items=prepare()
    print(f'Manifest: {len(items)} files, {sum(x["size"] for x in items)/1e9:.3f} GB',flush=True)
    started=time.time()
    # Start both sources immediately, then fill remaining slots with EEG2 and ORHA.
    groups = [[x for x in items if x['dataset']==ds] for ds in ['THINGS-EEG2_17ch_100Hz','ORHA_ds005363']]
    items = [g[i] for i in range(max(map(len,groups))) for g in groups if i < len(g)]
    with cf.ThreadPoolExecutor(max_workers=16) as pool:
        pending={pool.submit(download,x):x for x in items}
        while pending:
            done,_=cf.wait(pending,timeout=25,return_when=cf.FIRST_COMPLETED)
            for f in done:
                item=pending.pop(f)
                try:
                    if not f.result(): print('FAILED '+item['dataset']+'/'+item['path'],flush=True)
                except Exception as e:
                    with LOCK: STATE[item['dataset']+'/'+item['path']]='failed'
                    print('ERROR '+str(e),flush=True)
            stats={}
            for item in items:
                ds=item['dataset']; st=stats.setdefault(ds,dict(bytes=0,total=0,verified=0,files=0))
                p=ROOT/ds/item['path']; part=p.with_name(p.name+'.part')
                st['total']+=item['size']; st['files']+=1
                st['bytes']+=p.stat().st_size if p.exists() else partial_bytes(p)
                st['verified']+=STATE.get(ds+'/'+item['path'])=='verified'
            report=dict(elapsed_seconds=round(time.time()-started),datasets=stats,states=dict(STATE))
            (ROOT/'download_status.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
            if not done or not pending:
                print(' | '.join(f'{ds}: {s["bytes"]/1e9:.2f}/{s["total"]/1e9:.2f} GB, {s["verified"]}/{s["files"]} verified' for ds,s in stats.items()),flush=True)
    failed=[k for k,v in STATE.items() if v!='verified']
    print('COMPLETE' if not failed else 'INCOMPLETE: '+str(failed),flush=True)
    return 1 if failed else 0

if __name__=='__main__':
    with acquire_download_lock():
        raise SystemExit(main())

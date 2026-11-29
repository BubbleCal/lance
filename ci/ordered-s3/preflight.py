"""Exercise the full worker against finite, process-local S3 semantics on loopback."""
from collections import Counter
from datetime import datetime, timezone
from email.utils import format_datetime
from hashlib import md5
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import parse_qs, unquote, urlsplit
import xml.etree.ElementTree as ET

from oracle import check_cell

HOST='127.0.0.1'
PORT=28743
PREFIX='yang-agent-b4-delord-offline'
BUCKET='preflight'
objects={}
counts=Counter()
lock=threading.Lock()
class Fixture(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def log_message(self,*args):
        pass
    def fields(self):
        url=urlsplit(self.path)
        path=unquote(url.path).strip('/').split('/',1)
        assert path[0]==BUCKET,self.path
        assert self.headers.get('Authorization','').startswith('AWS4-HMAC-SHA256 ')
        key=path[1] if len(path)==2 else ''
        if key:assert key.startswith(PREFIX+'/')
        return key,parse_qs(url.query,keep_blank_values=True)
    def reply(self,status,body=b'',etag=None):
        self.send_response(status)
        if etag:self.send_header('ETag',etag)
        self.send_header('Last-Modified',format_datetime(datetime(2024,1,1,tzinfo=timezone.utc),usegmt=True))
        self.send_header('Content-Length',str(len(body)));self.end_headers()
        if body:self.wfile.write(body)
    def do_PUT(self):
        key,_=self.fields();body=self.rfile.read(int(self.headers['Content-Length']))
        assert self.headers['If-None-Match']=='*'
        with lock:
            assert key not in objects,key
            objects[key]=body;counts['put']+=1
        self.reply(200,etag='"'+md5(body).hexdigest()+'"')
    def do_GET(self):
        key,query=self.fields()
        if query.get('list-type')==['2']:
            prefix=query.get('prefix',[''])[0]
            assert prefix.startswith(PREFIX+'/')
            root=ET.Element('ListBucketResult');ET.SubElement(root,'Name').text=BUCKET;ET.SubElement(root,'Prefix').text=prefix
            ET.SubElement(root,'IsTruncated').text='false'
            with lock:
                for k,value in sorted(objects.items()):
                    if k.startswith(prefix):
                        item=ET.SubElement(root,'Contents')
                        for field,text in [('Key',k),('LastModified','2024-01-01T00:00:00.000Z'),('ETag','"'+md5(value).hexdigest()+'"'),('Size',str(len(value))),('StorageClass','STANDARD')]:
                            ET.SubElement(item,field).text=text
                counts['list']+=1
            self.reply(200,ET.tostring(root))
        else:
            with lock:
                body=objects[key];counts['get']+=1
            self.reply(200,body,'"'+md5(body).hexdigest()+'"')
    def do_DELETE(self):
        key,_=self.fields()
        with lock:
            assert key in objects,key
            del objects[key];counts['delete']+=1
        self.reply(204)
    def do_POST(self):
        _,q=self.fields();assert 'delete' in q
        root=ET.fromstring(self.rfile.read(int(self.headers['Content-Length'])))
        keys=[node.text for node in root.iter() if node.tag.split('}')[-1]=='Key'];assert 1<=len(keys)<=1000
        reply=ET.Element('DeleteResult')
        with lock:
            for k in keys:
                assert k.startswith(PREFIX+'/') and k in objects
                del objects[k];ET.SubElement(ET.SubElement(reply,'Deleted'),'Key').text=k
            counts['bulk']+=1
        self.reply(200,ET.tostring(reply))

class Server(ThreadingHTTPServer):
    request_queue_size=256
    daemon_threads=True

def wait_file(path,proc):
    deadline=time.monotonic()+55
    while not path.is_file():
        if proc.poll() is not None or time.monotonic()>=deadline:
            raise RuntimeError(f'{path.name} missing; worker exit={proc.poll()}')
        time.sleep(.025)
    return json.loads(path.read_text())

def main():
    exe=Path(sys.argv[1]).resolve();sha=sys.argv[2]
    assert {k.split(':')[0].strip() for k in Path('/proc/net/dev').read_text().splitlines() if ':' in k}=={'lo'}
    assert not any(k in os.environ for k in ('AWS_SESSION_TOKEN','AWS_WEB_IDENTITY_TOKEN_FILE','AWS_ROLE_ARN'))
    env={'PATH':os.environ['PATH'],'HOME':'/nonexistent','AWS_ACCESS_KEY_ID':'preflight','AWS_SECRET_ACCESS_KEY':'preflight','AWS_EC2_METADATA_DISABLED':'true','AWS_REGION':'us-east-1','B4_S3_BUCKET':BUCKET,'B4_SEMANTIC_LOOPBACK':'1','LANCE_IO_THREADS':'64','RUST_BACKTRACE':'1'}
    with Server((HOST,PORT),Fixture) as server, tempfile.TemporaryDirectory() as tmp:
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        for mode in ('equal','late','native'):
            d=Path(tmp)/mode;d.mkdir()
            state='hot' if mode!='equal' else 'cold'
            arm='baseline' if sha.startswith('2d2b') else 'candidate'
            args=[mode,'p001-'+state+'-'+arm,state,PREFIX]
            before=counts.copy()
            subprocess.run([str(exe),'seed',*args],cwd=d,env=env,check=True,timeout=60)
            proc=subprocess.Popen([str(exe),'serve',*args],cwd=d,env=env)
            try:
                ready=wait_file(d/'ready',proc);assert ready['sha']==sha and ready['hot']==(state=='hot')
                assert ready['route']==('provider-native' if mode=='native' else 'public-generic-wrapper')
                wall=time.time_ns();(d/'go').touch()
                data=wait_file(d/'load-done',proc)
                records=check_cell(data,mode,wall)
                (d/'verify').touch();assert wait_file(d/'verified',proc)==dict(semantic=True,active=0,visible=23,write_readbacks=22)
                (d/'stop').touch();assert proc.wait(timeout=10)==0
                delta=counts-before
                assert delta['get']==22+22+int(state=='hot') and delta['list']==1
                expected=320 if mode=='equal' else 296 if mode=='late' else 1009
                assert delta['put']==expected+1+22 and delta['delete']==(0 if mode=='native' else expected) and delta['bulk']==(3 if mode=='native' else 0)
                print(json.dumps(dict(product=sha,mode=mode,synthetic_role='offline',route_counts=data['route_counts'],logical_records=len(records),write_readbacks=22,loopback_http=dict(delta),passed=True)),flush=True)
            finally:
                if proc.poll() is None:proc.kill();proc.wait()
        server.shutdown()

if __name__=='__main__':
    main()

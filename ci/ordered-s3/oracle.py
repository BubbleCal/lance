"""Validate one completed cell independently of its S3 transport."""
from collections import Counter


def check_cell(data,mode,wall):
    a,b,b_ms={"equal":(160,160,0),"late":(288,8,160),"native":(1001,8,0)}[mode]
    native=mode=="native"
    assert data['route_counts']==([0,2] if native else [2,0])
    offset=(data['wall_ns']-wall)/1e6
    assert 0<=offset<1000
    trace=data['trace']; wire=[r for r in trace if r['event']=='http']
    actual=[r for r in wire if not r['synthetic']]; synthetic=[r for r in wire if r['synthetic']]
    assert all(200 <= r['status'] < 300 and r['dispatch_us'] is not None and r['signed'] for r in actual)
    assert len(synthetic)==int(mode=='late') and all(r['status']==503 and r['key']=='a-0002' and r['op']=='a' and r['dispatch_us'] is None for r in synthetic)
    assert Counter(r['method'] for r in actual)==({'GET':22,'PUT':22,'POST':3} if native else {'GET':22,'PUT':22,'DELETE':a+b})
    assert all(r['bulk']==(r['method']=='POST') for r in actual)
    expected={'a':a,'b':b}
    for role,n in expected.items():
        keys=[f'{role}-{i:04}' for i in range(n)]
        for event in ['pull','deliver']:
            assert [r['key'] for r in trace if r['event']==event and r['op']==role]==keys
        if native: assert sum(r['op']==role and r['bulk'] for r in actual)==(n+999)//1000
        else: assert Counter(r['key'] for r in actual if r['op']==role and r['method']=='DELETE')==Counter(keys)
    planned=[0,60,120,180,240,300,360,420,480,540,600,780,980,1180,1380,1580,1780,2180,2680,3080,3580,4080]
    records=[]
    for r in data['streams']:
        rid=r['op'];retry=int(mode=='late' and rid=='a')
        assert r['keys']==expected[rid] and r['scheduled_us']==(b_ms*1000 if rid=='b' else 0)
        assert r['scheduled_us']<=r['submit_us']<=r['first_us']<=r['eof_us']
        records.append(dict(id=rid,kind='write',start_ms=r['scheduled_us']/1000,end_ms=offset+r['eof_us']/1000,attempts=1+retry,rejected_attempts=retry,committed_rows=r['keys']))
    for r in data['mixed']:
        action,num=r['id'].split('-');write=action=='put'; assert action in ('get','put')
        assert r['kind']==('write' if write else 'read') and r['scheduled_us']==(planned[int(num)]+7*write)*1000
        assert r['scheduled_us']<=r['submit_us']<=r['end_us']
        assert sum(w['op']==r['id'] and w['method']==action.upper() for w in actual)==1
        obj=dict(id=r['id'],kind=r['kind'],start_ms=r['scheduled_us']/1000,end_ms=offset+r['end_us']/1000,attempts=1,rejected_attempts=0)
        if write:obj['committed_rows']=1
        records.append(obj)
    assert len(records)==len({r['id'] for r in records})==46
    return records

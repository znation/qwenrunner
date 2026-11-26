import subprocess,os,sys,time,json,urllib.request,threading
D='/home/zach/qwenrunner/third_party/dspark'; R='/home/zach/qwenrunner'; OUT=D+'/bench/paired.jsonl'
text=open(R+'/data/ppl_corpus.txt').read(); src=open(R+'/scripts/guard.py').read()
M=D+'/Inkling-2-Mini-DSpark-'
def ds(q,n,x=''): return f'--spec-type draft-dspark -md {M}{q}.gguf -devd none -ngld 0 --spec-draft-n-max {n} {x}'.split()
ARMS={'base':[], 'q8n2':ds('Q8_0',2),'q8n3':ds('Q8_0',3),'q4n2':ds('Q4_0',2),'q8n2gpu':f'--spec-type draft-dspark -md {M}Q4_0.gguf -devd Vulkan0 -ngld 99 -ctkd q4_0 -ctvd q4_0 --spec-draft-n-ubatch 16 --spec-draft-n-max 2'.split()}
TASKS={'code':'Write a Python LRU cache class with get, put and a short unittest.','edit':'Add type hints to this code and return the full edited code:\n'+src[:2500],'explain':'Explain how TCP congestion control works.'}
hz=os.sysconf('SC_CLK_TCK')
def tot(): 
    v=list(map(int,open('/proc/stat').readline().split()[1:9])); return sum(v)-v[3]-v[4]
def pc(pid):
    try: f=open(f'/proc/{pid}/stat').read().rsplit(')',1)[1].split(); return int(f[11])+int(f[12])
    except Exception: return 0
def vram(): return int(open('/sys/class/drm/card0/device/mem_info_vram_used').read())>>20
def quiet(maxw):
    t0=time.time()
    while time.time()-t0<maxw:
        a=tot(); time.sleep(4); 
        if (tot()-a)/hz/4<1.2: return True
    return False
def post(path,b,t=400): return json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8084'+path,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=t))
rounds=int(sys.argv[1]); names=sys.argv[2].split(',')
for rnd in range(rounds):
  for ti,(task,q) in enumerate(list(TASKS.items())):
    order=names[(rnd+ti)%len(names):]+names[:(rnd+ti)%len(names)]
    for arm in order:
        q_ok=quiet(120); row=dict(arm=arm,task=task,rnd=rnd,quiet=q_ok,base_vram=vram())
        env=dict(os.environ,LD_LIBRARY_PATH=f'{D}/build/bin:{R}/tools/local/usr/lib/x86_64-linux-gnu')
        cmd=['python3',R+'/scripts/guard.py','--cap-mib','5500','--min-avail-mib','2048','--label','p','--log',D+'/bench/p.srv','--',D+'/build/bin/llama-server','-m',R+'/models/Inkling-2-Mini-IQ4_NL.gguf']+'--fit off -ctk q4_0 -ctv q4_0 -fa on --jinja --host 127.0.0.1 --port 8084 -np 1 -c 65536 -t 8 -dev Vulkan0 -ngl 99 --no-op-offload -ub 64 -cmoe'.split()+ARMS[arm]
        p=subprocess.Popen(cmd,env=env,stdout=open(D+'/bench/p.out','w'),stderr=subprocess.STDOUT,start_new_session=True); pk=[0]; stop=threading.Event()
        def samp():
            while not stop.wait(.3): pk[0]=max(pk[0],vram())
        th=threading.Thread(target=samp); th.start()
        try:
            for i in range(90):
                try: urllib.request.urlopen('http://127.0.0.1:8084/health',timeout=1); break
                except Exception: time.sleep(1)
                if p.poll() is not None: raise RuntimeError('server exited (guard/crash)')
            pid=next(int(x) for x in subprocess.run(['pgrep','-x','llama-server'],capture_output=True,text=True).stdout.split() if '8084' in open(f'/proc/{x}/cmdline').read())
            post('/completion',{'prompt':'2 + 2 =','n_predict':8,'temperature':0})
            def measure(fn):
                a,b,t=tot(),pc(pid),time.time(); j=fn(); d=time.time()-t
                return j,round(((tot()-a)-(pc(pid)-b))/hz/d,2)
            j,f=measure(lambda:post('/completion',{'prompt':text[:4000],'n_predict':1,'temperature':0,'cache_prompt':False}))
            row.update(pp=round(j['timings']['prompt_per_second'],2),pp_foreign=f)
            j,f=measure(lambda:post('/v1/chat/completions',{'messages':[{'role':'user','content':q}],'max_tokens':160,'temperature':0}))
            t=j['timings']; m=j['choices'][0]['message']; row.update(tg=round(t['predicted_per_second'],2),n=t['predicted_n'],acc=t.get('draft_n_accepted'),drafted=t.get('draft_n'),tg_foreign=f,text=((m.get('reasoning_content') or '')+(m.get('content') or ''))[:400])
        except Exception as e: row['error']=repr(e)[:100]
        finally:
            stop.set(); th.join(); p.terminate()
            try: p.wait(20)
            except Exception: os.killpg(p.pid,9)
            time.sleep(2)
        row['peak']=pk[0]; open(OUT,'a').write(json.dumps(row)+'\n')

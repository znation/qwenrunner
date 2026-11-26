#!/usr/bin/env python3
"""Inkling default config under guard.py: gen/prompt speed with Vega clocks and
foreign CPU sampled during generation.
usage: probe_vega_clocks.py OUT.jsonl ROUNDS 'LABEL:ENV=V,ENV=V:EXTRA ARGS' ..."""
import subprocess,os,sys,time,json,urllib.request,threading,re,signal
R='/home/zach/qwenrunner'; DEV='/sys/class/drm/card0/device/'; PORT='8084'; hz=os.sysconf('SC_CLK_TCK')
text=open(R+'/data/ppl_corpus.txt').read()
def clk(f): return int(re.search(r'(\d+)Mhz \*',open(DEV+f).read()).group(1))
def vram(): return int(open(DEV+'mem_info_vram_used').read())>>20
def busy():
    v=list(map(int,open('/proc/stat').readline().split()[1:9])); return sum(v)-v[3]-v[4]
def own(pid):
    f=open(f'/proc/{pid}/stat').read().rsplit(')',1)[1].split(); return int(f[11])+int(f[12])
def post(b): return json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{PORT}/completion',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=400))
def quiet(m=90):
    t=time.time()
    while time.time()-t<m:
        a=busy(); time.sleep(3)
        if (busy()-a)/hz/3<1.2: return True
    return False
out,rounds=sys.argv[1],int(sys.argv[2]); arms=[a.split(':',2) for a in sys.argv[3:]]
for rnd in range(rounds):
  for lab,e,x in arms[rnd%len(arms):]+arms[:rnd%len(arms)]:
    row=dict(arm=lab,rnd=rnd,quiet=quiet(),base_vram=vram())
    env=dict(os.environ,LD_LIBRARY_PATH=f'{R}/build/bin:{R}/tools/local/usr/lib/x86_64-linux-gnu',**dict(kv.split('=') for kv in e.split(',') if kv))
    cmd=['python3',R+'/scripts/guard.py','--cap-mib','5500','--min-avail-mib','2048','--label',lab,'--log',f'/tmp/inkling_probe.srv','--',R+'/build/bin/llama-server','-m',R+'/models/Inkling-2-Mini-IQ4_NL.gguf']+f'--fit off -ctk q4_0 -ctv q4_0 -fa on --jinja --host 127.0.0.1 --port {PORT} -np 1 -c 65536 -t 8 -dev Vulkan0 -ngl 99 --no-op-offload -ub 64 {x} -cmoe'.split()
    p=subprocess.Popen(cmd,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT,start_new_session=True)
    S=[];pk=[0];stop=threading.Event()
    def samp():
        while not stop.wait(.2): S.append((time.time(),clk('pp_dpm_sclk'),clk('pp_dpm_mclk'))); pk[0]=max(pk[0],vram())
    th=threading.Thread(target=samp);th.start()
    try:
        for i in range(90):
            try: urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health',timeout=1);break
            except Exception: time.sleep(1)
            if p.poll() is not None: raise RuntimeError('server exited')
        pid=next(x for x in subprocess.run(['pgrep','-x','llama-server'],capture_output=True,text=True).stdout.split() if PORT in open(f'/proc/{x}/cmdline').read())
        post(dict(prompt='2 + 2 =',n_predict=16,temperature=0))
        for k,b in (('pp',dict(prompt=text[:4000],n_predict=1,temperature=0,cache_prompt=False)),('tg',dict(prompt='Once upon a time',n_predict=128,temperature=0,ignore_eos=True,cache_prompt=False))):
            a,o,t=busy(),own(pid),time.time(); j=post(b)['timings']; d=time.time()-t
            s=[x for x in S if x[0]>t]
            row[k]=round(j['prompt_per_second' if k=='pp' else 'predicted_per_second'],2); row[k+'_foreign']=round((busy()-a-(own(pid)-o))/hz/d,2); row[k+'_cores']=round((own(pid)-o)/hz/d,2)
            row[k+'_sclk']=round(sum(x[1] for x in s)/len(s)); row[k+'_mclk']=round(sum(x[2] for x in s)/len(s))
    except Exception as ex: row['error']=repr(ex)[:90]
    finally:
        stop.set();th.join()
        p.terminate()
        try:p.wait(20)
        except Exception: os.killpg(p.pid,9)
        time.sleep(2)
    row['peak']=pk[0];print(json.dumps(row),flush=True);open(out,'a').write(json.dumps(row)+'\n')

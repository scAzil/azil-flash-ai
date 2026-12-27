"""Run only in a new private working folder with trusted binaries."""
import os,json,time,psutil,subprocess as sp,sys,threading,shutil
from pathlib import Path
root=Path.cwd().parent
config=json.loads(Path(sys.argv[1]).read_text())
disk=config['disk']
def counter():
    d=psutil.disk_io_counters(perdisk=True).get(disk)
    return d.read_bytes if d else None
def run(folder,version,exe,model,args):
    folder.mkdir()
    assert shutil.disk_usage(folder).free>5*2**30
    lib=root/('engine-b13709' if version=='0' else 'build-azil-v01/bin/Release' if version=='1' else 'Expert_v0'+('7' if version=='9' else version)+'/bin')
    env={k:v for k,v in os.environ.items() if not k.startswith(('AZIL_','LLAMA_','GGML_'))}
    env.update(PATH=str(lib)+';'+env['PATH'],AZIL_EXPERT_PROFILE=str(root/'Expert_v07/profile.txt'),AZIL_MOE_PIN_MAX_MIB='8064',LLAMA_MOE_CACHE_DIRECT_IO='1',LLAMA_MOE_CACHE_WARMUP='0',AZIL_LIB=str(lib))
    if version in '01':env.pop('AZIL_EXPERT_PROFILE')
    data=[]
    start=time.monotonic()
    with (folder/'log').open('w') as log,(folder/'events').open('w') as events:
        proc=sp.Popen([str(exe),str(model),*args],cwd=folder,env=env,stdout=sp.PIPE,stderr=log,text=True)
        obj=psutil.Process(proc.pid)
        def observe():
            psutil.cpu_percent()
            while proc.poll() is None:
                try:
                    gpu=sp.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=4,creationflags=sp.CREATE_NO_WINDOW)
                    data.append([time.monotonic()-start,obj.memory_info().rss,psutil.cpu_percent(),*map(int,gpu.strip().split(','))])
                except (psutil.Error,ValueError,OSError,sp.SubprocessError):pass
                time.sleep(2)
        t=threading.Thread(target=observe,daemon=True)
        t.start()
        timer=threading.Timer(600,proc.kill)
        timer.start()
        try:
            for line in proc.stdout:
                print(json.dumps([time.monotonic()-start,counter(),line.strip()]),file=events,flush=True)
                if line.startswith(('WALL','ARM','RESULT')):print(folder.name,line.strip(),flush=True)
            assert proc.wait()==0,folder
        finally:
            timer.cancel()
            if proc.poll() is None:proc.kill()
            t.join(6)
            (folder/'samples').write_text(json.dumps(data))
if __name__=='__main__':
    assert __debug__
    model=Path(sys.argv[2]).resolve()
    assert model.is_file()
    print(counter(),flush=True)
    out=Path(sys.argv[3])
    out.mkdir()
    for i,v in enumerate(config['order']):
        run(out/f'{i:02}-{v}',v,Path(config.get('exe','ref.exe')).resolve(),model,[config.get('arms',v)])

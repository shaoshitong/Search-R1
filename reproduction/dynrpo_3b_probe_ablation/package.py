"""Create a checksum-verified source archive of the committed ablation code only."""
import hashlib, io, subprocess, sys, tarfile
from pathlib import Path

def git(*args):
    return subprocess.check_output(['git',*args],cwd=Path(__file__).resolve().parent)

def main():
    rev=git('rev-parse','HEAD').decode().strip()
    prefix=git('rev-parse','--show-prefix').decode().strip()
    files=sorted(git('ls-files','--','.').decode().splitlines())
    if git('status','--porcelain','--','.'):raise SystemExit('commit changes before archiving')
    listing=[]
    with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as arc:
        def add(name,data):
            entry=tarfile.TarInfo(name);entry.size=len(data)
            entry.mode=0o700 if name.endswith('.sh') else 0o600
            arc.addfile(entry,io.BytesIO(data))
        for file in files:
            assert file.endswith(('.py','.sh','.md')) and '/' not in file
            data=git('show',rev+':'+prefix+file)
            add(file,data)
            listing.append(hashlib.sha256(data).hexdigest()+'  '+file+'\n')
        add('SHA256SUMS',''.join(listing).encode())
    print(rev,file=sys.stderr)

if __name__=='__main__':main()

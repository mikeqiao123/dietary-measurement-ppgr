"""Stage analyses in a fresh directory; source packages are never modified."""
from pathlib import Path
import argparse,shutil,subprocess,sys
REPO=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('task',choices=['primary-check','primary-full','equal-mae','cross-cohort']);p.add_argument('--author-bundle',type=Path,required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--jobs',type=int,default=1);a=p.parse_args();bundle=a.author_bundle.resolve();work=a.work.resolve()
 if work.exists():raise SystemExit('Use a new --work directory; existing runs are not overwritten.')
 work.mkdir(parents=True);cmd=[]
 if a.task.startswith('primary'):
  shutil.copytree(REPO/'src/primary_ac400',work,dirs_exist_ok=True);shutil.copytree(bundle/'data/cgmacros_ac400',work/'inputs');cmd=[sys.executable,str(work/'run_ac_rf400.py')]
  if a.task=='primary-check':cmd+=['--check-only']
 elif a.task=='equal-mae':
  shutil.copytree(REPO/'src/dual_stage7',work,dirs_exist_ok=True);cmd=[sys.executable,str(work/'run_cgmacros_equal_mae.py'),'--inputs',str(bundle/'data/cgmacros_handoff'),'--out',str(work/'results')]
 elif a.task=='cross-cohort':
  shutil.copytree(REPO/'src/dual_stage8',work,dirs_exist_ok=True);cmd=[sys.executable,str(work/'run_stage8.py'),'--cg',str(bundle/'source_archives/CGMacros_PPGR_Seamless_Handoff_20261113 (1).zip'),'--sh',str(bundle/'source_archives/DFoodTJ_Shanghai_PPGR_Stage5_v1.0.zip'),'--jobs',str(a.jobs)]
 else:
  raise SystemExit('Unsupported public task; granular plotting assets are withheld from this release.')
 print('Running',a.task,flush=True);subprocess.run(cmd,cwd=work,check=True)
if __name__=='__main__':main()

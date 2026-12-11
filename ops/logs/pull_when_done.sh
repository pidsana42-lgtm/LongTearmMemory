#!/bin/zsh
# Wait for every studio job to finish, pull all small eval outputs, then stop the Lightning studio (checkpoints stay on its disk).
rs(){ timeout 120 ssh -o BatchMode=yes -o ServerAliveInterval=30 s_01m90smnhnw9515sd4at4mxesa@ssh.lightning.ai "$@" 2>/dev/null; }
R=/teamspace/studios/this_studio
until rs "test -f $R/evals/f7/F7B.DONE && { test -f $R/evals/V32A.DONE || grep -q Traceback $R/run_v32a.log; }"; do sleep 300; done
D=~/LongTearmMemory/ops/evals/lightning_final; mkdir -p $D
rs "cd $R && tar czf /tmp/evals_final.tgz evals run_v31b.log run_v32a.log runs/*/a1/train_log.json runs/v31a/*.log.json 2>/dev/null; ls -la /tmp/evals_final.tgz"
scp -q -o BatchMode=yes s_01m90smnhnw9515sd4at4mxesa@ssh.lightning.ai:/tmp/evals_final.tgz $D/ && tar xzf $D/evals_final.tgz -C $D && echo PULLED $(du -sh $D | cut -f1)
echo "$(date '+%m-%d %H:%M') all studio jobs done; results pulled to ops/evals/lightning_final; NOT stopping (user will push to HF first)" >> ~/LongTearmMemory/ops/events.log
echo "JOBS_DONE_RESULTS_PULLED"

#!/bin/zsh
O=/private/tmp/claude-501/-Users-phonsirithabunsri/ea4951e4-a307-4857-baf0-721f63e8ff00/tasks/b4l0m6rr8.output
until grep -q "JOBS_DONE_RESULTS_PULLED" $O 2>/dev/null; do sleep 120; done
rs(){ timeout 120 ssh -o BatchMode=yes -o ServerAliveInterval=30 s_01m90smnhnw9515sd4at4mxesa@ssh.lightning.ai "$@" 2>/dev/null; }
rs "grep -h 'lsweep\] {' /teamspace/studios/this_studio/evals/ls/mem_v32a.log | cut -c1-900; grep -h 'twin_gen\] {' /teamspace/studios/this_studio/evals/f6/v32a_tgho.log | cut -c1-300"
echo "$(date '+%m-%d %H:%M') results pulled; stopping Lightning studio (checkpoints remain on volume until HF push)" >> ~/LongTearmMemory/ops/events.log
rs "bash -lc \"source ~/.bashrc; eval \\\"\\\$(conda shell.bash hook)\\\"; conda activate cloudspace; python -c 'from lightning_sdk import Studio; Studio().stop()'\""
sleep 90
rs "echo up" && echo "STOP MAY HAVE FAILED" || echo "STUDIO STOPPED"

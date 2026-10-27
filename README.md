# SISSO SDM project
- Python with SISSO++ is at /usr/local/bin/sisso-python (conda env "sisso"). Always use it.
- Run long jobs with nohup in the background, writing to <outdir>/console.log.
- Check progress only with `cat <outdir>/run_status.txt` or `tail -n 20 <outdir>/progress.log`. Never print whole logs.
- When a run finishes, commit <outdir>/summary.csv, progress.log and each target's models/ folder.
  Do not commit feature_space/ if it is larger than 50 MB. Push to a new branch.

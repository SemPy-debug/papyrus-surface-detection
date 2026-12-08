#!/usr/bin/env bash
# job_queue.sh — runs the one job described in /content/job.env (written by colab_resume.sh): an optional pre-step (PRE,
# a shell command run before training, e.g. replacing the training labels; its failure is final: '<TAG> FAIL pre-step'),
# then colab_branch.sh TAG TRAINER. Refuses to start while another training runs on this session.
cd /content; Q=/content/logs/queue.out; mkdir -p /content/logs
set -a; . /content/job.env; set +a
A=/content/logs/arm_$TAG.out
if pgrep -f "nnunetv2.run.run_trainin[g]" > /dev/null; then
  echo "$(date +%H:%M:%S) queue refused: a training already runs on this session" >> $Q; exit 1; fi
echo "$(date +%H:%M:%S) queue start (job $TAG${RESUME:+, restart $RESUME})" >> $Q
if [ -n "${PRE:-}" ]; then
  echo "$(date +%H:%M:%S) $TAG pre-step: $PRE" >> $A
  if ! bash -c "$PRE" >> /content/logs/pre_$TAG.log 2>&1; then
    echo "$(date +%H:%M:%S) $TAG FAIL pre-step (see /content/logs/pre_$TAG.log)" >> $A
    echo "$(date +%H:%M:%S) queue done" >> $Q; exit 1
  fi
  echo "$(date +%H:%M:%S) $TAG pre-step done: $(tail -1 /content/logs/pre_$TAG.log)" >> $A
fi
bash ./colab_branch.sh $TAG $TRAINER
echo "$(date +%H:%M:%S) queue done" >> $Q

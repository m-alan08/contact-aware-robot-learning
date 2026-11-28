#!/bin/bash
# Wait until this pod's agent sessions end, then upload its runs and logs to the archive receiver on the network volume
# (scripts/archive_server.py). Run under runpod_guard.sh so the pod terminates once the archive is stored:
#   runpod_guard.sh 480 0 bash archive_runs.sh /workspace/runs/a002 a002_runs https://<receiver>-8000.proxy.runpod.net/<token>
# The pod is released only when the receiver's sha256 equals the local one; a failed upload or a mismatch keeps the
# pod alive until the guard's time cap, so the data can still be recovered by hand.
set -uo pipefail
RUNS=$1
NAME=$2
URL=$3
while pgrep -f '[s]ession.py' > /dev/null; do sleep 60; done
tar czf /tmp/$NAME.tgz $RUNS /workspace/logs
sha256sum /tmp/$NAME.tgz | cut -d' ' -f1 > /tmp/$NAME.tgz.sha256
for i in 1 2 3 4 5; do
  c=$(curl -s -o /dev/null -w '%{http_code}' -T /tmp/$NAME.tgz $URL/$NAME.tgz)
  [ "$c" = 201 ] || [ "$c" = 409 ] && break      # 409: an earlier attempt already stored it (files appear only when complete)
  sleep 60
done
if [ "$c" != 201 ] && [ "$c" != 409 ]; then echo "upload failed ($c); waiting for the time cap"; sleep infinity; fi
got=$(curl -s $URL/$NAME.tgz)                    # sha256 the receiver computed while storing it
if [ "$got" != "$(cat /tmp/$NAME.tgz.sha256)" ]; then echo "checksum mismatch ($got); waiting for the time cap"; sleep infinity; fi
echo "archived $NAME sha256 $got"

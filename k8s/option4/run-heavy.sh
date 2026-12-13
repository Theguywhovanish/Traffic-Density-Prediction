#!/bin/bash
# Run one Kubernetes Spark batch application inside the existing Spark budget.
set -euo pipefail
namespace=traffic-option4
kind=${1:?Usage: run-heavy.sh analytics|graph|ml|compact|quality|modes [from and to UTC dates or fixture directory]}
case "$kind" in analytics|graph|ml|compact|quality|modes) ;; *) exit 2 ;; esac
exec 9>/tmp/traffic-option4-spark.lock
flock -n 9
name="option4-$kind-$(date +%s)"
deployment=$(kubectl -n "$namespace" get deployment spark-driver -o json)
replicas=$(jq -r '.spec.replicas' <<<"$deployment")
scope=$(kubectl -n "$namespace" get configmap option4-config -o jsonpath='{.data.TRAFFIC_NAMESPACE}')
deadline=${OPTION4_BATCH_DEADLINE_SECONDS:-1800}
if [[ "$kind" == modes ]]; then
  args=$(jq -cn --arg fixture "${2:?Missing HDFS fixture directory}" --arg run "$name" '["modes",$fixture,$run]')
else
  request=$(jq -cn --arg kind "$kind" --arg id "$name" --arg scope "$scope" \
    --arg start "${2:-}" --arg end "${3:-}" \
    '{kind:$kind,_id:$id,namespace:$scope} + (if $start != "" or $end != "" then {from:$start,to:$end} else {} end)')
  args=$(jq -cn --arg kind "$kind" --arg request "$request" '[$kind,$request]')
fi
wait_for_spark_release() {
  local attempts=90
  while [[ -n "$(kubectl -n "$namespace" get pods -l 'app=spark-driver' -o name)" ||
           -n "$(kubectl -n "$namespace" get pods -l 'spark-role=executor' -o name)" ]]; do
    if (( --attempts <= 0 )); then return 1; fi
    sleep 2
  done
}
restore() {
  local result=$?
  trap - EXIT
  if kubectl -n "$namespace" get job "$name" >/dev/null 2>&1; then
    kubectl -n "$namespace" logs "job/$name" --all-containers=true || true
    kubectl -n "$namespace" delete job "$name" --wait=true --timeout=120s || result=1
  fi
  if wait_for_spark_release; then
    kubectl -n "$namespace" scale deployment/spark-driver --replicas="$replicas" || result=1
  else
    printf 'Spark pods remain. Check the namespace before restoring the live Spark Deployment.\n' >&2
    result=1
  fi
  exit "$result"
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
kubectl -n "$namespace" scale deployment/spark-driver --replicas=0
wait_for_spark_release
jq --arg name "$name" --argjson args "$args" --argjson deadline "$deadline" '
  {apiVersion:"batch/v1",kind:"Job",metadata:{name:$name},
   spec:{backoffLimit:0,activeDeadlineSeconds:$deadline,
     template:(.spec.template
       | .spec.restartPolicy="Never"
       | .spec.containers[0].args=$args)}}
' <<<"$deployment" | kubectl -n "$namespace" create -f -
while true; do
  status=$(kubectl -n "$namespace" get job "$name" -o json)
  if jq -e 'any(.status.conditions[]?; .status=="True" and .type=="Failed")' <<<"$status" >/dev/null; then exit 1; fi
  if jq -e 'any(.status.conditions[]?; .status=="True" and .type=="Complete")' <<<"$status" >/dev/null; then break; fi
  sleep 5
done

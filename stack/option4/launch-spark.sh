#!/bin/sh
set -eu

namespace="${POD_NAMESPACE:?}"
export HADOOP_USER_NAME=traffic
exec /opt/spark/bin/spark-submit \
  --master k8s://https://kubernetes.default.svc \
  --deploy-mode client \
  --driver-memory 640m \
  --executor-memory 640m \
  --executor-cores 1 \
  --conf spark.driver.memoryOverhead=384m \
  --conf spark.driver.extraJavaOptions=-Dio.netty.tryReflectionSetAccessible=true \
  --conf spark.executor.extraJavaOptions=-Dio.netty.tryReflectionSetAccessible=true \
  --conf spark.executor.memoryOverhead=384m \
  --conf spark.executor.instances=2 \
  --conf spark.dynamicAllocation.enabled=false \
  --conf spark.kubernetes.namespace="$namespace" \
  --conf spark.kubernetes.container.image=traffic-option4-spark:dev \
  --conf spark.kubernetes.container.image.pullPolicy=IfNotPresent \
  --conf spark.kubernetes.authenticate.serviceAccountName=option4-spark \
  --conf spark.kubernetes.driver.pod.name="${POD_NAME:?}" \
  --conf spark.kubernetes.executor.secretKeyRef.MONGO_URI=option4-mongo:MONGO_URI \
  --conf spark.executorEnv.PYTHONPATH=/app/src:/app/stack/option4 \
  --conf spark.executorEnv.HADOOP_USER_NAME=traffic \
  --conf spark.sql.warehouse.dir=/tmp/option4-warehouse \
  --conf spark.driver.bindAddress=0.0.0.0 \
  --conf spark.driver.host="spark-driver.$namespace.svc" \
  --conf spark.driver.port=7078 \
  --conf spark.blockManager.port=7079 \
  --conf spark.hadoop.dfs.client.use.datanode.hostname=true \
  --conf spark.sql.shuffle.partitions=4 \
  --conf spark.default.parallelism=4 \
  --conf spark.driver.maxResultSize=96m \
  --conf spark.sql.execution.arrow.maxRecordsPerBatch=2048 \
  --conf spark.scheduler.mode=FAIR \
  --conf spark.scheduler.allocation.file=/spark-config/fair-scheduler.xml \
  /app/stack/option4/spark_live.py "$@"

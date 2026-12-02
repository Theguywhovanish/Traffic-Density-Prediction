FROM apache/spark:3.5.9-scala2.12-java17-python3-r-ubuntu

USER root
WORKDIR /app/stack
COPY stack/spark_batch.py /app/stack/spark_batch.py
COPY stack/spark_speed.py /app/stack/spark_speed.py

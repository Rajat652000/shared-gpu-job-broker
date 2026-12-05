FROM python:3.12-slim
WORKDIR /app
COPY broker.py replay.py 01a_trace.csv ./
ENV PORT=8000 BROKER_DB=/data/broker.db
VOLUME ["/data"]
EXPOSE 8000
CMD ["python", "broker.py"]

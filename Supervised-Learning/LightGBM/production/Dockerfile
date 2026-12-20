FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && apt-get clean
WORKDIR /app
COPY production/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY datasets/churn_*.csv datasets/
COPY production/churn.py production/api.py production/
RUN python production/churn.py
WORKDIR /app/production
USER 10001
EXPOSE 8000
CMD ["uvicorn","api:app","--host","0.0.0.0","--port","8000"]

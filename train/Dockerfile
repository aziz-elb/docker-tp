FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY train.py .


COPY "colon_cancer_dataset.csv" "/data/colon_cancer_dataset.csv"

CMD ["python", "train.py"]

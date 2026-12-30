FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    TZ=Asia/Shanghai

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -r /app/requirements.txt

COPY src /app/src
COPY data/fitness_kb.md /app/data/fitness_kb.md

EXPOSE 8080

CMD ["uvicorn", "fitpilot_app.main:app", "--host", "0.0.0.0", "--port", "8080"]

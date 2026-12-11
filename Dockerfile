FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODEL_DIR=/srv/model
WORKDIR /srv

# CPU-only PyTorch keeps the image small; the model is served on the VM's CPU
COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r app/requirements.txt

COPY app/ app/
# model.pt + metrics.json come from the Kaggle training run (kaggle kernels output)
COPY model/model.pt model/metrics.json model/

EXPOSE 8000
CMD ["gunicorn", "--chdir", "app", "-w", "1", "--threads", "4", "-b", "0.0.0.0:8000", "--timeout", "120", "app:app"]

# PDC Assignment 2: Food-101 classifier with multi-GPU training and a Jenkins retraining pipeline

**Student:** Muhammad Saqlain Zulfiqar (FA23-BCS-075)
**Docker Hub:** `saqlainzulfiqar625/fa23-bcs-075-food101`

## Layout

| Path | What it is |
|---|---|
| `config/FA23-BCS-075.json` | Personal config (seed 520059917, 70/20/10 split) |
| `split.py` | Split script from Appendix A, unchanged |
| `train.txt`, `test.txt` | Output of `python split.py config/FA23-BCS-075.json <food-101> .` (70,700 / 20,200 image IDs) |
| `data/` | Data batches (`batch_XX.csv`, columns `image_id,label`) pushed here trigger a retrain |
| `kaggle/train.py` | Kaggle training script (GPU T4 x2, PyTorch DDP over both GPUs) |
| `kaggle/kernel-metadata.json` | Kaggle kernel definition (GPU, internet, Food-101 + batch + checkpoint datasets) |
| `app/` | Flask app: `GET /accuracy`, `POST /predict` (multipart field `image`) |
| `Dockerfile` | Serves the model with gunicorn on port 8000 |
| `jenkins/build.sh` | The Jenkins *Execute shell* build step |

## Model

ImageNet-pretrained ConvNeXt-Tiny (`timm: convnext_tiny.fb_in22k_ft_in1k`) fine-tuned on `train.txt`
with DistributedDataParallel on 2× T4 (mixed precision, AdamW, cosine schedule, label smoothing).
Training crops are 192 px, evaluation and serving use resize 256 → center crop 224.
Accuracy is always top-1 on `test.txt`. Images are read from the Kaggle dataset `dansbecker/food-101`;
they are never downloaded into this repo, the VM or the Docker image.

## Pipeline

1. A push that adds or changes `data/batch_XX.csv` triggers the Jenkins job (GitHub webhook).
2. Jenkins uploads the batch as a new version of the private Kaggle dataset `fa23-bcs-075-batches`.
3. `kaggle kernels push -p kaggle/` runs `train.py` on T4 x2: it loads `model.pt` from the
   `fa23-bcs-075-checkpoint` dataset and trains 5 epochs on the batch + 30,000 random `train.txt` images.
4. Jenkins polls the run, downloads `model.pt` + `metrics.json`, and compares the new accuracy with
   the running app's `/accuracy`.
5. Better → new checkpoint version, `docker build`, push `:latest` and `:build-N`, replace the container,
   print `model deployed`. Otherwise print `model rejected` and change nothing.

## Results

| | Value |
|---|---|
| First training (Part I) | 20 epochs, 47.7 min on 2x T4, top-1 = **0.8865** on 20,200 test images |
| Epoch time | 1 GPU: 277.7 s, 2 GPUs (DDP): 134.0 s, speedup 2.07x |
| Retrain (Jenkins build #1, batch_00) | 5 epochs on 31,000 images, Kaggle run 14.3 min, top-1 = 0.8860 -> model rejected |
| /predict on 200 random test images | 178/200 = 0.890 |

App: http://54.160.195.36:8000/accuracy | Jenkins: http://54.160.195.36:8080/job/PDC-FA23-BCS-075/


"""FA23-BCS-075 Food-101 classifier: training and retraining on Kaggle (GPU T4 x2).

First run  (checkpoint dataset has no model.pt): fine-tune an ImageNet-pretrained ConvNeXt-Tiny
            on all of train.txt with DistributedDataParallel on every GPU, then time one epoch
            on a single GPU for the speedup report.
Later runs (checkpoint dataset has model.pt): load it and train 5 more epochs on the new batch
            rows plus 30,000 random train.txt images.
Both runs evaluate top-1 accuracy on test.txt and write model.pt + metrics.json to /kaggle/working.
"""
import csv, glob, json, math, os, random, subprocess, sys, time
from datetime import timedelta
from pathlib import Path

MODEL_VERSION = "build-0"      # Jenkins rewrites this line with build-$BUILD_NUMBER
EXPECTED_BATCH = ""            # Jenkins rewrites this line with the pushed batch name

CONFIG = {"student_id": "FA23-BCS-075", "seed": 520059917, "train_frac": 0.7, "test_frac": 0.2}
ARCH = "convnext_tiny.fb_in22k_ft_in1k"   # ImageNet-pretrained CNN from timm
HF_REPO = "timm/" + ARCH
IMG, RESIZE = 224, 256        # evaluation / serving: resize 256 -> center crop 224
TRAIN_IMG = 192                # train a bit smaller than test (FixRes effect, ~1.4x faster)
SMALL_SHORT = 256              # training images are pre-resized once to this short side (cheap JPEG decode)
BATCH_PER_GPU = 96
FIRST = dict(min_epochs=15, max_epochs=20, budget_min=62, warmup=1.0, lr=2e-4, head_lr=1e-3)
RETRAIN = dict(epochs=5, warmup=0.2, lr=2e-5, head_lr=1e-4, extra_train=30000)
WD, SMOOTH, DROP_PATH = 0.05, 0.1, 0.1
INPUT = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("KAGGLE_OUT", "/kaggle/working"))
LIMIT = int(os.environ.get("LIMIT_IMAGES", "0"))   # 0 = use everything (only set for local smoke tests)


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ---------------------------------------------------------------- data discovery / split
def split(seed, food_dir, tr=0.70, te=0.20):
    """Identical to split.py in the repository root (Appendix A)."""
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved


def find_food_dir():
    for p in sorted(INPUT.rglob("classes.txt")):
        d = p.parent.parent
        if "__MACOSX" not in str(p) and p.parent.name == "meta" and (d / "images").is_dir():
            return d
    raise SystemExit("Food-101 (meta/ + images/) not found under " + str(INPUT))


def find_checkpoint():
    hits = [p for p in INPUT.rglob("model.pt") if "__MACOSX" not in str(p)]
    return hits[0] if hits else None


def find_batches():
    return sorted(p for p in INPUT.rglob("batch_*.csv") if "__MACOSX" not in str(p))


def gpu_count():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
        return sum(1 for l in out.splitlines() if l.startswith("GPU "))
    except FileNotFoundError:
        return 0


def _shrink(args):
    from PIL import Image
    src, dst = args
    if os.path.exists(dst):
        return
    with Image.open(src) as im:
        im = im.convert("RGB")
        w, h = im.size
        s = SMALL_SHORT / min(w, h)
        if s < 1:
            im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        im.save(dst, quality=95)


def preresize(food, ids, dst="/tmp/food_small"):
    """Decode + shrink every training image once (4 CPU cores) so each epoch decodes small JPEGs."""
    import multiprocessing as mp
    t = time.time()
    jobs = [(f"{food}/images/{i}.jpg", f"{dst}/{i}.jpg") for i in sorted(set(ids))]
    with mp.get_context("fork").Pool(os.cpu_count() or 4) as pool:
        for _ in pool.imap_unordered(_shrink, jobs, chunksize=256):
            pass
    log(f"pre-resized {len(jobs)} training images to short side {SMALL_SHORT} in {time.time() - t:.0f}s")
    return dst


# ---------------------------------------------------------------- distributed worker
def worker(rank, world, job):
    import torch, torch.distributed as dist, torch.nn as nn, timm
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torch.utils.data.distributed import DistributedSampler
    from torchvision import transforms as T

    t_start = time.time()
    cuda = job["cuda"]
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(job["port"]))
    dist.init_process_group("nccl" if cuda else "gloo", rank=rank, world_size=world,
                            timeout=timedelta(minutes=90))
    dev = torch.device(f"cuda:{rank}" if cuda else "cpu")
    if cuda:
        torch.cuda.set_device(dev)
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(job["seed"] + rank)
    main = rank == 0
    classes, food = job["classes"], job["food_dir"]

    class Food(Dataset):
        def __init__(self, root, items, tf): self.root, self.items, self.tf = root, items, tf
        def __len__(self): return len(self.items)
        def __getitem__(self, i):
            iid, y = self.items[i]
            with Image.open(f"{self.root}/{iid}.jpg") as im:
                return self.tf(im.convert("RGB")), y

    train_tf = T.Compose([T.RandomResizedCrop(TRAIN_IMG, scale=(0.25, 1.0)), T.RandomHorizontalFlip(), T.PILToTensor()])
    eval_tf = T.Compose([T.Resize(RESIZE), T.CenterCrop(IMG), T.PILToTensor()])
    nw = max(2, (os.cpu_count() or 4) // world + 1)
    kw = dict(num_workers=nw, pin_memory=cuda, persistent_workers=True, prefetch_factor=4)

    train_ds = Food(job["train_root"], job["train_items"], train_tf)
    sampler = DistributedSampler(train_ds, world, rank, shuffle=True, seed=job["seed"], drop_last=True)
    train_dl = DataLoader(train_ds, BATCH_PER_GPU, sampler=sampler, drop_last=True, **kw)

    model = timm.create_model(ARCH, pretrained=job["ckpt"] is None, num_classes=len(classes),
                              drop_path_rate=DROP_PATH)
    if job["ckpt"] is not None:
        ck = torch.load(job["ckpt"], map_location="cpu", weights_only=False)
        assert ck["classes"] == classes, "class list mismatch"
        model.load_state_dict(ck["state_dict"])
    dcfg = timm.data.resolve_model_data_config(model)
    mean = torch.tensor(dcfg["mean"], device=dev).view(1, 3, 1, 1) * 255
    std = torch.tensor(dcfg["std"], device=dev).view(1, 3, 1, 1) * 255
    model = model.to(dev, memory_format=torch.channels_last)

    head_ids = {id(p) for p in model.get_classifier().parameters()}
    groups = {"hd": [], "hn": [], "bd": [], "bn": []}
    for p in model.parameters():
        groups[("h" if id(p) in head_ids else "b") + ("n" if p.ndim <= 1 else "d")].append(p)
    hp = job["hp"]
    opt = torch.optim.AdamW([
        {"params": groups["bd"], "lr": hp["lr"], "weight_decay": WD, "base": hp["lr"]},
        {"params": groups["bn"], "lr": hp["lr"], "weight_decay": 0.0, "base": hp["lr"]},
        {"params": groups["hd"], "lr": hp["head_lr"], "weight_decay": WD, "base": hp["head_lr"]},
        {"params": groups["hn"], "lr": hp["head_lr"], "weight_decay": 0.0, "base": hp["head_lr"]},
    ], betas=(0.9, 0.999))
    ddp = nn.parallel.DistributedDataParallel(model, device_ids=[rank] if cuda else None)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    crit = nn.CrossEntropyLoss(label_smoothing=SMOOTH)

    def prep(x):
        x = x.to(dev, non_blocking=True).float().sub_(mean).div_(std)
        return x.contiguous(memory_format=torch.channels_last)

    spe = len(train_dl)
    epochs = job["epochs"]
    warm = max(1, int(spe * hp["warmup"]))

    def lr_at(step, total):
        if step < warm:
            return 0.01 + 0.99 * step / warm
        prog = min(1.0, (step - warm) / max(1, total - warm))
        return 0.5 * (1 + math.cos(math.pi * prog))

    if main:
        log(f"[{job['mode']}] world={world} device={dev} train_images={len(train_ds)} "
            f"steps/epoch={spe} global_batch={BATCH_PER_GPU * world} workers/rank={nw}")
    step, epoch_times, ep = 0, [], 0
    while ep < epochs:
        ddp.train()
        sampler.set_epoch(ep)
        if cuda: torch.cuda.synchronize()
        t0 = time.time()
        loss_sum = torch.zeros(2, device=dev)
        t_wait, t_mark = 0.0, time.time()
        for x, y in train_dl:
            t_wait += time.time() - t_mark
            f = lr_at(step, epochs * spe)
            for g in opt.param_groups: g["lr"] = g["base"] * f
            x, y = prep(x), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                loss = crit(ddp(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum[0] += loss.detach() * y.numel(); loss_sum[1] += y.numel()
            step += 1
            if main and step % 100 == 0:
                el = time.time() - t0
                log(f"  step {step} ({step % spe or spe}/{spe}) {(step % spe or spe) * BATCH_PER_GPU * world / el:.0f} img/s, "
                    f"waiting for data {100 * t_wait / el:.0f}% of the time")
            t_mark = time.time()
        if cuda: torch.cuda.synchronize()
        dt = time.time() - t0
        epoch_times.append(dt)
        dist.all_reduce(loss_sum)
        if main:
            log(f"[{job['mode']}] epoch {ep + 1}/{epochs} loss={(loss_sum[0] / loss_sum[1]).item():.4f} "
                f"time={dt:.1f}s ({len(train_ds) / dt:.0f} img/s)")
        if ep == 0 and job.get("adaptive"):
            # fit the schedule into the time budget (warm-up is exactly epoch 1, so the cosine starts after)
            n = torch.tensor([0], device=dev)
            if main:
                n[0] = min(FIRST["max_epochs"], max(FIRST["min_epochs"], int(FIRST["budget_min"] * 60 // dt)))
            dist.broadcast(n, 0)
            epochs = int(n.item())
            if main: log(f"epoch 1 took {dt:.1f}s -> training for {epochs} epochs in total")
        ep += 1

    result = {"epoch_times": epoch_times, "epochs": epochs, "world": world, "train_images": len(train_ds)}
    if job["evaluate"]:
        test_ds = Food(f"{food}/images", job["test_items"][rank::world], eval_tf)
        test_dl = DataLoader(test_ds, BATCH_PER_GPU * 2, shuffle=False, **kw)
        ddp.eval()
        stats = torch.zeros(2, device=dev)
        t0 = time.time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            for x, y in test_dl:
                pred = ddp(prep(x)).argmax(1)
                stats[0] += (pred == y.to(dev)).sum(); stats[1] += y.numel()
        dist.all_reduce(stats)
        result["accuracy"] = (stats[0] / stats[1]).item()
        result["test_images"] = int(stats[1].item())
        result["eval_sec"] = time.time() - t0
        if main:
            log(f"[{job['mode']}] TEST top-1 accuracy = {result['accuracy']:.4f} on {result['test_images']} images")
    result["minutes"] = (time.time() - t_start) / 60
    if main:
        if job["save"]:
            sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save({"arch": ARCH, "classes": classes, "img_size": IMG, "resize": RESIZE,
                        "mean": list(dcfg["mean"]), "std": list(dcfg["std"]), "state_dict": sd},
                       OUT / "model.pt")
        (OUT / f"_result_{job['mode']}.json").write_text(json.dumps(result))
    dist.barrier()
    dist.destroy_process_group()


def launch(world, job):
    if world == 1 and not job["cuda"] and os.name == "nt":
        worker(0, 1, job)       # local Windows run (no fork)
        return
    from torch.multiprocessing import start_processes
    start_processes(worker, args=(world, job), nprocs=world, start_method="fork")


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    gpus = gpu_count()
    log(f"GPU count: {gpus}")
    if gpus:
        print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout, flush=True)
    import torch
    log(f"torch {torch.__version__}, python {sys.version.split()[0]}, cpus {os.cpu_count()}")
    try:
        import timm
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm"], check=True)
        import timm
    log(f"timm {timm.__version__}")

    food = find_food_dir()
    classes = [l.strip() for l in open(food / "meta" / "classes.txt") if l.strip()]
    cidx = {c: i for i, c in enumerate(classes)}
    train_ids, test_ids, _ = split(CONFIG["seed"], food, CONFIG["train_frac"], CONFIG["test_frac"])
    log(f"Food-101 at {food}: classes={len(classes)} train={len(train_ids)} test={len(test_ids)}")
    if not LIMIT:
        assert len(classes) == 101 and len(train_ids) == 70700 and len(test_ids) == 20200
    to_item = lambda iid: (iid, cidx[iid.split("/")[0]])
    test_items = [to_item(i) for i in test_ids]

    ckpt = find_checkpoint()
    cuda = gpus > 0
    world = int(os.environ.get("WORLD", max(1, gpus)))
    base = dict(classes=classes, food_dir=str(food), cuda=cuda, seed=CONFIG["seed"], test_items=test_items)

    if ckpt is None:
        log("No checkpoint found -> FIRST RUN: ImageNet-pretrained " + ARCH)
        from huggingface_hub import hf_hub_download   # download weights once, before forking
        hf_hub_download(HF_REPO, "model.safetensors")
        train_items = [to_item(i) for i in train_ids]
        if LIMIT: train_items, base["test_items"] = train_items[:LIMIT], test_items[:LIMIT]
        base["train_root"] = preresize(food, [i for i, _ in train_items])
        job = dict(base, mode="first", ckpt=None, hp=FIRST, epochs=int(os.environ.get("EPOCHS", FIRST["max_epochs"])),
                   adaptive=not LIMIT, train_items=train_items, evaluate=True, save=True, port=29510)
        launch(world, job)
        r = json.loads((OUT / "_result_first.json").read_text())
        steady = r["epoch_times"][1:] or r["epoch_times"]
        metrics = {
            "accuracy": r["accuracy"], "model_version": MODEL_VERSION, "trained_on_batch": "none",
            "gpus": world, "train_minutes": round(r["minutes"], 1), "student_id": CONFIG["student_id"],
            "arch": ARCH, "epochs": r["epochs"], "train_images": r["train_images"], "test_images": r["test_images"],
            "epoch_times_sec": [round(t, 1) for t in r["epoch_times"]],
            "epoch_sec_2gpu": round(sum(steady) / len(steady), 1),
        }
        (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
        log("metrics.json written: " + json.dumps(metrics))
        if gpus >= 2:   # speedup measurement: the same epoch on one GPU (throw-away model)
            log("Timing one epoch on 1 GPU for the speedup report ...")
            launch(1, dict(job, mode="bench1gpu", adaptive=False, epochs=1, evaluate=False, save=False, port=29520))
            b = json.loads((OUT / "_result_bench1gpu.json").read_text())
            metrics["epoch_sec_1gpu"] = round(b["epoch_times"][0], 1)
            metrics["speedup_2gpu"] = round(metrics["epoch_sec_1gpu"] / metrics["epoch_sec_2gpu"], 2)
            (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    else:
        log(f"Checkpoint found at {ckpt} -> RETRAIN")
        old = json.loads((ckpt.parent / "metrics.json").read_text())
        log("Checkpoint metrics: " + json.dumps(old))
        batches = find_batches()
        if not batches:
            raise SystemExit("Retrain requested but no batch_*.csv found in the inputs")
        names = [p.stem for p in batches]
        log(f"Batch files: {[str(p) for p in batches]}")
        if EXPECTED_BATCH and EXPECTED_BATCH not in names:
            raise SystemExit(f"Expected batch {EXPECTED_BATCH} but the dataset has {names}")
        batch_name = EXPECTED_BATCH or names[-1]
        batch_items, skipped = [], 0
        for p in batches:
            with open(p, newline="") as f:
                for row in csv.DictReader(f):
                    iid, lab = row["image_id"].strip(), row["label"].strip()
                    if lab in cidx and (food / "images" / f"{iid}.jpg").is_file():
                        batch_items.append((iid, cidx[lab]))
                    else:
                        skipped += 1
        rng = random.Random(f"{CONFIG['seed']}-{MODEL_VERSION}-{batch_name}")
        extra = rng.sample(train_ids, min(RETRAIN["extra_train"], len(train_ids)))
        if LIMIT: extra, base["test_items"] = train_ids[:LIMIT], test_items[:LIMIT]
        train_items = batch_items + [to_item(i) for i in extra]
        base["train_root"] = preresize(food, [i for i, _ in train_items])
        log(f"Retrain data: {len(batch_items)} batch rows (skipped {skipped}) + {len(extra)} train.txt images")
        job = dict(base, mode="retrain", ckpt=str(ckpt), hp=RETRAIN, epochs=RETRAIN["epochs"], adaptive=False,
                   train_items=train_items, evaluate=True, save=True, port=29530)
        launch(world, job)
        r = json.loads((OUT / "_result_retrain.json").read_text())
        metrics = {
            "accuracy": r["accuracy"], "model_version": MODEL_VERSION, "trained_on_batch": batch_name,
            "gpus": old["gpus"], "train_minutes": old["train_minutes"], "student_id": CONFIG["student_id"],
            "arch": ARCH, "previous_accuracy": old["accuracy"], "previous_model_version": old["model_version"],
            "retrain_gpus": world, "retrain_minutes": round(r["minutes"], 1), "retrain_epochs": r["epochs"],
            "retrain_images": r["train_images"], "test_images": r["test_images"],
            "epoch_times_sec": [round(t, 1) for t in r["epoch_times"]],
        }
        for k in ("epoch_sec_1gpu", "epoch_sec_2gpu", "speedup_2gpu", "epochs"):
            if k in old: metrics["first_run_" + k] = old[k]
        (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    for p in OUT.glob("_result_*.json"):
        p.unlink()
    log("FINAL metrics.json: " + (OUT / "metrics.json").read_text())
    log(f"Kaggle run finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()

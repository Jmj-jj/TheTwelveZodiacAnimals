"""Train the project classifiers on frozen ImageNet features."""

import argparse
import csv
import hashlib
import json
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import paddle
from PIL import Image, ImageEnhance

from config import IMAGE_SIZE, NUM_CLASSES, SEED
from models import build_loss, build_resnet18, build_vgg16


ROOT = Path(__file__).resolve().parent
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def random_erase(tensor, p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3)):
    # 在归一化后的 CHW 张量上随机擦除一块矩形区域，填充 0（即 ImageNet 均值）
    if np.random.uniform() >= p:
        return tensor
    _, height, width = tensor.shape
    area = height * width
    for _ in range(10):
        target_area = np.random.uniform(*scale) * area
        aspect = np.random.uniform(*ratio)
        erase_h = int(round(np.sqrt(target_area * aspect)))
        erase_w = int(round(np.sqrt(target_area / aspect)))
        if erase_h < height and erase_w < width:
            top = np.random.randint(0, height - erase_h + 1)
            left = np.random.randint(0, width - erase_w + 1)
            tensor[:, top:top + erase_h, left:left + erase_w] = 0.0
            break
    return tensor


def image_tensor(path, augmentation=None, strong=False):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        if augmentation is not None or strong:
            width, height = rgb.size
            # 随机裁剪：保留 72%~100% 区域再缩回固定尺寸
            scale = 0.72 + 0.28 * np.random.uniform()
            crop_w, crop_h = max(1, int(width * scale)), max(1, int(height * scale))
            left = np.random.randint(0, width - crop_w + 1)
            top = np.random.randint(0, height - crop_h + 1)
            rgb = rgb.crop((left, top, left + crop_w, top + crop_h))
            # 随机水平翻转
            if np.random.uniform() < 0.5:
                rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            # 颜色抖动（卡通专属增强时范围更宽，并叠加锐度抖动）
            if strong:
                rgb = ImageEnhance.Brightness(rgb).enhance(0.6 + 0.8 * np.random.uniform())
                rgb = ImageEnhance.Contrast(rgb).enhance(0.6 + 0.8 * np.random.uniform())
                rgb = ImageEnhance.Color(rgb).enhance(0.5 + 1.0 * np.random.uniform())
                rgb = ImageEnhance.Sharpness(rgb).enhance(0.5 + 1.5 * np.random.uniform())
            else:
                rgb = ImageEnhance.Brightness(rgb).enhance(0.8 + 0.4 * np.random.uniform())
                rgb = ImageEnhance.Contrast(rgb).enhance(0.8 + 0.4 * np.random.uniform())
                rgb = ImageEnhance.Color(rgb).enhance(0.8 + 0.4 * np.random.uniform())
        rgb = rgb.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        pixels = np.asarray(rgb, dtype=np.float32) / 255.0
    tensor = ((pixels - MEAN) / STD).transpose(2, 0, 1)
    if strong:
        tensor = random_erase(tensor)
    return tensor


def build_imagenet_vgg16():
    return paddle.vision.models.vgg16(num_classes=NUM_CLASSES)


def load_pretrained(model, name, keep_vgg_classifier=False):
    # The project uses a smaller VGG classifier and different ResNet key names.
    from paddle.vision.models import resnet, vgg

    module = vgg if name == "vgg16" else resnet
    url, checksum = module.model_urls[name]
    checkpoint = module.get_weights_path_from_url(url, checksum)
    source = paddle.load(checkpoint, return_numpy=True)
    state = model.state_dict()
    transferred = 0
    for key, target in state.items():
        classifier_prefix = "classifier.6." if keep_vgg_classifier else "classifier."
        if key.startswith((classifier_prefix, "fc.")):
            continue
        pretrained_key = key
        if name == "resnet18":
            pretrained_key = key.replace("stem.0.", "conv1.").replace("stem.1.", "bn1.")
            pretrained_key = pretrained_key.replace(".shortcut.", ".downsample.")
        weights = source[pretrained_key]
        if tuple(weights.shape) != tuple(target.shape):
            raise ValueError(f"Unexpected shape for {pretrained_key}: {weights.shape}")
        target.set_value(weights)
        transferred += 1
    print(f"{name}: loaded {transferred} ImageNet backbone tensors", flush=True)


def image_entries(split, classes):
    return [
        (path, label)
        for label, category in enumerate(classes)
        for path in sorted((split / category).iterdir())
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    ]


def backbone_and_head(model, name, fine_tune, stages_to_tune=1):
    if name == "vgg16":
        if fine_tune:
            stages = list(model.features.children())
            boundary = -7 * stages_to_tune
            return (paddle.nn.Sequential(*stages[:boundary]),
                    paddle.nn.Sequential(*stages[boundary:], model.classifier))
        return model.features, model.classifier
    layers = [model.stem, model.layer1, model.layer2, model.layer3]
    final_stage = [model.layer4, model.avgpool, model.flatten]
    if fine_tune:
        if stages_to_tune == 2:
            return paddle.nn.Sequential(*layers[:-1]), paddle.nn.Sequential(layers[-1], *final_stage, model.fc)
        return paddle.nn.Sequential(*layers), paddle.nn.Sequential(*final_stage, model.fc)
    return paddle.nn.Sequential(*layers, *final_stage), model.fc


@paddle.no_grad()
def extract(feature_model, name, split, classes, batch_size, cache=None, augment=False,
            source="imagenet", flip=False):
    entries = image_entries(split, classes)
    cache_file = None
    if cache is not None:
        aug_key = ":aug-v2" if augment else ""
        signature = hashlib.sha256(f"features-v1:{source}:{IMAGE_SIZE}:{augment}{aug_key}".encode())
        if flip:
            signature.update(b":flip")
        for path, label in entries:
            stat = path.stat()
            signature.update(f"{path.resolve()}:{label}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
        cache.mkdir(parents=True, exist_ok=True)
        cache_file = cache / f"{name}-{signature.hexdigest()[:20]}.npz"
        if cache_file.is_file():
            with np.load(cache_file, allow_pickle=False) as saved:
                print(f"{name} {split.name}: reused cached features ({len(entries)} images)", flush=True)
                return saved["features"], saved["labels"]

    feature_model.eval()
    batches, labels = [], []
    start = perf_counter()
    with TemporaryDirectory() as temp:
        if cache is not None:
            from paddle.inference import Config, create_predictor

            prefix = str(Path(temp) / "features")
            spec = paddle.static.InputSpec([None, 3, IMAGE_SIZE, IMAGE_SIZE], "float32")
            paddle.jit.save(feature_model, prefix, input_spec=[spec])
            config = Config(prefix + ".pdmodel", prefix + ".pdiparams")
            config.disable_gpu()
            config.set_cpu_math_library_num_threads(4)
            config.enable_mkldnn()
            config.disable_glog_info()
            predictor = create_predictor(config)
            input_handle = predictor.get_input_handle(predictor.get_input_names()[0])
            output_handle = predictor.get_output_handle(predictor.get_output_names()[0])

        for offset in range(0, len(entries), batch_size):
            rows = entries[offset:offset + batch_size]
            inputs = np.stack([
                image_tensor(path, (0.9, 1.1)[(offset + index) % 2] if augment else None)
                for index, (path, _) in enumerate(rows)
            ])
            if flip:
                inputs = np.ascontiguousarray(inputs[..., ::-1])
            if cache is None:
                features = feature_model(paddle.to_tensor(inputs)).numpy()
            else:
                input_handle.copy_from_cpu(inputs)
                predictor.run()
                features = output_handle.copy_to_cpu()
            batches.append(features)
            labels.extend(label for _, label in rows)
            processed = offset + len(rows)
            if offset == 0 or processed % (batch_size * 10) == 0 or processed == len(entries):
                view = "augmented" if augment else "original"
                print(f"{name} {split.name} {view}: {processed}/{len(entries)}, "
                      f"{perf_counter() - start:.1f}s", flush=True)
        if cache is not None:
            del input_handle, output_handle, predictor

    features, labels = np.concatenate(batches), np.array(labels, dtype=np.int64)
    if cache_file is not None:
        pending = cache_file.with_suffix(".part.npz")
        np.savez(pending, features=features, labels=labels)
        pending.replace(cache_file)
    return features, labels


@paddle.no_grad()
def cartoon_variants(feature_model, split, classes, mask, repeats, batch_size):
    # 为 mask 标记的卡通训练样本生成 repeats 份强增强特征变体
    entries = image_entries(split, classes)
    selected = [(path, label) for (path, label), keep in zip(entries, mask) if keep]
    if not selected:
        raise ValueError("No cartoon samples matched by the variant mask")
    feature_model.eval()
    batches, labels = [], []
    for _ in range(repeats):
        for offset in range(0, len(selected), batch_size):
            rows = selected[offset:offset + batch_size]
            inputs = np.stack([image_tensor(path, strong=True) for path, _ in rows])
            batches.append(feature_model(paddle.to_tensor(inputs)).numpy())
            labels.extend(label for _, label in rows)
    return np.concatenate(batches), np.array(labels, dtype=np.int64)


def manifest_values(split, classes, field):
    manifest = split.parent / "数据集清单.csv"
    if not manifest.is_file():
        return np.full(len(image_entries(split, classes)), "")
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        value_by_image = {
            (row["class"], Path(row["dest_path"]).name): row[field]
            for row in csv.DictReader(stream) if row["split"] == split.name
        }
    return np.array([value_by_image.get((classes[label], path.name), "")
                     for path, label in image_entries(split, classes)])


def validation_groups(split, classes):
    categories = manifest_values(split, classes, "category")
    return {key: categories == category for key, category in
            (("photo_accuracy", "实物图"), ("cartoon_accuracy", "卡通"), ("other_accuracy", "其他"))
            if np.any(categories == category)}


def validation_metrics(actual, predicted):
    matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(matrix, (actual, predicted), 1)
    correct = matrix.diagonal()
    precision = correct / np.maximum(matrix.sum(axis=0), 1)
    recall = correct / np.maximum(matrix.sum(axis=1), 1)
    f1 = 2 * correct / np.maximum(matrix.sum(axis=0) + matrix.sum(axis=1), 1)
    return dict(accuracy=correct.sum() / matrix.sum(), precision_macro=precision.mean(),
                recall_macro=recall.mean(), f1_macro=f1.mean())


def style_weighted_order(labels, priority, weight, rng):
    samples = []
    for label in np.unique(labels):
        regular = np.flatnonzero((labels == label) & ~priority)
        preferred = np.flatnonzero((labels == label) & priority)
        total = len(regular) + len(preferred)
        weighted_count = weight * len(preferred)
        preferred_count = round(total * weighted_count / (len(regular) + weighted_count))
        extra = rng.choice(preferred, preferred_count - len(preferred), replace=True)
        samples.extend((preferred, extra, rng.choice(regular, total - preferred_count, replace=False)))
    return rng.permutation(np.concatenate(samples))


def teacher_logits(args, train_split, classes, labels):
    teacher = build_resnet18()
    state = paddle.load(str(args.teacher))
    expected = teacher.state_dict()
    if state.keys() != expected.keys() or any(state[k].shape != expected[k].shape for k in expected):
        raise ValueError(f"Incompatible ResNet18 teacher checkpoint: {args.teacher}")
    teacher.set_state_dict(state)
    source = f"distill:{hashlib.sha256(args.teacher.read_bytes()).hexdigest()}"
    views = []
    for augmented in (False, True) if args.augment else (False,):
        scores, actual = extract(teacher, "resnet18", train_split, classes, args.feature_batch_size,
                                 args.feature_cache, augment=augmented, source=source)
        if not np.array_equal(labels, actual) or scores.shape != (len(labels), NUM_CLASSES):
            raise ValueError("Teacher predictions must match the training examples")
        views.append(scores)
    return views


def train(args):
    paddle.set_device("cpu")
    random.seed(SEED)
    np.random.seed(SEED)
    paddle.seed(SEED)
    rng = np.random.default_rng(SEED)
    if args.imagenet_vgg_classifier:
        model = build_imagenet_vgg16()
        classifier = list(model.classifier.children())
        feature_model = paddle.nn.Sequential(model.features, model.avgpool, paddle.nn.Flatten(),
                                             *classifier[:-1])
        head = classifier[-1]
    else:
        model = {"vgg16": build_vgg16, "resnet18": build_resnet18}[args.model]()
        feature_model, head = backbone_and_head(model, args.model, args.fine_tune_from is not None,
                                                args.fine_tune_stages)
    train_split = args.dataset / "训练集"
    val_split = args.dataset / "验证集"
    classes = sorted(path.name for path in train_split.iterdir() if path.is_dir())
    if len(classes) != NUM_CLASSES or classes != sorted(p.name for p in val_split.iterdir() if p.is_dir()):
        raise ValueError("The training and validation sets must contain the same 12 classes")

    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {"model": args.model, "classes": classes, "epochs": args.epochs, "optimizer": args.optimizer,
                "learning_rate": args.learning_rate, "batch_size": args.batch_size, "seed": SEED,
                "input_size": IMAGE_SIZE, "device": "cpu", "backbone": "ImageNet, frozen",
                "imagenet_vgg_classifier": args.imagenet_vgg_classifier}
    metadata_file = args.output / "run.json"
    metadata_file.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    feature_source = "imagenet-classifier" if args.imagenet_vgg_classifier else "imagenet"
    if args.fine_tune_from is None:
        load_pretrained(model, args.model, args.imagenet_vgg_classifier)
    else:
        checkpoint = args.fine_tune_from
        state = paddle.load(str(checkpoint))
        expected = model.state_dict()
        if state.keys() != expected.keys() or any(state[k].shape != expected[k].shape for k in expected):
            raise ValueError(f"Incompatible {args.model} checkpoint: {checkpoint}")
        model.set_state_dict(state)
        metadata.update(backbone=f"ImageNet, last {args.fine_tune_stages} stage(s) fine-tuned",
                        initial_checkpoint=str(checkpoint))
        feature_source = f"partial:{hashlib.sha256(checkpoint.read_bytes()).hexdigest()}"
        if args.fine_tune_stages == 2:
            feature_source += ":two-stages"
    feature_start = perf_counter()
    train_x, train_y = extract(feature_model, args.model, train_split, classes, args.feature_batch_size,
                               args.feature_cache, source=feature_source)
    n_original = len(train_y)
    val_x, val_y = extract(feature_model, args.model, val_split, classes, args.feature_batch_size,
                           args.feature_cache, source=feature_source)
    if args.validation_flip:
        val_flipped_x, val_flipped_y = extract(
            feature_model, args.model, val_split, classes, args.feature_batch_size,
            args.feature_cache, source=feature_source, flip=True)
        if not np.array_equal(val_y, val_flipped_y):
            raise ValueError("The original and flipped validation labels must match")
    if args.augment:
        augmented_x, augmented_y = extract(feature_model, args.model, train_split, classes,
                                           args.feature_batch_size, args.feature_cache, augment=True,
                                           source=feature_source)
        if not np.array_equal(train_y, augmented_y):
            raise ValueError("The original and augmented labels must match")
    train_groups = validation_groups(train_split, classes)
    if args.cartoon_variants > 0:
        if "cartoon_accuracy" not in train_groups:
            raise ValueError("Cartoon variants require cartoon categories in the training manifest")
        variant_x, variant_y = cartoon_variants(feature_model, train_split, classes,
                                                train_groups["cartoon_accuracy"],
                                                args.cartoon_variants, args.feature_batch_size)
        train_x = np.concatenate([train_x, variant_x])
        train_y = np.concatenate([train_y, variant_y])
    groups = validation_groups(val_split, classes)
    include = np.ones(len(train_y), dtype=bool)
    if args.train_subset != "all":
        sources = manifest_values(train_split, classes, "source")
        if np.any(sources == ""):
            raise ValueError("Dataset subsets require a source for every training sample")
        excluded = ["Supplement_web", "Supplement_E"] if args.train_subset == "original" else ["Supplement_web"]
        include = ~np.isin(sources, excluded)
        if args.cartoon_variants > 0:
            include = np.concatenate([include, np.ones(len(train_y) - n_original, dtype=bool)])
    available = np.flatnonzero(include)
    if args.steps_per_epoch and args.steps_per_epoch * args.batch_size > len(available):
        raise ValueError("Requested full batches exceed the available training samples")
    targets = teacher_logits(args, train_split, classes, train_y) if args.teacher else None
    priority = None
    if args.style_weight > 1:
        if not {"photo_accuracy", "cartoon_accuracy", "other_accuracy"} <= train_groups.keys():
            raise ValueError("Style sampling requires image categories in the training manifest")
        priority = train_groups["cartoon_accuracy"] | train_groups["other_accuracy"]
        if not np.all(priority | train_groups["photo_accuracy"]):
            raise ValueError("Some training images have no recognized style in the manifest")
        if args.cartoon_variants > 0:
            priority = np.concatenate([priority, np.ones(len(train_y) - n_original, dtype=bool)])
    metadata.update(feature_seconds=round(perf_counter() - feature_start, 3),
                    train_samples=len(available), validation_samples=len(val_y), augmented=args.augment,
                    mixup=args.mixup,
                    train_subset=args.train_subset, steps_per_epoch=args.steps_per_epoch,
                    validation_mode="hflip" if args.validation_flip else "original",
                    teacher_checkpoint=str(args.teacher) if args.teacher else None,
                    distillation_weight=args.distill_weight if args.teacher else None,
                    temperature=args.temperature if args.teacher else None,
                    style_weight=args.style_weight,
                    cartoon_variants=args.cartoon_variants,
                    validation_group_counts={key: int(mask.sum()) for key, mask in groups.items()})
    criterion = build_loss()
    parameters = head.parameters()
    if args.fine_tune_stages == 2:
        boundary = 7 if args.model == "vgg16" else 1
        layers = list(head.children())
        parameters = [
            {"params": [p for layer in layers[:boundary] for p in layer.parameters()],
             "learning_rate": 1 / 3},
            {"params": [p for layer in layers[boundary:] for p in layer.parameters()]},
        ]
    if args.optimizer == "adamw":
        optimizer = paddle.optimizer.AdamW(learning_rate=args.learning_rate, parameters=parameters)
    elif args.optimizer == "adam":
        optimizer = paddle.optimizer.Adam(learning_rate=args.learning_rate, parameters=parameters)
    elif args.optimizer == "sgd":
        optimizer = paddle.optimizer.SGD(learning_rate=args.learning_rate, parameters=parameters)
    elif args.optimizer == "momentum":
        optimizer = paddle.optimizer.Momentum(learning_rate=args.learning_rate, momentum=0.9, parameters=parameters)
    best_f1 = -1
    train_start = perf_counter()
    fields = ["epoch", "train_loss", "val_loss", "accuracy", "precision_macro", "recall_macro",
              "f1_macro", *groups, "sampled_cartoon_or_other", "seconds"]
    with (args.output / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            start = perf_counter()
            head.train()
            total_loss = 0.0
            order = rng.permutation(available)
            if priority is not None:
                order = available[style_weighted_order(train_y[available], priority[available], args.style_weight, rng)]
            if args.steps_per_epoch:
                order = order[:args.steps_per_epoch * args.batch_size]
            use_augmented = rng.random(len(train_y)) < 0.5 if args.augment else None
            if use_augmented is not None and args.cartoon_variants > 0:
                use_augmented[n_original:] = False
            for offset in range(0, len(order), args.batch_size):
                indices = order[offset:offset + args.batch_size]
                batch = train_x[indices]
                if use_augmented is not None:
                    mask = use_augmented[indices]
                    batch[mask] = augmented_x[indices[mask]]
                label_ids = train_y[indices]
                mixup_target = None
                if args.mixup > 0:
                    lam = rng.beta(args.mixup, args.mixup)
                    perm = rng.permutation(len(indices))
                    batch = lam * batch + (1 - lam) * batch[perm]
                    one_hot = paddle.nn.functional.one_hot(paddle.to_tensor(label_ids), NUM_CLASSES).astype("float32")
                    mixup_target = lam * one_hot + (1 - lam) * one_hot[perm]
                logits = head(paddle.to_tensor(batch))
                if mixup_target is not None:
                    loss = -(mixup_target * paddle.nn.functional.log_softmax(logits, axis=1)).sum(axis=1).mean()
                else:
                    loss = criterion(logits, paddle.to_tensor(label_ids))
                if targets is not None:
                    scores = targets[0][indices]
                    if use_augmented is not None:
                        scores[mask] = targets[1][indices[mask]]
                    temperature = args.temperature
                    soft_targets = paddle.nn.functional.softmax(paddle.to_tensor(scores) / temperature, axis=1)
                    log_probs = paddle.nn.functional.log_softmax(logits / temperature, axis=1)
                    soft_loss = paddle.nn.functional.kl_div(log_probs, soft_targets, reduction="batchmean")
                    loss = (1 - args.distill_weight) * loss + args.distill_weight * temperature ** 2 * soft_loss
                loss.backward()
                optimizer.step()
                optimizer.clear_grad()
                total_loss += loss.item() * len(indices)

            head.eval()
            with paddle.no_grad():
                val_batches = []
                for offset in range(0, len(val_y), args.batch_size):
                    batch_slice = slice(offset, offset + args.batch_size)
                    scores = head(paddle.to_tensor(val_x[batch_slice]))
                    if args.validation_flip:
                        scores = (scores + head(paddle.to_tensor(val_flipped_x[batch_slice]))) / 2
                    val_batches.append(scores)
                logits = paddle.concat(val_batches)
                val_loss = criterion(logits, paddle.to_tensor(val_y)).item()
                predicted = logits.argmax(axis=1).numpy()
                metrics = validation_metrics(val_y, predicted)
                metrics.update({key: (predicted[mask] == val_y[mask]).mean() for key, mask in groups.items()})
            if metrics["f1_macro"] > best_f1:
                best_f1 = metrics["f1_macro"]
                metadata["best_epoch"] = epoch
                paddle.save(model.state_dict(), str(args.output / "best.pdparams"))
            row = dict(epoch=epoch, train_loss=total_loss / len(order), val_loss=val_loss,
                       sampled_cartoon_or_other=int(priority[order].sum()) if priority is not None else "",
                       seconds=perf_counter() - start, **metrics)
            writer.writerow(row)
            stream.flush()
            print(f"{args.model} epoch {epoch}/{args.epochs}: accuracy={metrics['accuracy']:.4f}, "
                  f"macro F1={metrics['f1_macro']:.4f}, {row['seconds']:.1f}s", flush=True)
    metadata["epoch_phase_seconds"] = round(perf_counter() - train_start, 3)
    metadata_file.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["vgg16", "resnet18"])
    parser.add_argument("--dataset", type=Path, default=ROOT / "十二生肖数据集")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--feature-batch-size", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--optimizer", choices=["adamw", "adam", "sgd", "momentum"], default="adamw")
    parser.add_argument("--mixup", type=float, default=0.0,
                        help="Mixup alpha; 0 disables mixup")
    parser.add_argument("--feature-cache", type=Path)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--cartoon-variants", type=int, default=0,
                        help="Number of strong-augmented variants generated per cartoon training image; 0 disables")
    parser.add_argument("--fine-tune-from", type=Path)
    parser.add_argument("--fine-tune-stages", type=int, choices=[1, 2], default=1)
    parser.add_argument("--imagenet-vgg-classifier", action="store_true")
    parser.add_argument("--style-weight", type=float, default=1.0,
                        help="Relative within-class sampling weight for cartoons and other artwork")
    parser.add_argument("--train-subset", choices=["original", "with-e-drive", "all"], default="all")
    parser.add_argument("--steps-per-epoch", type=int)
    parser.add_argument("--validation-flip", action="store_true")
    parser.add_argument("--teacher", type=Path, help="ResNet18 checkpoint used for VGG16 distillation")
    parser.add_argument("--distill-weight", type=float, default=0.35)
    parser.add_argument("--temperature", type=float, default=2.0)
    args = parser.parse_args()
    if not np.isfinite(args.style_weight) or args.style_weight < 1:
        parser.error("--style-weight must be finite and at least 1")
    if args.cartoon_variants < 0:
        parser.error("--cartoon-variants must be non-negative")
    if args.teacher and args.cartoon_variants > 0:
        parser.error("--cartoon-variants is not supported together with --teacher (distillation)")
    if args.fine_tune_stages == 2 and args.fine_tune_from is None:
        parser.error("--fine-tune-stages 2 requires --fine-tune-from")
    if args.imagenet_vgg_classifier and (args.model != "vgg16" or args.fine_tune_from is not None):
        parser.error("--imagenet-vgg-classifier requires VGG16 and fresh ImageNet weights")
    if args.steps_per_epoch is not None and args.steps_per_epoch < 1:
        parser.error("--steps-per-epoch must be positive")
    if args.teacher and (args.model != "vgg16" or not 0 < args.distill_weight < 1
                         or not np.isfinite(args.temperature) or args.temperature <= 0):
        parser.error("Distillation requires VGG16, a weight between 0 and 1, and a positive temperature")
    train(args)

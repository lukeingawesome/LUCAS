import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode, v2

from lucas.text import augment_report, epoch_rng

CT_TYPES = {"non-contrast": 0, "contrast": 1, "ldct": 2}
TRUSTED_SOURCES = {"ldct-tag", "aorta", "heart", "svc", "declared", "report", "remeasured_hu", "ct_classifier"}
UNMEASURED_SOURCES = {"report", "remeasured_hu", "ct_classifier"}
MEAN, STD = 0.5307, 0.2583


def canonical_type(value):
    return str(value).strip().lower().replace("_", "-")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_info(path):
    with Path(path).open("rb") as stream:
        version = np.lib.format.read_magic(stream)
        shape, fortran, dtype = np.lib.format._read_array_header(stream, version)
        offset = stream.tell()
    expected = offset + math.prod(shape) * dtype.itemsize
    return {"shape": list(shape), "dtype": str(dtype), "complete": expected == Path(path).stat().st_size,
            "fortran_order": bool(fortran)}


def _check_partition(frame, key, name):
    if frame.groupby(key, observed=True).split.nunique().gt(1).any():
        raise ValueError(f"{name} crosses train/val/test")


def prepare_data(pairs_path, embeddings_root, types_path, feature="s4_patch", exclude_path=None,
                 required_splits=("train", "val"), check_images=False):
    """Join radiograph-CT pairs, CT feature rows and CT protocols; return per-split frames and an audit (counts only)."""
    root = Path(embeddings_root)
    pairs = pd.read_parquet(pairs_path, columns=["object_id", "rid", "split", "cxr_image_path", "train_text"])
    if exclude_path and Path(exclude_path).exists():
        pairs = pairs[~pairs.cxr_image_path.isin(set(pd.read_parquet(exclude_path).cxr_image_path))].reset_index(drop=True)
    pairs["train_text"] = pairs.train_text.fillna("").astype(str)
    types = pd.read_parquet(types_path, columns=["object_id", "ct_type_resolved", "source"])
    if pairs.isna().any().any() or types.object_id.duplicated().any():
        raise ValueError("missing pair fields or duplicate study IDs in the CT type table")
    for column in ("object_id", "rid", "split", "cxr_image_path"):
        pairs[column] = pairs[column].astype(str)
    types["object_id"] = types.object_id.astype(str)
    if not set(pairs.split) <= {"train", "val", "test"}:
        raise ValueError("unknown split in pairs")
    for key in ("object_id", "rid", "cxr_image_path"):
        _check_partition(pairs, key, f"pairs.{key}")
    if pairs.groupby("object_id").rid.nunique().gt(1).any() or pairs.groupby("cxr_image_path").rid.nunique().gt(1).any():
        raise ValueError("a study or image maps to more than one patient")
    pairs = pairs.drop_duplicates(["object_id", "cxr_image_path"]).copy()
    if pairs.groupby("object_id").train_text.nunique().gt(1).any():
        raise ValueError("a CT study carries more than one report")
    pairs["study_id"] = pd.factorize(pairs.object_id, sort=True)[0]
    pairs["patient_id"] = pd.factorize(pairs.rid, sort=True)[0]
    pairs["image_id"] = pd.factorize(pairs.cxr_image_path, sort=True)[0]
    types["resolved_type"] = types.ct_type_resolved.map(canonical_type)

    ids_by_split, id_sha = {}, {}
    for split in ("train", "val", "test"):
        path = root / f"{split}_ids.csv"
        if not path.is_file():
            if split in required_splits:
                raise ValueError(f"missing {path}")
            continue
        ids = pd.read_csv(path, dtype=str, keep_default_na=False)
        if not {"object_id", "rid", "split", "ct_type"} <= set(ids.columns):
            raise ValueError(f"{path.name} needs object_id, rid, split, ct_type")
        if ids.object_id.duplicated().any() or not ids.split.eq(split).all():
            raise ValueError(f"{path.name}: duplicate studies or wrong split")
        ids["embedding_row"] = (pd.to_numeric(ids.embedding_row).astype(np.int64) if "embedding_row" in ids
                                else np.arange(len(ids), dtype=np.int64))
        ids["cache_type"] = ids.ct_type.map(canonical_type)
        ids_by_split[split], id_sha[split] = ids, file_sha256(path)
    all_ids = pd.concat(ids_by_split.values(), ignore_index=True)
    for key in ("object_id", "rid"):
        _check_partition(pd.concat([pairs[[key, "split"]], all_ids[[key, "split"]]]), key, f"pairs + CT ids ({key})")

    audit = {"pairs_sha256": file_sha256(pairs_path), "types_sha256": file_sha256(types_path), "id_sha256": id_sha,
             "feature": feature, "splits": {}, "errors": []}
    frames = {}
    for split, ids in ids_by_split.items():
        meta = ids.merge(types[["object_id", "resolved_type", "source"]], on="object_id", how="left", validate="one_to_one")
        trusted = meta.source.isin(TRUSTED_SOURCES) & meta.resolved_type.isin(CT_TYPES)
        mismatch = trusted & meta.cache_type.ne(meta.resolved_type) & ~meta.source.isin(UNMEASURED_SOURCES)
        kept = meta[trusted & ~mismatch].copy()
        kept["ct_type_id"] = kept.resolved_type.map(CT_TYPES).astype(np.int64)
        part = pairs[pairs.split.eq(split)].merge(kept[["object_id", "rid", "split", "embedding_row", "ct_type_id"]],
                                                  on=["object_id", "rid", "split"], how="inner", validate="many_to_one")
        part["ct_type_name"] = part.ct_type_id.map({v: k for k, v in CT_TYPES.items()})
        part["positive_ids"] = part.image_id.map(part.groupby("image_id", sort=False).study_id.agg(lambda x: sorted(set(x))))
        frames[split] = part.reset_index(drop=True)
        stats = {"ct_studies": len(ids), "untrusted_type": int((~trusted).sum()), "type_mismatch": int(mismatch.sum()),
                 "studies": int(part.study_id.nunique()), "images": int(part.image_id.nunique()), "pairs": len(part)}
        if split in required_splits:
            path = root / f"{split}_{feature}.npy"
            if part.empty:
                audit["errors"].append(f"{split}: no usable pairs")
            if not path.is_file():
                audit["errors"].append(f"{split}: missing {path.name}")
            else:
                info = stats["array"] = array_info(path)
                if not info["complete"] or info["fortran_order"] or info["shape"][0] < int(ids.embedding_row.max()) + 1:
                    audit["errors"].append(f"{split}: {path.name} is incomplete or does not match {split}_ids.csv")
            if check_images:
                missing = sum(not Path(p).is_file() for p in part.cxr_image_path.unique())
                if missing:
                    audit["errors"].append(f"{split}: {missing} radiographs missing")
        audit["splits"][split] = stats
    audit["ready"] = not audit["errors"]
    return frames, audit


def fingerprint(audit):
    return hashlib.sha256(json.dumps(audit, sort_keys=True).encode()).hexdigest()


class CXRCTDataset(Dataset):
    """Training: one item per CT study, with a radiograph drawn from its pairs each epoch. Validation: one item per pair."""

    def __init__(self, frame, array_path, image_size=560, train=False, seed=42, with_text=False):
        self.frame = frame.reset_index(drop=True)
        self.path, self.train, self.seed, self.epoch, self.with_text = str(array_path), train, seed, 0, with_text
        self.array = None
        if not array_info(array_path)["complete"]:
            raise ValueError(f"incomplete CT feature array: {array_path}")
        self.groups = [x.to_numpy() for x in self.frame.groupby("study_id", sort=True).groups.values()]
        self.max_positives = max(map(len, self.frame.positive_ids), default=1)
        steps = [v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
                 v2.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC, antialias=True)]
        if train:
            steps += [v2.RandomApply([v2.RandomAffine(3, translate=(0.015, 0.015), interpolation=InterpolationMode.BILINEAR,
                                                      fill=MEAN)], p=0.35),
                      v2.RandomApply([v2.ColorJitter(brightness=0.08, contrast=0.08)], p=0.5)]
        self.transform = v2.Compose(steps + [v2.Normalize([MEAN] * 3, [STD] * 3)])

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getstate__(self):
        return {**self.__dict__, "array": None}

    def __len__(self):
        return len(self.groups) if self.train else len(self.frame)

    def __getitem__(self, index):
        if self.train:
            group = self.groups[index]
            index = int(group[np.random.default_rng(self.seed + self.epoch * 1_000_003 + index).integers(len(group))])
        row = self.frame.iloc[index]
        with Image.open(row.cxr_image_path) as image, torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed + self.epoch * 1_000_003 + int(row.image_id))
            pixels = self.transform(image.convert("RGB"))
        if self.array is None:
            self.array = np.load(self.path, mmap_mode="r")
        tokens = np.array(self.array[int(row.embedding_row)], dtype=np.float32)
        if tokens.ndim == 1:
            tokens = tokens[None]
        positives = torch.full((self.max_positives,), -1, dtype=torch.long)
        positives[:len(row.positive_ids)] = torch.tensor(row.positive_ids)
        item = {"pixel_values": pixels, "ct_tokens": torch.from_numpy(tokens), "ct_type": torch.tensor(int(row.ct_type_id)),
                "study_id": torch.tensor(int(row.study_id)), "patient_id": torch.tensor(int(row.patient_id)),
                "image_id": torch.tensor(int(row.image_id)), "positive_ids": positives}
        if self.with_text:
            text = augment_report(row.train_text, epoch_rng(self.seed, self.epoch, index)) if self.train else str(row.train_text)
            item["text"] = f"{row.text_prefix} {text}".strip()
            item["text_id"] = torch.tensor(int(row.text_id))
        return item

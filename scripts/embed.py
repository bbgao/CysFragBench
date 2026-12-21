"""Cache frozen ESM-2 vectors for FASTA-validated cysteines."""

import argparse
import os
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event, Lock, Thread
from time import monotonic


def duration(seconds):
    return str(timedelta(seconds=int(seconds)))


class Progress:
    def __init__(self, log, interval):
        self.log = log
        self.interval = interval
        self.lock = Lock()

    def write(self, message):
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
        with self.lock:
            print(line, file=self.log, flush=True)
            print(line, flush=True)

    @contextmanager
    def stage(self, name, detail=None):
        started = monotonic()
        done = Event()

        def heartbeat():
            while not done.wait(self.interval):
                elapsed = duration(monotonic() - started)
                status = f" | {detail()}" if detail else ""
                self.write(f"{name}: still running ({elapsed} elapsed){status}")

        self.write(name)
        thread = Thread(target=heartbeat, daemon=True)
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join()
        self.write(f"{name}: finished in {duration(monotonic() - started)}")


def region(seq, i):
    start = max(0, min(i - 510, len(seq) - 1022))
    return seq[start : start + 1022], i - start


def load_local_checkpoint(path, torch, esm):
    # Official fair-esm checkpoints contain configuration metadata as well
    # as tensors. Only pass an official or otherwise trusted file here.
    model_data = torch.load(str(path), map_location="cpu", weights_only=False)
    return esm.pretrained.load_model_and_alphabet_core(path.stem, model_data, None)


def embed(
    merged,
    fasta_path,
    output,
    checkpoint,
    device,
    *,
    checkpoint_file=None,
    progress_seconds=30,
):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    log_path = output.with_suffix(".progress.log")
    with log_path.open("a", encoding="utf-8") as log:
        progress = Progress(log, progress_seconds)
        progress.write(f"Starting ESM-2 embedding on {device}. Log: {log_path}")
        try:
            _embed(
                merged,
                fasta_path,
                output,
                checkpoint,
                device,
                checkpoint_file,
                progress,
            )
        except KeyboardInterrupt:
            progress.write("Interrupted by user.")
            raise
        except Exception as exc:
            progress.write(f"Failed: {type(exc).__name__}: {exc}")
            raise


def _embed(merged, fasta_path, output, checkpoint, device, checkpoint_file, progress):
    if checkpoint_file is None and str(checkpoint).lower().endswith(".pt"):
        checkpoint_file = checkpoint
    if checkpoint_file is not None:
        checkpoint_file = Path(checkpoint_file).resolve(strict=True)
        if not checkpoint_file.is_file():
            raise ValueError(f"Expected a checkpoint file: {checkpoint_file}")
        checkpoint = checkpoint_file.stem

    with progress.stage("Importing Python dependencies"):
        import esm
        import numpy as np
        import pandas as pd
        import torch
        from cys_core import digest, fasta

    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable in this Python environment. Use --device cpu."
        )
    if str(device) == "cpu":
        progress.write(
            f"PyTorch {torch.__version__}; CPU threads: {torch.get_num_threads()}"
        )

    with progress.stage("Reading FASTA and validating cysteine coordinates"):
        seqs = fasta(fasta_path)
        sites_path = Path(merged)
        if sites_path.is_dir():
            sites_path /= "sites.csv.gz"
        sites = pd.read_csv(sites_path)
        if "site_id" not in sites:
            sites["site_id"] = (
                sites.accession + ":" + sites.position_1based.astype(int).astype(str)
            )
        sites = sites[["accession", "position_1based", "site_id"]].drop_duplicates()
        jobs = defaultdict(list)
        for row in sites.itertuples(index=False):
            seq = seqs.get(row.accession)
            if seq is None or pd.isna(row.position_1based):
                continue
            i = int(row.position_1based) - 1
            if i < 0 or i >= len(seq) or seq[i] != "C":
                continue
            clip, offset = region(seq, i)
            jobs[(row.accession, clip)].append((row.site_id, offset))
        if not jobs:
            raise ValueError("No reference-validated cysteines")

    total_jobs = len(jobs)
    total_sites = sum(map(len, jobs.values()))
    progress.write(
        f"Validated {total_sites:,}/{len(sites):,} site rows in "
        f"{total_jobs:,} sequence windows."
    )

    if checkpoint_file is not None:
        size_gib = checkpoint_file.stat().st_size / (1024**3)
        with progress.stage(
            f"Loading local checkpoint {checkpoint_file} ({size_gib:.2f} GiB)"
        ):
            model, alphabet = load_local_checkpoint(checkpoint_file, torch, esm)
    else:
        with progress.stage(
            f"Loading named checkpoint {checkpoint} (cache or download)"
        ):
            model, alphabet = esm.pretrained.load_model_and_alphabet(checkpoint)
    with progress.stage(f"Preparing model on {device}"):
        model.eval().to(device)
        convert = alphabet.get_batch_converter()

    site_ids, vectors = [], []
    started = monotonic()
    state = (0, 0, "")

    def inference_status():
        completed, embedded, current = state
        elapsed = monotonic() - started
        eta = (
            f" | rough ETA {duration(elapsed * (total_jobs - completed) / completed)}"
            if completed
            else ""
        )
        in_flight = f" | current window {current}" if current else ""
        return (
            f"Windows {completed:,}/{total_jobs:,} ({completed / total_jobs:.1%}) | "
            f"sites {embedded:,}/{total_sites:,}{eta}{in_flight}"
        )

    with (
        progress.stage("Running ESM-2 inference", inference_status),
        torch.inference_mode(),
    ):
        layer = model.num_layers
        for completed, ((accession, clip), members) in enumerate(jobs.items(), start=1):
            state = (
                completed - 1,
                len(site_ids),
                f"{accession} ({len(clip):,} residues)",
            )
            _, _, tokens = convert([(accession, clip)])
            indices = [pos + int(alphabet.prepend_bos) for _, pos in members]
            if not (tokens[0, indices] == alphabet.get_idx("C")).all():
                raise ValueError(
                    f"ESM token is not cysteine at a validated position in {accession}"
                )
            rep = model(tokens.to(device), repr_layers=[layer])["representations"][
                layer
            ][0]
            vectors.append(rep[indices].float().cpu().numpy())
            site_ids.extend(site for site, _ in members)
            state = (completed, len(site_ids), "")
            if completed == 1 or completed == total_jobs:
                progress.write(inference_status())

    with progress.stage("Writing compressed embedding archive"):
        # Close the handle before reopening it on Windows. Publish only a
        # complete archive, so an interrupted write leaves any old output intact.
        with NamedTemporaryFile(
            dir=output.parent,
            prefix=output.stem + ".",
            suffix=".partial.npz",
            delete=False,
        ) as handle:
            temp = Path(handle.name)
        try:
            np.savez_compressed(
                temp,
                site_ids=site_ids,
                vectors=np.concatenate(vectors),
                fasta_sha256=digest(fasta_path),
                checkpoint=checkpoint,
                layer=layer,
            )
            os.replace(temp, output)
        finally:
            temp.unlink(missing_ok=True)
    progress.write(f"Complete. Saved {len(site_ids):,} site vectors to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("merged", "fasta", "out"):
        parser.add_argument("--" + arg, required=True)
    parser.add_argument("--checkpoint", default="esm2_t33_650M_UR50D")
    parser.add_argument(
        "--checkpoint-file", help="Local pretrained .pt file from a trusted source"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--progress-seconds",
        type=int,
        default=30,
        help="Seconds between progress updates (default: 30)",
    )
    args = parser.parse_args()
    if args.progress_seconds < 1:
        parser.error("--progress-seconds must be a positive integer")
    embed(
        args.merged,
        args.fasta,
        args.out,
        args.checkpoint,
        args.device,
        checkpoint_file=args.checkpoint_file,
        progress_seconds=args.progress_seconds,
    )

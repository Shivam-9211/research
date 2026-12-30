"""Prepare, review and evaluate person-category candidates from MOSEv2 tracks."""

import argparse
import json
import os
import re
import sqlite3
import sys
from contextlib import closing
from pathlib import Path, PureWindowsPath

from .mosev2_clip import (
    DEFAULT_PERSON_THRESHOLD, MODEL, OTHER_PROMPTS, PERSON_PROMPTS, WEIGHTS, WEIGHTS_REVISION,
    ClipScorer, summarize,
)
from .mosev2_data import CROPS_PER_TRACK, Dataset, masked_crop
from .mosev2_study import Study


def inputs(args):
    root = args.dataset_root
    if root is None and args.train_dir is None:
        local = os.getenv("LOCALAPPDATA")
        if not local:
            raise ValueError("Set --dataset-root or --train-dir to your extracted MOSEv2 training files")
        root = Path(local) / "Research" / "MOSEv2"

    train_dir = args.train_dir
    if train_dir is None:
        options = (root / "extracted" / "train", root / "train", root)
        train_dir = next((path for path in options if path.is_dir()), options[0])
        if not (train_dir / "JPEGImages").is_dir() and (train_dir / "train" / "JPEGImages").is_dir():
            train_dir = train_dir / "train"

    metadata = args.metadata
    if metadata is None and root is not None:
        options = (root / "archives" / "meta_train.json", root / "meta_train.json", train_dir / "meta.json")
        metadata = next((path for path in options if path.is_file()), options[-1])
    dataset = Dataset(train_dir, metadata, args.images, args.masks)
    output = args.output.resolve()
    protected = (dataset.root, dataset.images, dataset.masks)
    if root is not None:
        protected += (root.resolve(),)
    elif dataset.metadata.parent.name == "archives":
        protected += (dataset.metadata.parent.parent,)
    if any(output.is_relative_to(path) for path in protected):
        raise ValueError("Choose an --output directory outside the source dataset")
    return dataset, output


def checkpoint_dataset(study, args):
    dataset, _ = inputs(args)
    if study.setting("dataset") != dataset.identity:
        raise ValueError("Source paths or training metadata changed since prepare")
    return dataset


def classify(study, args):
    saved = study.run_config(args.run, required=False) or {}
    person_threshold = args.person_threshold
    if person_threshold is None:
        person_threshold = saved.get("person_threshold", DEFAULT_PERSON_THRESHOLD)
    confidence_threshold = args.confidence_threshold
    if confidence_threshold is None:
        confidence_threshold = saved.get("confidence_threshold", 0.80)
    scoring = {
        "protocol_version": 1, "model": MODEL, "pretrained": WEIGHTS,
        "weights_revision": WEIGHTS_REVISION, "device": "cpu",
        "crops_per_track": CROPS_PER_TRACK,
        "person_prompts": list(PERSON_PROMPTS), "non_person_prompts": list(OTHER_PROMPTS),
    }
    config = {**scoring, "person_threshold": person_threshold, "confidence_threshold": confidence_threshold}
    source_run = args.reuse_scores_from
    if source_run is None:
        source_run = saved.get("development_score_source")
    if source_run is not None:
        config["development_score_source"] = source_run
    reuse = args.scope == "development" and source_run is not None
    dataset = None
    if reuse:
        if source_run == args.run:
            raise ValueError("Use a separate --run to reuse development scores")
        source = study.run_config(source_run)
        if any(source.get(key) != value for key, value in scoring.items()):
            raise ValueError(f"Incompatible score settings in source run {source_run!r}")
        study.require_complete(source_run, "development")
    else:
        dataset = checkpoint_dataset(study, args)
    if args.scope != "full":
        study.require_scanned(args.scope)
    study.authorize_run(args.run, args.scope, config)
    scorer = None
    videos = study.video_ids(args.scope)
    pending = [video_id for video_id in videos if not study.completed(args.run, video_id)]
    print(f"{args.scope}: {len(videos) - len(pending)}/{len(videos)} videos already scored", flush=True)
    if reuse and pending:
        print(f"Reusing saved development frame scores from {source_run!r}", flush=True)
    for index, video_id in enumerate(pending, len(videos) - len(pending) + 1):
        if not reuse:
            study.ensure_scanned(dataset, video_id)
        tracks = study.tracks(video_id)
        if reuse:
            cached = study.development_scores(source_run, video_id)
            if cached.keys() != {track.object_id for track in tracks}:
                raise ValueError(f"Incomplete development frame scores in run {source_run!r} for {video_id}")
        predictions = []
        for track in tracks:
            if reuse:
                scores = cached[track.object_id]
            elif track.views:
                if scorer is None:
                    scorer = ClipScorer(study.directory / "weights", args.threads)
                crops = [masked_crop(*dataset.load_view(view, track.object_id)) for view in track.views]
                scores = scorer.score(crops)
            else:
                scores = []
            predictions.append((track.object_id, summarize(
                scores, track.views, confidence_threshold, person_threshold=person_threshold,
            )))
        study.save_predictions(args.run, video_id, predictions)
        print(f"{args.scope}: {index}/{len(videos)} {video_id}, {len(predictions)} objects", flush=True)
    study.export(args.run)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, help="MOSEv2 root containing extracted/ and archives/")
    parser.add_argument("--train-dir", type=Path, help="Override the directory containing training images and masks")
    parser.add_argument("--metadata", type=Path, help="Override the training metadata JSON")
    parser.add_argument("--images", type=Path, help="Override the training JPEGImages directory")
    parser.add_argument("--masks", type=Path, help="Override the training Annotations directory")
    parser.add_argument("--output", type=Path, default=Path("results/mosev2_person"))
    parser.add_argument("--run", default="baseline", help="Name for one scoring configuration")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Freeze the pilot and scan its 100 videos for visible masks")
    prepare.add_argument("--seed", type=int, default=20261222)
    classify_parser = commands.add_parser("classify", help="Score candidates on CPU and export manifests")
    classify_parser.add_argument("scope", choices=("development", "holdout", "full"))
    classify_parser.add_argument("--threads", type=int, default=4)
    classify_parser.add_argument("--person-threshold", type=float, help="Mean person-score cutoff (new run default 0.50)")
    classify_parser.add_argument("--confidence-threshold", type=float, help="Review cutoff (new run default 0.80)")
    classify_parser.add_argument("--reuse-scores-from", metavar="RUN",
                                 help="Reuse a completed run's frame scores for development only")
    review = commands.add_parser("review", help="Serve a local browser review queue")
    review.add_argument("scope", choices=("development", "holdout", "full"))
    review.add_argument("--reviewer", required=True, help="Reviewer name or stable ID")
    review.add_argument("--port", type=int, default=8765)
    commands.add_parser("seal-holdout", help="Freeze blind manual labels and export the independent target CSV")
    evaluate = commands.add_parser("evaluate", help="Compare predictions against saved human labels")
    evaluate.add_argument("scope", choices=("development", "holdout"))
    commands.add_parser("export", help="Regenerate the CSV and JSON manifests from checkpoints")
    return parser


def main(argv=None):
    parser = cli()
    args = parser.parse_args(argv)
    if (not re.fullmatch(r"[a-z][a-z0-9_-]{0,49}", args.run)
            or PureWindowsPath(args.run).is_reserved() or args.run == "weights"):
        parser.error("--run must be a lowercase filename-safe name beginning with a letter, distinct from weights")
    if args.command == "classify":
        if args.threads < 1:
            parser.error("--threads must be positive")
        if args.person_threshold is not None and not 0 <= args.person_threshold <= 1:
            parser.error("--person-threshold must be in [0, 1]")
        if args.confidence_threshold is not None and not 0.5 <= args.confidence_threshold <= 1:
            parser.error("--confidence-threshold must be in [0.5, 1]")
        if args.reuse_scores_from is not None and args.scope != "development":
            parser.error("--reuse-scores-from is only available for development")
    if args.command == "review" and (not args.reviewer.strip() or not 0 <= args.port <= 65535):
        parser.error("review needs a nonempty --reviewer and a valid --port")
    try:
        output = args.output.resolve()
        if args.command == "prepare":
            dataset, output = inputs(args)
            output.mkdir(parents=True, exist_ok=True)
        elif not (output / "checkpoints.sqlite3").is_file():
            raise ValueError("Run prepare first using this --output directory")
        with closing(Study(output)) as study:
            if args.command == "prepare":
                study.prepare(dataset, args.seed)
                pilot = study.video_ids("development") + study.video_ids("holdout")
                newly_scanned = 0
                for index, video_id in enumerate(pilot, 1):
                    if study.ensure_scanned(dataset, video_id):
                        newly_scanned += 1
                        print(f"pilot evidence: {index}/{len(pilot)} {video_id}", flush=True)
                print(f"pilot evidence: {len(pilot) - newly_scanned} checkpointed, "
                      f"{newly_scanned} newly scanned", flush=True)
            else:
                if args.command == "classify":
                    classify(study, args)
                elif args.command == "review":
                    from .mosev2_review import review_server

                    dataset = checkpoint_dataset(study, args)
                    with review_server(dataset, study, args.scope, args.run, args.reviewer, args.port) as server:
                        print(f"Open http://127.0.0.1:{server.server_port}/ for {args.scope} review", flush=True)
                        server.serve_forever()
                elif args.command == "seal-holdout":
                    study.seal_holdout()
                elif args.command == "evaluate":
                    report = study.evaluate(args.run, args.scope)
                    print(json.dumps({key: val for key, val in report.items()
                                      if key not in {"config", "errors_and_abstentions"}}, indent=2))
                elif args.command == "export":
                    study.export(args.run)
    except KeyboardInterrupt:
        print("Stopped. Completed videos and saved reviews are checkpointed.", file=sys.stderr)
        return 130
    except (ValueError, OSError, sqlite3.Error, RuntimeError) as error:
        print(f"MOSEv2: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

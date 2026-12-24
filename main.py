"""End-to-end pipeline: TransMTL + OntoKG.

Paths and the OntoKG switch are in pipeline_config.py, model hyper-parameters in conf.py.

Stages:
  [A] split  : raw CSV -> data_split/{train,val,test,trainval}.csv
  [B] ontokg : modules 1-7 -> data/kge/entity_embeddings.pt
  [C] train  : train TransMTL (with the knowledge graph if OntoKG is on)
  [D] test   : ROUGE and keyphrase scores on the held-out test set

Usage:
  python main.py                       # all stages, settings from pipeline_config.py
  python main.py --use-ontokg          # turn OntoKG on for this run
  python main.py --no-ontokg           # baseline for this run
  python main.py --stage train         # one stage: split | ontokg | train | test
  python main.py --skip-existing       # skip steps whose output already exists
"""
import os
import sys
import time
import argparse
import subprocess
from types import SimpleNamespace

import conf as cfg
import pipeline_config as P
from split_dataset import split_dataset


# Default arguments, taken from pipeline_config
def make_args(stage="all", use_ontokg=None, skip_existing=False,
              data_csv=None, pretrained_vec=None, save_path=None,
              cfg_module=None):
    """Build 'args' from a config module (default: pipeline_config), kept in args.P for all stages."""
    Pc = cfg_module or P
    if use_ontokg is None:
        use_ontokg = Pc.USE_ONTOKG
    return SimpleNamespace(
        stage=stage,
        use_ontokg=use_ontokg,
        skip_existing=skip_existing,
        data_csv=data_csv or Pc.RAW_DATA_CSV,
        pretrained_vec=pretrained_vec or Pc.PRETRAINED_VEC,
        save_path=save_path or Pc.SAVE_PATH,
        P=Pc,
    )


# Run one OntoKG module as a subprocess
def run_module(script: str, env: dict, output_path: str = None, skip_existing: bool = False):
    if skip_existing and output_path and os.path.exists(output_path):
        print(f"--- Skipping {script} ({output_path} exists)")
        return
    print(f"\n>>> Running {script} ...")
    t0 = time.time()
    result = subprocess.run([sys.executable, script], env=env)
    if result.returncode != 0:
        print(f"!!! {script} FAILED (returncode={result.returncode}). Pipeline stopped.")
        sys.exit(result.returncode)
    print(f"<<< {script} finished in {time.time() - t0:.1f}s")


# [A] Split the data
def stage_split(args):
    print("\n" + "=" * 64 + "\n[A] SPLIT THE DATA INTO TRAIN/VAL/TEST\n" + "=" * 64)
    if args.skip_existing and os.path.exists(args.P.TRAINVAL_CSV):
        print(f"--- Skipping split ({args.P.TRAINVAL_CSV} exists)")
        return
    split_dataset(args.data_csv, args.P.SPLIT_DIR,
                  val_ratio=args.P.VAL_RATIO, test_ratio=args.P.TEST_RATIO, seed=args.P.SEED)


# [B] Build OntoKG (modules 1-7) on trainval
def stage_ontokg(args):
    print("\n" + "=" * 64 + "\n[B] BUILD ONTOKG (modules 1-7) on trainval\n" + "=" * 64)
    if not os.path.exists(args.P.TRAINVAL_CSV):
        print(f"!!! {args.P.TRAINVAL_CSV} not found. Run --stage split first.")
        sys.exit(1)

    env = args.P.ontokg_env()
    for script in args.P.ONTOKG_MODULES:
        run_module(script, env,
                   output_path=args.P.ONTOKG_MODULE_OUTPUTS.get(script),
                   skip_existing=args.skip_existing)


# OntoKG arguments shared by train and test
def _ontokg_kwargs(args):
    if not args.use_ontokg:
        return dict(use_ontokg=False, entity_emb_path=None, entity_idx_path=None)
    return dict(
        use_ontokg=True,
        entity_emb_path=args.P.ENTITY_EMB,
        entity_idx_path=args.P.ENTITY_IDX_JSON,
    )


# [C] Train
def stage_train(args):
    tag = "(+OntoKG)" if args.use_ontokg else "(baseline)"
    print("\n" + "=" * 64 + f"\n[C] TRAIN TransMTL {tag}\n" + "=" * 64)
    from transmtl.train import train_model

    presplit_kwargs = dict(
        train_csv=getattr(args.P, "TRAIN_CSV", None),
        val_csv=getattr(args.P, "VAL_DATA_CSV", getattr(args.P, "VAL_CSV", None)),
        tokenizer_csv=getattr(args.P, "TOKENIZER_CSV", getattr(args.P, "TRAINVAL_CSV", None)),
    )
    _epochs = getattr(args, "epochs_override", None) or cfg.NUM_EPOCHS
    train_model(
        args.P.TRAIN_DATA_CSV, args.save_path, cfg.PAD_IDX, cfg.LABEL_SMOOTHING,
        args.pretrained_vec, cfg.NUM_LAYER, cfg.D_MODEL, cfg.NUM_HEADS, cfg.DFF,
        cfg.LEN_IN, cfg.LEN_OUT, cfg.DROPOUT, cfg.FREEZE_EMBEDDINGS,
        cfg.MMOE_NUM_EXPERTS, cfg.MMOE_EXPERT_HIDDEN, cfg.MMOE_GATE_HIDDEN,
        cfg.MMOE_DROPOUT, cfg.MMOE_USE_RESIDUAL, cfg.MMOE_GATE_TEMPERATURE,
        cfg.MMOE_RESIDUAL_SCALE, cfg.LR_BASE, cfg.WEIGHT_DECAY, _epochs,
        cfg.WARMUP_MMOE_EPOCHS, cfg.MMOE_ENTROPY_LAMBDA, cfg.CLIP_NORM,
        cfg.IGNORE_INDEX, cfg.NUM_WORKERS, cfg.BATCH_SIZE, cfg.USE_MMOE,
        cfg.DEVICE, cfg.SIZE_VOCAB,
        **_ontokg_kwargs(args),
        **presplit_kwargs,
        # Second stage: load the backbone, freeze it, train only the keyphrase branch
        finetune_key_from=getattr(args, "finetune_from", None),
        # The baseline does not need the best-ROUGE checkpoint
        save_sumbest=(not getattr(args, "no_save_sumbest", False)) and args.use_ontokg,
    )


# [D] Test
def stage_test(args):
    print("\n" + "=" * 64 + "\n[D] TEST OFFLINE (batch)\n" + "=" * 64)
    from transmtl.tester import run_test

    if not os.path.exists(args.save_path):
        print(f"!!! Checkpoint {args.save_path} not found. Train first.")
        sys.exit(1)

    run_test(
        args.save_path, args.P.TEST_DATA_CSV, cfg.LEN_IN, cfg.LEN_OUT, cfg.NUM_WORKERS,
        cfg.BATCH_SIZE, cfg.D_MODEL, cfg.PAD_IDX, args.pretrained_vec,
        cfg.NUM_LAYER, cfg.NUM_HEADS, cfg.DFF, cfg.DROPOUT, cfg.FREEZE_EMBEDDINGS,
        cfg.MMOE_NUM_EXPERTS, cfg.MMOE_EXPERT_HIDDEN, cfg.MMOE_GATE_HIDDEN,
        cfg.MMOE_DROPOUT, cfg.MMOE_USE_RESIDUAL, cfg.MMOE_GATE_TEMPERATURE,
        cfg.MMOE_RESIDUAL_SCALE, cfg.IGNORE_INDEX, cfg.DEVICE, cfg.USE_MMOE,
        cfg.SIZE_VOCAB,
        **_ontokg_kwargs(args),
        tokenizer_csv=getattr(args.P, "TOKENIZER_CSV", getattr(args.P, "TRAINVAL_CSV", None)),
        test_mode=getattr(args, "test_mode", None) or getattr(args.P, "TEST_MODE", "offline"),
        okg_data_dir=getattr(args.P, "DATA_DIR", None),
        okg_device=getattr(args.P, "OKG_DEVICE", cfg.DEVICE),
        # Use the same decoding settings for all models that are compared
        beam_size=getattr(args, "beam_size", 3),
        len_penalty=getattr(args, "len_penalty", 0.6),
        dump_preds_path=getattr(args, "dump_preds", None),
    )


# Command line
def main():
    ap = argparse.ArgumentParser(description="TransMTL + OntoKG pipeline (one command)")
    ap.add_argument("--stage", default="all",
                    choices=["all", "split", "ontokg", "train", "test"])
    ap.add_argument("--data-csv", dest="data_csv", default=P.RAW_DATA_CSV)
    ap.add_argument("--pretrained-vec", dest="pretrained_vec", default=P.PRETRAINED_VEC)
    ap.add_argument("--save-path", dest="save_path", default=P.SAVE_PATH)
    ap.add_argument("--skip-existing", dest="skip_existing", action="store_true",
                    help="Skip steps whose output already exists.")
    ap.add_argument("--test-mode", dest="test_mode", default=None,
                    choices=["offline", "online", "static"],
                    help="How the graph is used at test time: offline (read-only) | "
                         "online (updated from the test article) | static (by article_id). "
                         "Default: TEST_MODE in pipeline_config.")
    ap.add_argument("--no-save-sumbest", dest="no_save_sumbest", action="store_true",
                    help="Do not save the *_sumbest.pt checkpoint. "
                         "By default it is saved for TransMTL+OntoKG only.")
    ap.add_argument("--dump-preds", dest="dump_preds", default=None,
                    help="Write per-article predictions (keyphrases + ROUGE) to a .pkl file for "
                         "the bootstrap test, e.g. ./Results_Score/preds_full.pkl")
    ap.add_argument("--beam-size", dest="beam_size", type=int, default=3,
                    help="Beam size at test time (default 3).")
    ap.add_argument("--len-penalty", dest="len_penalty", type=float, default=0.6,
                    help="Beam-search length penalty at test time (default 0.6; "
                         "higher values give longer summaries).")
    ap.add_argument("--finetune-from", dest="finetune_from", default=None,
                    help="Load the backbone from this checkpoint, freeze it and "
                         "train only the keyphrase branch (final_key_proj + CRF + GraphEncoder "
                         "+ GatedFusion). The summary branch is unchanged.")
    ap.add_argument("--epochs", dest="epochs_override", type=int, default=None,
                    help="Override NUM_EPOCHS in conf.py.")
    ap.add_argument("--use-ontokg", dest="use_ontokg", action="store_true", default=None)
    ap.add_argument("--no-ontokg", dest="use_ontokg", action="store_false")
    ap.set_defaults(use_ontokg=None)  # None: use pipeline_config.USE_ONTOKG
    args = ap.parse_args()
    args.P = P

    if args.use_ontokg is None:
        args.use_ontokg = P.USE_ONTOKG

    P.ensure_dirs()
    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)

    print(f"OntoKG: {'ON' if args.use_ontokg else 'OFF (baseline)'} | "
          f"stage={args.stage} | save={args.save_path}")

    t_start = time.time()
    if args.stage in ("all", "split"):
        stage_split(args)
    if args.stage in ("all", "ontokg") and args.use_ontokg:
        stage_ontokg(args)
    elif args.stage == "ontokg" and not args.use_ontokg:
        print("(stage=ontokg skipped because OntoKG is OFF. Use --use-ontokg to turn it on.)")
    if args.stage in ("all", "train"):
        stage_train(args)
    if args.stage in ("all", "test"):
        stage_test(args)

    print("\n" + "=" * 64 + f"\nPIPELINE FINISHED in {time.time() - t_start:.1f}s\n" + "=" * 64)


if __name__ == "__main__":
    main()

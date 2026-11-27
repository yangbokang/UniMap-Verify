import importlib
import sys


USAGE = """Usage:
  python main.py --train [train.py arguments]
  python main.py --val [evaluate.py arguments]

Examples:
  python main.py --train --data-root DATA --jsonl-path LABELS.jsonl --save-root OUT --feature-cache-root CACHE
  python main.py --val --dataset inria --checkpoint CKPT --cache-root CACHE --eval-split val
"""


def main():
    argv = sys.argv[1:]
    train_mode = "--train" in argv
    val_mode = "--val" in argv
    if train_mode == val_mode:
        print(USAGE, file=sys.stderr)
        raise SystemExit(2)

    mode_flag = "--train" if train_mode else "--val"
    argv.remove(mode_flag)
    target_name = "train" if train_mode else "evaluate"
    sys.argv = [f"{target_name}.py", *argv]
    target = importlib.import_module(target_name)
    target.main()


if __name__ == "__main__":
    main()

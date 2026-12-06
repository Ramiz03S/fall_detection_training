import os
import json
from pathlib import Path
from dotenv import load_dotenv
import numpy as np
import keras
from sklearn.metrics import roc_curve
from dataset_utils import make_X_Y, normalize
import optuna

STUDY_NAME = "kfall_2"
DATASET_USED = "kfall" # or "sisfall"
ALPHA_FALLS = None
GAMMA = None
N_FOLDS = 5
BATCH_SIZE = 512
MIN_TPR = 0.98


def threshold_at_min_tpr(y, p, min_tpr=MIN_TPR):
    # roc_curve returns thresholds in decreasing order, with TPR non-decreasing.
    # The first index where TPR >= min_tpr is the HIGHEST threshold that still reaches the target sensitivity,
    # i.e. the one with the best specificity among those meeting the constraint.
    fpr, tpr, thr = roc_curve(y, p)
    idx = int(np.argmax(tpr >= min_tpr))
    # roc_curve counts a window as positive when p >= thr, but keras.metrics.Recall and test.py use p > thr.
    # Step one float32 ulp down so the window sitting exactly at the threshold is still counted as a fall.
    return float(np.nextafter(np.float32(thr[idx]), np.float32(0)))


def main():
    load_dotenv(override=True)

    if DATASET_USED == "sisfall":
        dataset_processed_path = Path(os.environ.get("SISFALL_DATASET_PROCESSED_ROOT"))
    elif DATASET_USED == "kfall":
        dataset_processed_path = Path(os.environ.get("KFALL_DATASET_PROCESSED_ROOT"))

    optuna_root = Path(os.environ.get("OPTUNA_RUNS_ROOT"))
    study = optuna.load_study(study_name=STUDY_NAME, storage=f"sqlite:///{str(optuna_root/'tuning.db')}")

    stored_dataset = study.user_attrs.get("dataset")
    if stored_dataset != DATASET_USED:
        raise ValueError(f"Study '{STUDY_NAME}' was run on {stored_dataset!r}, but DATASET_USED is {DATASET_USED!r}.")

    if ALPHA_FALLS is None and GAMMA is None:
        best = study.best_trial
        alpha, gamma = best.params["alpha"], best.params["gamma"]
        print(f"Best trial #{best.number}: alpha={alpha}, gamma={gamma}, pAUC mean={best.value:.4f}")
    else:
        alpha, gamma = ALPHA_FALLS, GAMMA

    # Same naming as train_optuna.py: RUN = f"optuna_run_a_{ALPHA_FALLS}_g_{GAMMA}"
    run_name = f"optuna_run_a_{alpha}_g_{gamma}"
    run_path = optuna_root/DATASET_USED/f'study_{STUDY_NAME}'/f'run_{run_name}'
    if not run_path.exists():
        raise FileNotFoundError(f"No run folder at {run_path}")
    print("Run folder:", run_path)

    thresholds = []

    for fold in range(N_FOLDS):
        with open(run_path/f'fold_{fold}_hparams.json') as f:
            hp = json.load(f)

        X_val, Y_val = make_X_Y(hp['val_set'], dataset_processed_path)

        stats = np.load(run_path/f'norm_stats_fold_{fold}.npz')
        mean, std = stats["mean"], stats["std"]

        model = keras.models.load_model(run_path/'models'/f'fold_{fold}.keras', compile=False)
        p = model.predict(normalize(X_val, mean, std), batch_size=BATCH_SIZE, verbose=0)[:, 1]
        y = Y_val.argmax(axis=1)

        t = threshold_at_min_tpr(y, p)
        thresholds.append(t)
        print(f"fold {fold}: threshold {t!r}")

    threshold_mean = float(np.mean(thresholds))

    with open(run_path/'threshold_result.json', "w") as f:
        json.dump({"study_name": STUDY_NAME,
                   "run": run_name,
                   "alpha": alpha,
                   "gamma": gamma,
                   "min_tpr": MIN_TPR,
                   "threshold_per_fold": thresholds,
                   "threshold_mean": threshold_mean,
                   "threshold_std": float(np.std(thresholds))}, f, indent=4)

    print(f"\nFor test.py: ALPHA_FALLS = {alpha}, GAMMA = {gamma}, THRESHOLD_FALLS = {threshold_mean!r}")


if __name__ == "__main__":
    main()
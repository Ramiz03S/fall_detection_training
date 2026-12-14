import os
import json
from pathlib import Path
from dotenv import load_dotenv
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from collections import Counter
import scipy
import tensorflow as tf
import keras
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from dataset_utils import make_X_Y, fit_normalizer, normalize
from datetime import datetime
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN_DESCRIPTION = ""
DATASET_USED = "sisfall" # or "kfall"
RUN = DATASET_USED
EPOCHS = 200
BATCH_SIZE = 512
ALPHA_FALLS = 0.97
GAMMA = 2
THRESHOLD_FALLS = 0.460
RATE_FALLS = {"sisfall": 0.024, "kfall": 0.109}[DATASET_USED]
LEARNING_RATE = 0.0005
SPLIT_SEED = 5   # must match train.py so the test subjects are the same
TRAIN_SEED = 5
DATETIME = str(datetime.now().replace(microsecond=0))
TEST_SIZE = 0.15 # must match train.py so the test subjects are the same
MIN_TPR = 0.98


sisfall_subject_adult_list = [f"SA{str(i).zfill(2)}" for i in range(1, 24)]
sisfall_subject_elderly_list = [f"SE{str(i).zfill(2)}" for i in range(1, 16)]

sisfall_subject_list = sisfall_subject_adult_list + sisfall_subject_elderly_list
# 0 subjects are complete with falls and adl, 1 subjects just have adls
sisfall_subject_type_list = [0 for _ in range(1,24)] + [1 for _ in range(1,6)] + [0] + [1 for _ in range(7,16)]

kfall_subject_list = [
    "SA06", "SA07", "SA08", "SA09", "SA10", "SA11", "SA12", "SA13",
    "SA14", "SA15", "SA16", "SA17", "SA18", "SA19", "SA20", "SA21",
    "SA22", "SA23", "SA24", "SA25", "SA26", "SA27", "SA28", "SA29",
    "SA30", "SA31", "SA32", "SA33", "SA35", "SA36", "SA37", "SA38",
]

def make_TinyCNN():

    inputs = keras.Input(shape=(6, 50, 1))
    # normalization = keras.layers.Normalization(axis=1)(inputs)
    temp_conv = keras.layers.Conv2D(filters=8, kernel_size=(1,16), padding="same")(inputs)
    relu1 = keras.layers.Activation('relu')(temp_conv)
    spatial_conv = keras.layers.Conv2D(filters=8, kernel_size=(6,1), padding="same")(relu1)
    relu2 = keras.layers.Activation('relu')(spatial_conv)
    global_avg_pooling = keras.layers.GlobalAveragePooling2D()(relu2)
    outputs = keras.layers.Dense(units=2, activation="softmax")(global_avg_pooling)

    return keras.Model(inputs=inputs, outputs=outputs)

def output_bias_init(tinyCNN_model_instance):
    dense_layer = tinyCNN_model_instance.layers[-1]
    dense_layer.bias.assign(np.log([1 - RATE_FALLS, RATE_FALLS]).astype("float32"))

def model_loss_fun(alpha_falls = None, gamma = None):
    if alpha_falls is not None and gamma is not None:
        loss=keras.losses.CategoricalFocalCrossentropy(alpha=[1 - alpha_falls, alpha_falls], gamma=gamma)

    return loss

def compile_model(tinyCNN_model_instance, loss_fun, lr = LEARNING_RATE):
    tinyCNN_model_instance.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        jit_compile=False,
        loss=loss_fun,
        metrics=[
            # Recall divides true_positives by the sum of true_positives and false_negatives
            keras.metrics.Recall(class_id=1, name="sensitivity", thresholds=THRESHOLD_FALLS),
            # TP (correct falls) / (TP (correct falls) + FN (Falls predicted as ADLs))
            # Of the actual falls, how many did the model catch (as falls)?
            # miss rate is (1 − sensitivity)
            keras.metrics.Recall(class_id=0, name="specificity", thresholds=1-THRESHOLD_FALLS),
            # TP (correct ADLs) / (TP (correct ADLs) + FN (ADLs predicted as Falls))
            # Of the actual negatives (ADL), how many did the model correctly reject (as falls)?
            # 1 − specificity is the false alarm rate
        ])

def confusion_metrics(y_true = None, p_fall = None, threshold=THRESHOLD_FALLS):
    # y_true: 1 = fall, 0 = ADL. p_fall: softmax probability of the fall class.
    # A window counts as a fall when p_fall > threshold, the same strict ">" rule keras.metrics.Recall uses,
    # so these numbers match the "sensitivity"/"specificity" metrics logged during training.
    pred_fall = p_fall > threshold
    tp = int(np.sum(pred_fall & (y_true == 1)))
    fn = int(np.sum(~pred_fall & (y_true == 1)))
    tn = int(np.sum(~pred_fall & (y_true == 0)))
    fp = int(np.sum(pred_fall & (y_true == 0)))
    return {
        "n_windows": int(len(y_true)),
        "n_falls": tp + fn,
        "n_adls": tn + fp,
        "tp": tp, "fn": fn, "tn": tn, "fp": fp,
        # None when the subject/set has no windows of that class (e.g. SisFall elderly subjects with ADLs only)
        "sensitivity": tp / (tp + fn) if (tp + fn) > 0 else None,
        "specificity": tn / (tn + fp) if (tn + fp) > 0 else None,
    }

# Falls are always orange and ADLs always blue, so sensitivity (about falls) is orange and specificity (about ADLs) is blue.
COLOR_FALL = "#f47230"
COLOR_ADL = "#257de0"
COLOR_REF = "#666666"

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e0e0e0",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "legend.frameon": False,
})

def _save(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved plot:", path)

def _zoomed_lower_limit(values, step=0.02, margin=0.01):
    # Lowest value minus a small margin, rounded down to a multiple of `step`, so the axis zooms in on the data.
    return max(0.0, np.floor((min(values) - margin) / step) * step)

def plot_confusion_matrix(m, save_path):
    # m: the dict from confusion_metrics(). Cells are coloured by row-normalised rate, so the small fall row
    # is as readable as the large ADL row; each cell shows the count and the row percentage.
    counts = np.array([[m["tn"], m["fp"]],
                       [m["fn"], m["tp"]]])
    rates = counts / counts.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{counts[i, j]}\n({100 * rates[i, j]:.1f}%)", ha="center", va="center",
                    color="white" if rates[i, j] > 0.5 else "#191919")
    ax.set_xticks([0, 1], labels=["ADL", "Fall"])
    ax.set_yticks([0, 1], labels=["ADL", "Fall"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.grid(False)
    ax.set_title(f"Test confusion matrix (threshold {THRESHOLD_FALLS:.3f})")
    _save(fig, save_path)

def plot_score_distributions(y, p_fall, save_path):
    # For every test window the model outputs a fall probability. This shows where those probabilities land,
    # separately for true ADL windows (blue) and true fall windows (orange). Each class is shown as a % of its own
    # windows, so the small fall class is visible next to the large ADL class. Everything right of the threshold
    # is predicted "fall": orange left of the line = missed falls, blue right of the line = false alarms.
    bins = np.linspace(0, 1, 51)
    n_adl, n_fall = int(np.sum(y == 0)), int(np.sum(y == 1))
    missed = int(np.sum((y == 1) & ~(p_fall > THRESHOLD_FALLS)))
    false_alarms = int(np.sum((y == 0) & (p_fall > THRESHOLD_FALLS)))

    fig, ax = plt.subplots(figsize=(5, 3.2))
    for cls, n, color, label in [(0, n_adl, COLOR_ADL, f"True ADL (n={n_adl})\nfalse alarms: {false_alarms}"),
                                 (1, n_fall, COLOR_FALL, f"True fall (n={n_fall})\nmissed falls: {missed}")]:
        p = p_fall[y == cls]
        weights = np.full(len(p), 100.0 / max(n, 1))
        ax.hist(p, bins=bins, weights=weights, histtype="stepfilled", color=color, alpha=0.25)
        ax.hist(p, bins=bins, weights=weights, histtype="step", color=color, linewidth=1.5, label=label)
    ax.axvline(THRESHOLD_FALLS, color=COLOR_REF, linestyle="--", linewidth=1,
               label=f"Threshold = {THRESHOLD_FALLS:.3f}")
    ax.text(THRESHOLD_FALLS - 0.02, 1.02, "← predicted ADL", transform=ax.get_xaxis_transform(),
            ha="right", va="bottom", fontsize=8, color=COLOR_REF)
    ax.text(THRESHOLD_FALLS + 0.02, 1.02, "predicted fall →", transform=ax.get_xaxis_transform(),
            ha="left", va="bottom", fontsize=8, color=COLOR_REF)
    ax.set_yscale("log")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Predicted fall probability")
    ax.set_ylabel("% of that class's windows (log)")
    ax.set_title("Where test windows score", pad=18)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), labelspacing=1.0)
    _save(fig, save_path)

def plot_per_subject(per_subject, save_path):
    # Dot plot per test subject (dots, not bars, because the y-axis is zoomed in and does not start at 0).
    # "n/a" means that subject has no windows of that class (e.g. no falls).
    subjects = list(per_subject.keys())
    x = np.arange(len(subjects))
    all_values = [per_subject[s][k] for s in subjects for k in ("sensitivity", "specificity")
                  if per_subject[s][k] is not None]
    lower = _zoomed_lower_limit(all_values + [MIN_TPR])

    fig, ax = plt.subplots(figsize=(max(4, 0.8 * len(subjects) + 1.5), 3.2))
    ax.axhline(MIN_TPR, color=COLOR_REF, linestyle=":", linewidth=1, label=f"Target sensitivity {MIN_TPR}")
    for offset, key, label, color, marker in [(-0.12, "sensitivity", "Sensitivity", COLOR_FALL, "o"),
                                              (0.12, "specificity", "Specificity", COLOR_ADL, "s")]:
        values = [per_subject[s][key] for s in subjects]
        xs = [xi + offset for xi, v in zip(x, values) if v is not None]
        vs = [v for v in values if v is not None]
        ax.plot(xs, vs, linestyle="none", marker=marker, markersize=7, color=color, label=label)
        for xi, v in zip(x, values):
            if v is None:
                ax.text(xi + offset, lower + 0.002, "n/a", ha="center", va="bottom", fontsize=7, color=COLOR_REF)
            else:
                ax.text(xi + offset, v - 0.003, f"{v:.3f}", ha="center", va="top", fontsize=6.5, color="#191919")
    ax.set_xticks(x, labels=subjects, rotation=45, ha="right")
    ax.set_xlim(-0.6, len(subjects) - 0.4)
    ax.set_ylim(lower, 1.005)
    ax.set_ylabel("Rate")
    ax.set_title("Per-subject test results")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    _save(fig, save_path)

def plot_training_curves(log_path, save_path):
    # Reads the CSVLogger file of the final training run. Two separate panels (no shared/dual y-axis):
    # training loss, and training sensitivity/specificity at THRESHOLD_FALLS.
    with open(log_path, newline="") as f:
        rows = list(csv.DictReader(f))
    epoch = np.array([int(r["epoch"]) for r in rows]) + 1
    col = lambda name: np.array([float(r[name]) for r in rows])

    fig, (ax_loss, ax_rate) = plt.subplots(1, 2, figsize=(8, 3.2))
    ax_loss.plot(epoch, col("loss"), color=COLOR_REF, linewidth=1.5)
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Focal loss")
    ax_loss.set_title("Training loss")

    ax_rate.plot(epoch, col("sensitivity"), color=COLOR_FALL, linewidth=1.5, label="Sensitivity")
    ax_rate.plot(epoch, col("specificity"), color=COLOR_ADL, linewidth=1.5, label="Specificity")
    ax_rate.set_xlabel("Epoch")
    ax_rate.set_ylabel("Rate")
    ax_rate.set_ylim(_zoomed_lower_limit(np.r_[col("sensitivity"), col("specificity")]), 1.005)
    ax_rate.set_title(f"Training metrics (threshold {THRESHOLD_FALLS:.3f})")
    ax_rate.legend(loc="lower right")
    fig.tight_layout()
    _save(fig, save_path)

def prepare_subject_files(subject, dataset, resampling_method="decimate"):
    
    load_dotenv(override=True)  

    if dataset == "sisfall":
        dataset_loaded_path = Path(os.environ.get("SISFALL_DATASET_LOADED_ROOT"))
    elif dataset == "kfall":
        dataset_loaded_path = Path(os.environ.get("KFALL_DATASET_LOADED_ROOT"))
    
    subject_files = []
    
    for file in (dataset_loaded_path/subject).iterdir():

        file_dict = {}
        
        trial_df = pd.read_csv(file)

        if dataset == "sisfall":
            # resampling down to 100 Hz
            if resampling_method == "decimate":
                x = trial_df.iloc[:, :6].to_numpy(dtype=float)
                y = trial_df.iloc[:, 6].to_numpy()

                x_100 = scipy.signal.decimate(x, 2, axis=0)
                y_100 = pd.Series(y).groupby(np.arange(len(y)) // 2).max().to_numpy()

                trial_np = np.concatenate((x_100, y_100.reshape(-1, 1)), axis=1)
            elif resampling_method == "average":
                trial_df.index = pd.to_timedelta(np.arange(len(trial_df)) / 200, unit="s")
                df1 = trial_df.iloc[:, [0,1,2,3,4,5]].resample("10ms").mean()
                df2 = trial_df.iloc[:, [6]].resample("10ms").max()
                trial_df = pd.concat([df1, df2],axis=1)
                trial_np = trial_df.to_numpy()

        if dataset == "kfall":
            x = trial_df.iloc[:, 1:7].to_numpy(dtype=float)
            y = trial_df.iloc[:, 7:8].to_numpy(dtype=int)

            trial_np = np.concatenate((x, y), axis=1)

        file_dict["type"] = 0

        if dataset == "kfall":
            is_fall = 20 <= int(file.name[4:6]) <= 34
        if dataset == "sisfall":
            is_fall = file.name.startswith("F")

        # extending the fall phase by 0.5s at 100 Hz (50 samples)
        if is_fall:
            file_dict["type"] = 1
            labels = trial_np[:, -1]
            fall_indicies = np.where(labels == 1)
            last_fall_index = fall_indicies[0][-1]
            extended_fall_range_end = min(labels.shape[0], last_fall_index + 50 + 1)
            labels[last_fall_index + 1: extended_fall_range_end] = 1
            
            # we now cut the remainder of the trial after the extended fall period as advised by the paper
            # will cut after 50 more samples after the extended fall period, to allow for more windows over the fall range
            trial_cut_range_end = min(extended_fall_range_end + 50, labels.shape[0])
            trial_np = trial_np[:trial_cut_range_end]
            
            
        # perform sliding windows of length 50 samples, and stride 10 samples
        windows_view = sliding_window_view(trial_np, 50, axis=0)[::10]
        window_labels = np.zeros(windows_view.shape[0]) # each window gets a final class label of 0 or 1 (fall)
        
        for i, labels in enumerate(windows_view[:,-1]):
            counter = Counter(labels)
            if counter[1]>= 20: 
                window_labels[i] = 1
        
        file_dict["windows"] = windows_view[:,:-1].astype(np.float32)[..., np.newaxis]
        file_dict["labels"] = np.eye(2, dtype=np.int32)[window_labels.astype(np.int32)]

        subject_files.append(file_dict)

    return subject_files

def final_train():

    devices = tf.config.list_physical_devices('GPU')
    print("number of gpu devices: ", len(devices))
    print("printing tf.test.is_built_with_cuda(): ", tf.test.is_built_with_cuda())

    load_dotenv(override=True)

    if DATASET_USED == "sisfall":
        dataset_processed_path = Path(os.environ.get("SISFALL_DATASET_PROCESSED_ROOT"))
        SUBJECTS = sisfall_subject_list
    elif DATASET_USED == "kfall":
        dataset_processed_path = Path(os.environ.get("KFALL_DATASET_PROCESSED_ROOT"))
        SUBJECTS = kfall_subject_list

    print("Data path:", dataset_processed_path.resolve())
    runs_path = (Path(os.environ.get("RUNS_ROOT")))/DATASET_USED
    test_run_path = runs_path/f'test_{RUN}'

    (test_run_path/'models').mkdir(parents=True, exist_ok=True)
    (test_run_path/'metrics').mkdir(parents=True, exist_ok=True)
    (test_run_path/'tensorboard').mkdir(parents=True, exist_ok=True)

    # Same split call as train.py, so the held-out test subjects are identical to the ones never seen during tuning
    if DATASET_USED == "sisfall":
        train_val_set, test_set, train_val_type, test_set_type = train_test_split(sisfall_subject_list, sisfall_subject_type_list, test_size=TEST_SIZE, random_state=SPLIT_SEED, shuffle=True, stratify=sisfall_subject_type_list)
    elif DATASET_USED == "kfall":
        train_val_set, test_set = train_test_split(kfall_subject_list, test_size=TEST_SIZE, random_state=SPLIT_SEED, shuffle=True)

    print("Train+val subjects:", train_val_set)
    print("Test subjects:", test_set)

    hparams = {
        "date_time": DATETIME,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "alpha": ALPHA_FALLS,
        "gamma": GAMMA,
        "threshold_falls": THRESHOLD_FALLS,
        "rate_falls": RATE_FALLS,
        "split_seed": SPLIT_SEED,
        "train_seed": TRAIN_SEED,
        "test_size": TEST_SIZE,
        "min_tpr" : MIN_TPR,
        "run_description": RUN_DESCRIPTION,
        "subjects_used": SUBJECTS,
        "dataset used" : DATASET_USED,
        "train_val_set": train_val_set,
        "test_set": test_set,
    }

    with open(test_run_path/'hparams.json', "w") as f:
        json.dump(hparams, f, indent=4)

    keras.backend.clear_session()
    keras.utils.set_random_seed(TRAIN_SEED)

    X_train, Y_train = make_X_Y(train_val_set, dataset_processed_path)

    assert np.isfinite(X_train).all(), "Dataset contains NaN or Inf"

    csv_logger = keras.callbacks.CSVLogger(test_run_path/'metrics'/'train.log',
                                           separator=',',
                                           append=False)
    tensorboard = keras.callbacks.TensorBoard(test_run_path/'tensorboard'/'train')

    model = make_TinyCNN()
    output_bias_init(model)

    mean, std = fit_normalizer(X_train,
                               save_path=test_run_path/'norm_stats.npz')

    loss_fun = model_loss_fun(alpha_falls = ALPHA_FALLS, gamma = GAMMA)
    compile_model(model, loss_fun)

    model.fit(
        x=normalize(X_train, mean, std),
        y=Y_train,
        shuffle=True, batch_size=BATCH_SIZE, epochs=EPOCHS,
        callbacks=[csv_logger, tensorboard],
        verbose=2)

    model.save(test_run_path/'models'/'final.keras')

def test():

    load_dotenv(override=True)
    keras.backend.clear_session()
    keras.utils.set_random_seed(TRAIN_SEED)
    
    if DATASET_USED == "sisfall":
        dataset_processed_path = Path(os.environ.get("SISFALL_DATASET_PROCESSED_ROOT"))
    elif DATASET_USED == "kfall":
        dataset_processed_path = Path(os.environ.get("KFALL_DATASET_PROCESSED_ROOT"))

    print("Data path:", dataset_processed_path.resolve())

    runs_path = (Path(os.environ.get("RUNS_ROOT")))/DATASET_USED
    test_run_path = runs_path/f'test_{RUN}'
    model = keras.models.load_model(test_run_path/'models'/'final.keras', compile=False)

    with open(test_run_path/'hparams.json') as f:
        hp = json.load(f)
    test_set = hp["test_set"]

    norm_stats = np.load(test_run_path/"norm_stats.npz")
    mean, std = norm_stats["mean"], norm_stats["std"]

    # Test set built one subject at a time so every window keeps its subject id for the per-subject breakdown
    X_test_parts, Y_test_parts, test_subject_ids = [], [], []
    for subject in test_set:
        X_s, Y_s = make_X_Y([subject], dataset_processed_path)
        X_test_parts.append(X_s)
        Y_test_parts.append(Y_s)
        test_subject_ids.extend([subject] * len(Y_s))
    X_test = np.concatenate(X_test_parts, axis=0)
    Y_test = np.concatenate(Y_test_parts, axis=0)
    test_subject_ids = np.array(test_subject_ids)

    assert np.isfinite(X_test).all(), "Dataset contains NaN or Inf"

    X_test_n = normalize(X_test, mean, std)
    p_fall = model.predict(X_test_n, batch_size=BATCH_SIZE, verbose=0)[:, 1]
    y_test = Y_test.argmax(axis=1)

    overall = confusion_metrics(y_test, p_fall)

    # Same McClish-standardized partial AUC as the PAUC callback in train.py (sensitivity range [MIN_TPR, 1.0])
    overall["p_auc"] = float(roc_auc_score(1 - y_test, 1 - p_fall, max_fpr=1 - MIN_TPR))
    overall["roc_auc"] = float(roc_auc_score(y_test, p_fall))

    # Cross-check against Keras's own metrics on the same data
    loss_fun = model_loss_fun(alpha_falls = ALPHA_FALLS, gamma = GAMMA)
    compile_model(model, loss_fun)
    keras_eval = model.evaluate(X_test_n, Y_test, batch_size=BATCH_SIZE, verbose=0, return_dict=True)
    overall["keras_evaluate"] = {k: float(v) for k, v in keras_eval.items()}

    per_subject = {
        subject: confusion_metrics(y_test[test_subject_ids == subject], p_fall[test_subject_ids == subject])
        for subject in test_set
    }

    results = {
        "threshold_falls": THRESHOLD_FALLS,
        "min_tpr": MIN_TPR,
        "test_set": test_set,
        "overall": overall,
        "per_subject": per_subject,
    }

    with open(test_run_path/'test_result.json', "w") as f:
        json.dump(results, f, indent=4)

    # plot_save_path = Path(os.environ.get("PLOT_SAVE_ROOT"))/f"{DATASET_USED}"/f"{RUN}"
    # plot_save_path.mkdir(parents=True, exist_ok=True)
    plot_save_path = test_run_path
    plot_confusion_matrix(overall, plot_save_path/'confusion_matrix.png')
    plot_score_distributions(y_test, p_fall, plot_save_path/'score_distributions.png')
    plot_per_subject(per_subject, plot_save_path/'per_subject.png')
    plot_training_curves(test_run_path/'metrics'/'train.log', plot_save_path/'training_curves.png')

    print(f"\nTest results (threshold {THRESHOLD_FALLS}) on {len(test_set)} subjects, {overall['n_windows']} windows")
    print(f"  Sensitivity: {overall['sensitivity']:.4f}  (TP={overall['tp']}, FN={overall['fn']})")
    print(f"  Specificity: {overall['specificity']:.4f}  (TN={overall['tn']}, FP={overall['fp']})")
    print(f"  pAUC (TPR >= {MIN_TPR}): {overall['p_auc']:.4f}   ROC AUC: {overall['roc_auc']:.4f}")
    print("  Per subject:")
    for subject, m in per_subject.items():
        sens = "  n/a " if m["sensitivity"] is None else f"{m['sensitivity']:.4f}"
        spec = "  n/a " if m["specificity"] is None else f"{m['specificity']:.4f}"
        print(f"    {subject}: sensitivity {sens}  specificity {spec}  (falls={m['n_falls']}, adls={m['n_adls']})")

def test_subject(subject, dataset, model):

    load_dotenv(override=True)
    
    runs_path = (Path(os.environ.get("RUNS_ROOT")))/dataset
    test_run_path = runs_path/f'test_{dataset}'
    # model = keras.models.load_model(test_run_path/'models'/'final.keras', compile=False)

    subject_files = prepare_subject_files(subject, dataset)

    norm_stats = np.load(test_run_path/"norm_stats.npz")
    mean, std = norm_stats["mean"], norm_stats["std"]

    tp, tn, fp, fn = 0, 0, 0, 0

    for file in subject_files:
        X_test = file["windows"]
        Y_test = file["labels"]
        file_type = file["type"]

        X_test_n = normalize(X_test, mean, std)
        prob_fall = model.predict(X_test_n, batch_size=BATCH_SIZE, verbose=0)[:, 1]
        y_test = Y_test.argmax(axis=1)

        pred_fall = prob_fall > THRESHOLD_FALLS

        if(len(np.nonzero(pred_fall)[0]) == 0 and file_type == 0):
            tn += 1
        elif(len(np.nonzero(pred_fall)[0]) != 0 and file_type == 0):
            fp += 1
        elif(len(np.nonzero(pred_fall)[0]) == 0 and file_type == 1):
            fn += 1
        elif(len(np.intersect1d(np.nonzero(pred_fall),np.nonzero(y_test))) != 0 and file_type == 1):
            tp += 1
        elif(len(np.intersect1d(np.nonzero(pred_fall),np.nonzero(y_test))) == 0 and file_type == 1):
            fp += 1

    return {"tp" : tp, "fn" : fn, "fp" : fp, "tn" : tn}

def file_based_test():

    load_dotenv(override=True)

    if DATASET_USED == "sisfall":
        dataset_processed_path = Path(os.environ.get("SISFALL_DATASET_PROCESSED_ROOT"))
    elif DATASET_USED == "kfall":
        dataset_processed_path = Path(os.environ.get("KFALL_DATASET_PROCESSED_ROOT"))

    print("Data path:", dataset_processed_path.resolve())

    runs_path = (Path(os.environ.get("RUNS_ROOT")))/DATASET_USED
    test_run_path = runs_path/f'test_{RUN}'
    model = keras.models.load_model(test_run_path/'models'/'final.keras', compile=False)

    with open(test_run_path/'hparams.json') as f:
        hp = json.load(f)
    test_set = hp["test_set"]

    CM_subjects = {}
    CM_overall = {}
    CM_overall["tp"] = 0 
    CM_overall["tn"] = 0
    CM_overall["fp"] = 0
    CM_overall["fn"] = 0

    for subject in test_set:
        CM = test_subject(subject, DATASET_USED, model)
        tp = CM["tp"]
        tn = CM["tn"]
        fp = CM["fp"]
        fn = CM["fn"]
        CM["sensitivity"] = tp / (tp + fn) if (tp + fn) > 0 else None
        CM["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else None
        CM_subjects[subject] = CM

        CM_overall["tp"] += tp
        CM_overall["tn"] += tn
        CM_overall["fp"] += fp
        CM_overall["fn"] += fn
    
    tp = CM_overall["tp"]
    tn = CM_overall["tn"]
    fp = CM_overall["fp"]
    fn = CM_overall["fn"]

    CM_overall["sensitivity"] = tp / (tp + fn) if (tp + fn) > 0 else None
    CM_overall["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else None

    results = {
        "test_set": test_set,
        "overall": CM_overall,
        "per_subject": CM_subjects,
    }

    with open(test_run_path/'window_based_test_result.json', "w") as f:
            json.dump(results, f, indent=4)
    
    # plot_save_path = Path(os.environ.get("PLOT_SAVE_ROOT"))/f"{DATASET_USED}"/f"{RUN}"
    # plot_save_path.mkdir(parents=True, exist_ok=True)
    plot_save_path = test_run_path/"file_based_plots"
    plot_save_path.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(CM_overall, plot_save_path/'confusion_matrix.png')
    plot_per_subject(CM_subjects, plot_save_path/'per_subject.png')

if __name__ == "__main__":

    pass
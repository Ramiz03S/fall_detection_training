import os
import json
from pathlib import Path
from dotenv import load_dotenv
import numpy as np
import tensorflow as tf
import keras
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from dataset_utils import make_X_Y, fit_normalizer, normalize
from datetime import datetime

RUN = "999"
RUN_DESCRIPTION = ""
DATASET_USED = "sisfall" # or "kfall"
EPOCHS = 1
BATCH_SIZE = 512
ALPHA_FALLS = 0.99
GAMMA = 2.4
THRESHOLD_FALLS = 0.549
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

def confusion_metrics(y_true, p_fall, threshold=THRESHOLD_FALLS):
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

def main():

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

    # Train on all train+val subjects 
    X_train, Y_train = make_X_Y(train_val_set, dataset_processed_path)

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

    assert np.isfinite(X_train).all() and np.isfinite(X_test).all(), "Dataset contains NaN or Inf"

    csv_logger = keras.callbacks.CSVLogger(test_run_path/'metrics'/'train.log',
                                           separator=',',
                                           append=False)
    tensorboard = keras.callbacks.TensorBoard(test_run_path/'tensorboard'/'train')

    model = make_TinyCNN()
    output_bias_init(model)

    # Normalizer fit on all train+val data only; the test set is normalized with these stats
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

    # ---------- Test once ----------
    X_test_n = normalize(X_test, mean, std)
    p_fall = model.predict(X_test_n, batch_size=BATCH_SIZE, verbose=0)[:, 1]
    y_test = Y_test.argmax(axis=1)

    overall = confusion_metrics(y_test, p_fall)

    # Same McClish-standardized partial AUC as the PAUC callback in train.py (sensitivity range [MIN_TPR, 1.0])
    overall["p_auc"] = float(roc_auc_score(1 - y_test, 1 - p_fall, max_fpr=1 - MIN_TPR))
    overall["roc_auc"] = float(roc_auc_score(y_test, p_fall))

    # Cross-check against Keras's own metrics on the same data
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

    print(f"\nTest results (threshold {THRESHOLD_FALLS}) on {len(test_set)} subjects, {overall['n_windows']} windows")
    print(f"  Sensitivity: {overall['sensitivity']:.4f}  (TP={overall['tp']}, FN={overall['fn']})")
    print(f"  Specificity: {overall['specificity']:.4f}  (TN={overall['tn']}, FP={overall['fp']})")
    print(f"  pAUC (TPR >= {MIN_TPR}): {overall['p_auc']:.4f}   ROC AUC: {overall['roc_auc']:.4f}")
    print("  Per subject:")
    for subject, m in per_subject.items():
        sens = "  n/a " if m["sensitivity"] is None else f"{m['sensitivity']:.4f}"
        spec = "  n/a " if m["specificity"] is None else f"{m['specificity']:.4f}"
        print(f"    {subject}: sensitivity {sens}  specificity {spec}  (falls={m['n_falls']}, adls={m['n_adls']})")

if __name__ == "__main__":

    main()
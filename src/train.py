import os
import json
from pathlib import Path
from dotenv import load_dotenv
import numpy as np
import tensorflow as tf
import keras
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, KFold, train_test_split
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
N_SPLITS = 5
SPLIT_SEED = 5
TRAIN_SEED = 5
DATETIME = str(datetime.now().replace(microsecond=0))
TEST_SIZE = 0.15
FOLDS_RAN = 5
SUBJECTS = None
MIN_TPR = 0.98
LAST_K = 5  # EPOCHS  has to be >= LAST_K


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

class PAUC(keras.callbacks.Callback):
    def __init__(self, X, Y):
        super().__init__()
        self.X, self.y = X, Y.argmax(axis=1)
        self.scores = []

    def on_epoch_end(self, epoch, logs=None):
        p = self.model.predict(self.X, batch_size=BATCH_SIZE, verbose=0)[:, 1]
        # Flipping labels and probabilities swaps TPR with TNR (1 - FPR), mapping TPR >= MIN_TPR to FPR <= (1 - MIN_TPR).
        # This lets roc_auc_score's max_fpr compute the McClish-standardized partial AUC for the [0.98, 1.0] sensitivity range.
        score = roc_auc_score(1 - self.y, 1 - p, max_fpr=1 - MIN_TPR)
        self.scores.append(score)
        if logs is not None:
            logs["val_pauc"] = score   # so CSVLogger and TensorBoard record it too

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
   
    (runs_path/f'run_{RUN}'/'models').mkdir(parents=True, exist_ok=True)
    (runs_path/f'run_{RUN}'/'metrics').mkdir(parents=True, exist_ok=True)
    (runs_path/f'run_{RUN}'/'tensorboard').mkdir(parents=True, exist_ok=True)
    
    hparams = {
        "date_time": DATETIME,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "alpha": ALPHA_FALLS,
        "gamma": GAMMA,
        "threshold_falls": THRESHOLD_FALLS,
        "rate_falls": RATE_FALLS,
        "n_splits": N_SPLITS,
        "split_seed": SPLIT_SEED,
        "train_seed": TRAIN_SEED,
        "min_tpr" : MIN_TPR,
        "last_k_epochs" : LAST_K,
        "run_description": RUN_DESCRIPTION,
        "subjects_used": SUBJECTS,
        "dataset used" : DATASET_USED     
    }

    if DATASET_USED == "sisfall":
        train_val_set, test_set, train_val_type, test_set_type = train_test_split(sisfall_subject_list, sisfall_subject_type_list, test_size=TEST_SIZE, random_state=SPLIT_SEED, shuffle=True, stratify=sisfall_subject_type_list)
        skf = StratifiedKFold(n_splits=N_SPLITS, random_state=SPLIT_SEED, shuffle=True)
        train_val_gen = skf.split(train_val_set, train_val_type)
    elif DATASET_USED == "kfall":
        train_val_set, test_set = train_test_split(kfall_subject_list, test_size=TEST_SIZE, random_state=SPLIT_SEED, shuffle=True)
        kf = KFold(n_splits=N_SPLITS, random_state=SPLIT_SEED, shuffle=True)
        train_val_gen = kf.split(train_val_set)

    # X_test, Y_test = make_X_Y(test_set, sisfall_dataset_processed_path)
    
    with open(runs_path/f'run_{RUN}'/f'test_params.json', "w") as f:
        json.dump({'test_set':test_set, 'test_size':TEST_SIZE}, f, indent=4)

    fold_paucs = []

    for fold, (train_index, val_index) in enumerate(train_val_gen):
        
        keras.backend.clear_session()
        keras.utils.set_random_seed(TRAIN_SEED)

        if fold == FOLDS_RAN:
            break
        
        train_set = [train_val_set[i] for i in train_index]
        val_set = [train_val_set[i] for i in val_index]
        
        X_train, Y_train = make_X_Y(train_set, dataset_processed_path)
        X_val, Y_val = make_X_Y(val_set, dataset_processed_path)
        
        assert np.isfinite(X_train).all() and np.isfinite(X_val).all(), "Dataset contains NaN or Inf"

        with open(runs_path/f'run_{RUN}'/f'fold_{fold}_hparams.json', "w") as f:
            json.dump(hparams | {'train_set':train_set, 'val_set':val_set}, f, indent=4)
        
        csv_logger = keras.callbacks.CSVLogger(runs_path/f'run_{RUN}'/'metrics'/f'fold_{fold}.log', 
                                               separator=',', 
                                               append=False)
        tensorboard = keras.callbacks.TensorBoard(runs_path/f'run_{RUN}'/'tensorboard'/f'fold_{fold}')
        

        model = make_TinyCNN()
        output_bias_init(model)

        mean, std = fit_normalizer(X_train,
                                   save_path=runs_path/f'run_{RUN}'/f'norm_stats_fold_{fold}.npz')
        
        loss_fun = model_loss_fun(alpha_falls = ALPHA_FALLS, gamma = GAMMA)
        compile_model(model, loss_fun)

        X_val_n = normalize(X_val, mean, std)
        pauc_cb = PAUC(X_val_n, Y_val)
        
        model.fit(
            x=normalize(X_train, mean, std), 
            y=Y_train,
            shuffle=True, batch_size=BATCH_SIZE, epochs=EPOCHS,
            validation_data=(X_val_n, Y_val),
            callbacks=[pauc_cb, csv_logger, tensorboard],
            verbose=2)

        model.save(runs_path/f'run_{RUN}'/'models'/f'fold_{fold}.keras')
        fold_paucs.append(float(np.mean(pauc_cb.scores[-LAST_K:])))

    with open(runs_path/f'run_{RUN}'/'p_auc_val_result.json', "w") as f:
        json.dump({"p_auc_per_fold": fold_paucs,
               "p_auc_mean": float(np.mean(fold_paucs)),
               "p_auc_std": float(np.std(fold_paucs)),
               "last_k": LAST_K,
               "min_tpr": MIN_TPR}, f, indent=4)

if __name__ == "__main__":

    main()
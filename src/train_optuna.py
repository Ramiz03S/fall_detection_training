import os
import json
from pathlib import Path
from dotenv import load_dotenv
import numpy as np
from numpy import log
import tensorflow as tf
import keras
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, KFold, train_test_split
from dataset_utils import make_X_Y, fit_normalizer, normalize
from datetime import datetime
import optuna

STUDY_NAME = "study_4_kfall_pauc"  # new name: earlier studies were scored on a different objective
DATASET_USED = "kfall" # or "sisfall"
SPLIT_SEED = 5
TRAIN_SEED = 5
SEARCH_SPACE = {"alpha":[0.5, 0.8, 0.85, 0.9], "gamma":[0, 2, 3, 4]}
OBJECTIVE = "p_auc_mean_last_k"  # stored on the study so old/new objectives never mix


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

if DATASET_USED == "sisfall":
    SUBJECTS = sisfall_subject_list
elif DATASET_USED == "kfall":
    SUBJECTS = kfall_subject_list
else:
    raise ValueError(f"Unknown DATASET_USED: {DATASET_USED}")

EPOCHS = 200
BATCH_SIZE = 512
THRESHOLD_FALLS = 0.549  # monitoring metrics only, not used for scoring
RATE_FALLS = {"sisfall": 0.024, "kfall": 0.109}[DATASET_USED]
LEARNING_RATE = 0.0005
N_SPLITS = 5
DATETIME = str(datetime.now().replace(microsecond=0))
TEST_SIZE = 0.15
FOLDS_RAN = 5
MIN_TPR = 0.98
LAST_K = 5  # EPOCHS has to be >= LAST_K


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

# deprecated
def adapt_normalization_layer(tinyCNN_model_instance, X_train):
    layer = tinyCNN_model_instance.get_layer(index=1)
    layer.adapt(X_train)

def output_bias_init(tinyCNN_model_instance, rate_falls):
    dense_layer = tinyCNN_model_instance.layers[-1]
    dense_layer.bias.assign(log([1 - rate_falls, rate_falls]).astype("float32"))

def compile_model(tinyCNN_model_instance, threshold, alpha_falls, gamma, lr):
    tinyCNN_model_instance.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr), 
        jit_compile=False,
        loss=keras.losses.CategoricalFocalCrossentropy(alpha=[1 - alpha_falls, alpha_falls], gamma=gamma),
        metrics=[
            # Recall divides true_positives by the sum of true_positives and false_negatives
            keras.metrics.Recall(class_id=1, name="sensitivity", thresholds=threshold), 
            # TP (correct falls) / (TP (correct falls) + FN (Falls predicted as ADLs))
            # Of the actual falls, how many did the model catch (as falls)?
            # miss rate is (1 − sensitivity)
            keras.metrics.Recall(class_id=0, name="specificity", thresholds=1-threshold), 
            # TP (correct ADLs) / (TP (correct ADLs) + FN (ADLs predicted as Falls))
            # Of the actual negatives (ADL), how many did the model correctly reject (as falls)? 
            # 1 − specificity is the false alarm rate
            
        ]
    )
    
def train(trial : optuna.Trial):
    
    ALPHA_FALLS = trial.suggest_categorical("alpha", choices=SEARCH_SPACE["alpha"])
    GAMMA = trial.suggest_categorical("gamma", choices=SEARCH_SPACE["gamma"])
    
    RUN = f"optuna_run_a_{ALPHA_FALLS}_g_{GAMMA}"
    RUN_DESCRIPTION = ""
    
    
    devices = tf.config.list_physical_devices('GPU')
    print("number of gpu devices: ", len(devices)) 
    print("printing tf.test.is_built_with_cuda(): ", tf.test.is_built_with_cuda())
    
    load_dotenv(override=True)

    if DATASET_USED == "sisfall":
        dataset_processed_path = Path(os.environ.get("SISFALL_DATASET_PROCESSED_ROOT"))
    elif DATASET_USED == "kfall":
        dataset_processed_path = Path(os.environ.get("KFALL_DATASET_PROCESSED_ROOT"))

    print("Data path:", dataset_processed_path.resolve())
    optuna_runs_path = Path(os.environ.get("OPTUNA_RUNS_ROOT"))/DATASET_USED
   
    (optuna_runs_path/f'study_{STUDY_NAME}'/f'run_{RUN}'/'models').mkdir(parents=True, exist_ok=True)
    (optuna_runs_path/f'study_{STUDY_NAME}'/f'run_{RUN}'/'metrics').mkdir(parents=True, exist_ok=True)
    (optuna_runs_path/f'study_{STUDY_NAME}'/f'run_{RUN}'/'tensorboard').mkdir(parents=True, exist_ok=True)
    
    if DATASET_USED == "sisfall":
        train_val_set, test_set, train_val_type, test_set_type = train_test_split(sisfall_subject_list, sisfall_subject_type_list, test_size=TEST_SIZE, random_state=SPLIT_SEED, shuffle=True, stratify=sisfall_subject_type_list)
        skf = StratifiedKFold(n_splits=N_SPLITS, random_state=SPLIT_SEED, shuffle=True)
        train_val_gen = skf.split(train_val_set, train_val_type)
    elif DATASET_USED == "kfall":
        train_val_set, test_set = train_test_split(kfall_subject_list, test_size=TEST_SIZE, random_state=SPLIT_SEED, shuffle=True)
        kf = KFold(n_splits=N_SPLITS, random_state=SPLIT_SEED, shuffle=True)
        train_val_gen = kf.split(train_val_set)
    
    # X_test, Y_test = make_X_Y(test_set, dataset_processed_path)
    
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
        "min_tpr": MIN_TPR,
        "last_k": LAST_K,
        "run_description": RUN_DESCRIPTION,
        "subjects_used": SUBJECTS,
        "dataset used" : DATASET_USED
    }
    
    with open(optuna_runs_path/f'study_{STUDY_NAME}'/f'run_{RUN}'/f'test_params.json', "w") as f:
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
        
        csv_logger = keras.callbacks.CSVLogger(optuna_runs_path/f'study_{STUDY_NAME}'/f'run_{RUN}'/'metrics'/f'fold_{fold}.log', 
                                               separator=',',
                                               append=False)
        tensorboard = keras.callbacks.TensorBoard(optuna_runs_path/f'study_{STUDY_NAME}'/f'run_{RUN}'/'tensorboard'/f'fold_{fold}')
        
        with open(optuna_runs_path/f'study_{STUDY_NAME}'/f'run_{RUN}'/f'fold_{fold}_hparams.json', "w") as f:
            json.dump(hparams | {'train_set':train_set, 'val_set':val_set}, f, indent=4)
                
        
        model = make_TinyCNN()
        output_bias_init(model, rate_falls=RATE_FALLS)

        #adapt_normalization_layer(model, X_train)
        mean, std = fit_normalizer(X_train, 
                                   save_path=optuna_runs_path/f'study_{STUDY_NAME}'/f'run_{RUN}'/f'norm_stats_fold_{fold}.npz')

        compile_model(model, threshold=THRESHOLD_FALLS, alpha_falls=ALPHA_FALLS, gamma=GAMMA, lr=LEARNING_RATE)

        X_val_n = normalize(X_val, mean, std)
        pauc_cb = PAUC(X_val_n, Y_val)

        model.fit(
            x=normalize(X_train, mean, std),
            y=Y_train,
            shuffle=True, batch_size=BATCH_SIZE, epochs=EPOCHS,
            validation_data=(X_val_n, Y_val),
            callbacks=[pauc_cb, csv_logger, tensorboard],   # pauc_cb first
            verbose=2)
        
        
        model.save(optuna_runs_path/f'study_{STUDY_NAME}'/f'run_{RUN}'/'models'/f'fold_{fold}.keras')
        fold_paucs.append(float(np.mean(pauc_cb.scores[-LAST_K:])))
    
    p_auc_mean = float(np.mean(fold_paucs))
    p_auc_std = float(np.std(fold_paucs))
    
    with open(optuna_runs_path/f'study_{STUDY_NAME}'/f'run_{RUN}'/'p_auc_val_result.json', "w") as f:
        json.dump({"p_auc_per_fold": fold_paucs,
                   "p_auc_mean": p_auc_mean,
                   "p_auc_std": p_auc_std,
                   "last_k": LAST_K,
                   "min_tpr": MIN_TPR}, f, indent=4)
    
    trial.set_user_attr("p_auc_per_fold", fold_paucs)
    trial.set_user_attr("p_auc_std", p_auc_std)
    
    return p_auc_mean

def optuna_init(study_name):
    load_dotenv(override=True)  
    optuna_runs_path = Path(os.environ.get("OPTUNA_RUNS_ROOT"))
    (optuna_runs_path).mkdir(parents=True, exist_ok=True)
    
    sampler = optuna.samplers.GridSampler(search_space=SEARCH_SPACE, seed=SPLIT_SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler, storage=f"sqlite:///{str(optuna_runs_path/'tuning.db')}", study_name=study_name, load_if_exists=True)

    # guard against appending trials to a study made on another dataset or scored with another objective
    for key, value in {"dataset": DATASET_USED, "objective": OBJECTIVE}.items():
        stored = study.user_attrs.get(key)
        if stored is None and len(study.trials) == 0:
            study.set_user_attr(key, value)
        elif stored != value:
            raise ValueError(f"Study '{study_name}' has {key}={stored!r}, but this script uses {value!r}. Use a different STUDY_NAME.")

    return study       

if __name__ == "__main__":
    
    assert EPOCHS >= LAST_K, "EPOCHS must be >= LAST_K"
    
    study = optuna_init(STUDY_NAME)
    
    study.optimize(train, n_trials=len(SEARCH_SPACE["alpha"]) * len(SEARCH_SPACE["gamma"]))
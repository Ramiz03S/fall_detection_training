"""
Post-training int8 quantization of the final fall-detection TinyCNN

Loads the final model from test.py (trained on all train+val subjects)
converts it to TFLite f32 and full-int8
and compares keras vs f32 vs int8 on the held-out test subjects
at the threshold stored in hparams.json
"""
import sys
import json
import numpy as np
import keras
import tensorflow as tf
from pathlib import Path
from dotenv import load_dotenv
import os
from ai_edge_litert.interpreter import Interpreter
from dataset_utils import make_X_Y, normalize
from sklearn.metrics import confusion_matrix
import pandas as pd

# selects <DATASET>_BEST_MODEL_* env vars and the processed dataset root
DATASET_USED = "kfall" # or "sisfall"

def calib_labels(Y_train):
    """
    Pick balanced calibration window indices into global calib

    Up to 500 falls and the same number of ADLs, fixed seed
    Balanced so the rare fall class shapes the int8 activation ranges
    """
    global calib
    rng = np.random.default_rng(0)                                   
    falls = np.flatnonzero(Y_train == 1)                             
    adls  = np.flatnonzero(Y_train == 0)
    n = min(500, len(falls))                                         
    calib = np.concatenate([rng.choice(falls, n, replace=False),
                            rng.choice(adls, n, replace=False)])     

def representative_dataset():
    """Yield calibration windows one at a time for the int8 converter"""
    for i in calib:
        yield [X_train[i:i+1].astype(np.float32)]   

def quantize_model(best_model_path, export_path):
    """
    Export keras model to SavedModel then convert to TFLite

    Writes tflite_format/f32.tflite  plain conversion no quantization
    Writes tflite_format/int8.tflite full integer weights activations input and output
    Prints the TFLite analyzer report for both
    """

    model = keras.models.load_model(best_model_path, compile=False)
    model.export(export_path/"best_model", include_optimizer=False)

    converter = tf.lite.TFLiteConverter.from_saved_model(str(export_path/"best_model"))
    f32_bytes = converter.convert()
    print("\nf32 model analysis:")
    tf.lite.experimental.Analyzer.analyze(model_content=f32_bytes)
    # model without quantization, just converted into tflite format
    (export_path/"tflite_format").mkdir(parents=True, exist_ok=True)
    open(export_path/"tflite_format"/"f32.tflite", "wb").write(f32_bytes) 


    converter = tf.lite.TFLiteConverter.from_saved_model(str(export_path/"best_model"))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]                        
    converter.representative_dataset = representative_dataset                   
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8] 
    converter.inference_input_type = tf.int8                                    
    converter.inference_output_type = tf.int8                                   
    tflite_int8 = converter.convert()    
    print("\nint8 model analysis:")           
    tf.lite.experimental.Analyzer.analyze(model_content=tflite_int8)
    open(export_path/"tflite_format"/"int8.tflite", "wb").write(tflite_int8)

def keras_fall_prob(best_model_path, X):
    """Fall probability per window from the original keras model"""

    model = keras.models.load_model(best_model_path, compile=False)
    return model.predict(X, batch_size=512)[:, 1]

def tflite_fall_prob(path, X):
    """
    Fall probability per window from a TFLite model

    Runs one window per invoke
    For int8 models quantizes the input and dequantizes the output
    using the scale and zero point stored in the model
    """
    it = Interpreter(model_path=path)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    print("input :", inp["shape"], inp["dtype"], inp["quantization"])  
    print("output:", out["shape"], out["dtype"], out["quantization"])
    s_in, z_in = inp["quantization"]
    s_out, z_out = out["quantization"]

    p = np.empty(len(X), dtype=np.float32)                   
    for k in range(len(X)):
        x = X[k:k+1]                                         
        if inp["dtype"] == np.int8:                          
            # float to int8  q = round(x / scale) + zero_point
            x = np.clip(np.round(x / s_in) + z_in, -128, 127).astype(np.int8)
        it.set_tensor(inp["index"], x)
        it.invoke()
        y = it.get_tensor(out["index"])[0]                   
        if out["dtype"] == np.int8:                          
            # int8 back to float  x = (q - zero_point) * scale
            y = (y.astype(np.float32) - z_out) * s_out
        p[k] = y[1]                                          
    return p

def report(y, p, thr=0.5):
    """Sensitivity specificity and confusion counts at threshold thr"""
    # strict ">" so the keras row matches test.py's confusion_metrics() and keras.metrics.Recall
    pred = (p > thr).astype(int)                                       
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()  
    return {
        "sens": tp / (tp + fn) if tp + fn else float("nan"),            
        "spec": tn / (tn + fp) if tn + fp else float("nan"),
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,                       
    }

def main():
    """
    Load final run data and model, quantize, evaluate on test set

    Saves eval_probs.npz with test labels and per-model fall probabilities
    Prints a keras vs f32 vs int8 comparison table
    """
    global X_train
    
    load_dotenv()  
    # <DATASET>_BEST_MODEL_* point at the final model from test.py (retrained on all train+val):
    # <DATASET>_BEST_MODEL_PATH            -> runs/<dataset>/test_<dataset>/models/final.keras
    # <DATASET>_BEST_MODEL_HPARAMS_PATH    -> runs/<dataset>/test_<dataset>/hparams.json
    # <DATASET>_BEST_MODEL_NORM_STATS_PATH -> runs/<dataset>/test_<dataset>/norm_stats.npz
    prefix = DATASET_USED.upper()   # "SISFALL" or "KFALL"
    best_model_path = Path(os.environ.get(f"{prefix}_BEST_MODEL_PATH"))
    hparams_path = Path(os.environ.get(f"{prefix}_BEST_MODEL_HPARAMS_PATH"))
    norm_stats_path = Path(os.environ.get(f"{prefix}_BEST_MODEL_NORM_STATS_PATH"))

    export_path = Path(os.environ.get("QUANTIZE_EXPORT_PATH"))
    export_path.mkdir(parents=True, exist_ok=True)

    with open(hparams_path, 'r') as hparams_json:
        hparams = json.load(hparams_json)

    assert hparams["dataset used"] == DATASET_USED, \
        f"{hparams_path} is a {hparams['dataset used']} run, but DATASET_USED = {DATASET_USED}"
    if DATASET_USED == "sisfall":
        dataset_processed_path = Path(os.environ.get("SISFALL_DATASET_PROCESSED_ROOT"))
    elif DATASET_USED == "kfall":
        dataset_processed_path = Path(os.environ.get("KFALL_DATASET_PROCESSED_ROOT"))
    threshold_falls = hparams["threshold_falls"]

    # The final model was trained on all of train_val_set, so that is X_train here
    # (it supplies the calibration samples); test_set is the held-out evaluation set.
    train_val_set = hparams["train_val_set"]
    test_set = hparams["test_set"]
    X_train, Y_train = make_X_Y(train_val_set, dataset_processed_path)
    X_test, Y_test = make_X_Y(test_set, dataset_processed_path)

    norm_stats = np.load(norm_stats_path)
    mean = norm_stats['mean'] 
    std = norm_stats['std'] 

    X_train = normalize(X_train, mean, std)
    Y_train = Y_train.argmax(1)
    X_test = normalize(X_test, mean, std)
    Y_test = Y_test.argmax(1)

    # calibration windows come from the data the final model was trained on
    calib_labels(Y_train)
    # calibration range vs full train range, a narrower calib range means clipping at inference
    print("X_train[calib].min(), X_train[calib].max(): ", X_train[calib].min(), X_train[calib].max())      
    print("X_train.min(), X_train.max(): ", X_train.min(), X_train.max())      

    quantize_model(best_model_path, export_path)

    data = {
        "test": (X_test, Y_test),
    } 

    results = {}
    for name, (X, y) in data.items():                                   
        results[name] = {
            "y":     y,
            "keras": keras_fall_prob(best_model_path, X),
            "f32":   tflite_fall_prob(export_path/"tflite_format"/"f32.tflite", X),
            "int8":  tflite_fall_prob(export_path/"tflite_format"/"int8.tflite", X),
        }                                                                 

    np.savez(export_path/"eval_probs.npz",
            **{f"{dataset}_{mode}": values for dataset, result in results.items() for mode, values in result.items()}) 
    # For the test set, save the true y, and fall probabilities for keras, f32 and int8 models 
    # in the npz file under keys "test_y", "test_keras", "test_f32", "test_int8"
    

    rows = []
    for dataset, result in results.items():
        for mode in ["keras", "f32", "int8"]:
            rows.append({"set": dataset, "model": mode, **report(result["y"], result[mode], thr = threshold_falls)})
    table = pd.DataFrame(rows)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    # all print output goes to quantize_<dataset>.log instead of the console
    old_stdout = sys.stdout
    log_file = open(f"quantize_{DATASET_USED}.log","w", encoding='utf-8')
    sys.stdout = log_file
    main()
    sys.stdout = old_stdout
    log_file.close()
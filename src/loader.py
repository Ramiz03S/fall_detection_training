"""
Loads the KFall and SisFall datasets into one csv per trial, holding the accelerometer and gyroscope values of every
time point (in g and deg/s) together with a binary Label column (ADL = 0, FALL = 1).

KFall (load_kfall):
First reads each subject's excel label file and builds a dictionary that maps every fall task and trial to its fall
onset and impact frames. The task code is only written on the first trial of each task (merged cells), so the
following trials reuse the task code of the row above.
Then iterates through all subjects and trial runs of the KFall dataset. For each, it keeps the FrameCounter column and
the 6 sensor values (AccX, AccY, AccZ, GyrX, GyrY, GyrZ), dropping the TimeStamp and the 3 Euler angle columns.
KFall already provides the acceleration in g and the angular velocity in deg/s, so no unit conversion is needed.
It then labels every frame as ADL (0), except the frames from the fall onset to the fall impact (inclusive) which
are labelled as FALL (1). ADL tasks have no entry in the label files, so their trials stay ADL (0) throughout.
Finally, we save each trial's csv into another folder following the same structure as the original dataset.

SisFall (load_sisfall):
Iterates through all subjects and trial runs of the Sisfalls dataset. For each, it drops the last 3 columns of data 
associated with the second accelerometer. Then it concatenates each time point's 6 sensor values with its temporal annotation.
Following that, the sensors raw data values are converted back into the values with units using the following information form the readme file:

ADXL345:
Resolution: 13 bits
Range: +-16g

ITG3200
Resolution: 16 bits
Range: +-2000 deg/s

In order to convert the acceleration data (AD) given in bits into gravity, use this equation: 
Acceleration [g]: [(2*Range)/(2^Resolution)]*AD
For ADXL345 the multiplication factor is (2 * 16)/(2^13)

In order to convert the rotation data (RD) given in bits into angular velocity, use this equation:
Angular velocity [deg/s]: [(2*Range)/(2^Resolution)]*RD
For ITG3200 the multiplication factor is (2 * 2000)/(2^16)

It then replaces the ALERT (1) temporal labels into ADL (0) as advised by https://doi.org/10.1109/TETC.2020.3027454
and FALL (2) into (1) for later one hot encoding. 
Finally, we save back each trials csv following these changes into another folder following the same structure as
the original dataset.

"""

import os
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
import numpy as np
from tqdm import tqdm

ADXL345_factor = (2 * 16) / (2 ** 13)
ITG3200_factor = (2 * 2000) / (2 ** 16)

SubjectAdultList = [f"SA{str(i).zfill(2)}" for i in range(1, 24)]
SubjectElderlyList = [f"SE{str(i).zfill(2)}" for i in range(1, 16)]

Columns_ADXL345 = ["ADXL345_X", "ADXL345_Y", "ADXL345_Z"]
Columns_ITG3200 = ["ITG3200_X", "ITG3200_Y", "ITG3200_Z"]
Columns_MMA8451Q = ["MMA8451Q_X", "MMA8451Q_Y", "MMA8451Q_Z"]

sisfall_columns = Columns_ADXL345 + Columns_ITG3200 + Columns_MMA8451Q

kfall_subject_codes = [
    "SA06", "SA07", "SA08", "SA09", "SA10", "SA11", "SA12", "SA13",
    "SA14", "SA15", "SA16", "SA17", "SA18", "SA19", "SA20", "SA21",
    "SA22", "SA23", "SA24", "SA25", "SA26", "SA27", "SA28", "SA29",
    "SA30", "SA31", "SA32", "SA33", "SA35", "SA36", "SA37", "SA38",
]

def load_kfall():

    load_dotenv()

    kfall_dataset_path = Path(os.environ.get("KFALL_DATASET_ROOT"))
    kfall_dataset_loaded_path = Path(os.environ.get("KFALL_DATASET_LOADED_ROOT"))

    subject_fall_dicts = {}
    
    # building a dictionary of the fall onset and impact frames of every subject, fall task and trial
    for file in (kfall_dataset_path/"label_data").iterdir():
        # the first 4 characters of the label file name are the subject code (e.g. SA06)
        subject = file.name[0:4]
        (kfall_dataset_loaded_path/subject).mkdir(parents=True, exist_ok=True)

        df = pd.read_excel(file)
        fall_tasks_dicts = {}
        # each row of the label file is one trial of a fall task
        for row in range(len(df)):

            # the task code is only written on the first trial of each task (merged cells), the other rows are NaN
            # and keep the task_code of the previous row
            task_code_s = df.iloc[row]["Task Code (Task ID)"]
            if isinstance(task_code_s, str):
                # keeping only the task ID from the task code, e.g. "F01 (20)" -> "20"
                task_code = task_code_s[5:7]
                fall_tasks_dicts[task_code] = {}
        
        
            # onset and impact frames of this trial
            trial_id = df.iloc[row]["Trial ID"]
            onset_frame = df.iloc[row]["Fall_onset_frame"]
            impact_frame = df.iloc[row]["Fall_impact_frame"]

            fall_tasks_dicts[task_code][str(trial_id)] = {"onset_frame": onset_frame, "impact_frame": impact_frame}
    
        subject_fall_dicts[subject] = {"falls_info": fall_tasks_dicts}

    # labelling the sensor data of every subject's trials using the fall frames from the label files
    for subject in tqdm(kfall_subject_codes):

        (kfall_dataset_loaded_path/subject).mkdir(parents=True, exist_ok=True)

        falls_info = subject_fall_dicts[subject]["falls_info"]

        for file in (kfall_dataset_path/"sensor_data"/subject).iterdir():
            # sensor file names follow S06T20R01.csv, so [4:6] is the task ID and [8:9] the trial ID
            file_task_id = file.name[4:6]
            file_trial_id = file.name[8:9]
            file_onset_frame = None
            file_impact_frame = None

            # only fall tasks are in the label files, so ADL trials keep None as their frames
            if file_task_id in falls_info.keys():
                file_onset_frame = falls_info[file_task_id][file_trial_id]["onset_frame"]
                file_impact_frame = falls_info[file_task_id][file_trial_id]["impact_frame"]

            # keeping the FrameCounter, the 3 accelerometer and the 3 gyroscope columns, dropping the TimeStamp
            # and the Euler angles
            # no unit conversion needed as KFall already provides the acceleration in g and angular velocity in deg/s
            trial_df = pd.read_csv(file).iloc[:, [1, 2, 3, 4, 5, 6, 7]]
            
            # Labelling every frame as ADL (0) by default
            trial_df["Label"] = 0
            # Labelling the frames from fall onset to fall impact as 1 (.loc slicing includes both ends)
            if file_onset_frame is not None and file_impact_frame is not None:
                trial_df.loc[file_onset_frame:file_impact_frame, "Label"] = 1
            
            # saving the trial into another folder following the same structure as the original dataset
            trial_df.to_csv(kfall_dataset_loaded_path/subject/file.name, index=False)

def load_sisfall():
    
    load_dotenv()  
    
    sisfall_dataset_path = Path(os.environ.get("SISFALL_DATASET_ROOT"))
    sisfall_dataset_annotated_path = Path(os.environ.get("SISFALL_TEMPORAL_ANNOTATIONS_ROOT"))
    sisfall_dataset_loaded_path = Path(os.environ.get("SISFALL_DATASET_LOADED_ROOT"))
    
    for subject in tqdm(SubjectAdultList + SubjectElderlyList):
        
        (sisfall_dataset_loaded_path/subject).mkdir(parents=True, exist_ok=True)
        
        for file in (sisfall_dataset_path/subject).iterdir():
            
            if file.suffix == '.txt': # so that pd.read_csv skips non text files
                
                sensor_df = pd.read_csv(file, names=sisfall_columns)
                # TODO: assumed that the ADXL345 accelerometer was used
                sensor_df = sensor_df.iloc[:, [0,1,2,3,4,5]]
                label_df = pd.read_csv(sisfall_dataset_annotated_path/subject/file.name, names=["Label"])

                # check that sensor and label rows are equal in both files to avoid NANs
                if len(sensor_df) != len(label_df):
                    diff = len(label_df) - len(sensor_df)
                    print(f"{subject}/{file.name}: labels - sensors = {diff}")
                    n = min(len(sensor_df), len(label_df))
                    sensor_df, label_df = sensor_df.iloc[:n], label_df.iloc[:n]
                    
                trial_df = pd.concat([sensor_df, label_df], axis=1)
                
                # Conversion from bits into g and deg/sec units
                trial_df[Columns_ADXL345] = trial_df[Columns_ADXL345] * ADXL345_factor
                trial_df[Columns_ITG3200] = trial_df[Columns_ITG3200] * ITG3200_factor
                
                # replacing the ALERT into ADL as advised by https://doi.org/10.1109/TETC.2020.3027454
                trial_df["Label"] = trial_df["Label"].replace(1,0)
                # Labelling Falls as 1
                trial_df["Label"] = trial_df["Label"].replace(2,1)
                
                trial_df.to_csv(sisfall_dataset_loaded_path/subject/file.name, index=False)

if __name__ == "__main__":

    load_kfall()
    load_sisfall()
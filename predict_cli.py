import pickle
import pandas as pd
import numpy as np
import os

def load_saved_model(filepath):
    if not os.path.exists(filepath):
        print(f"\n[ERROR] Model file not found: {filepath}")
        print("Please run `python main.py --m=xgboost --d=original` first.")
        exit(1)
        
    with open(filepath, 'rb') as f:
        return pickle.load(f)

def get_input(prompt, default=None, cast_type=float):
    if default is not None:
        prompt_with_default = f"{prompt} [{default}]: "
    else:
        prompt_with_default = f"{prompt}: "
        
    while True:
        val = input(prompt_with_default).strip()
        if val == "" and default is not None:
            return cast_type(default)
        try:
            return cast_type(val)
        except ValueError:
            print(f"Invalid input. Please enter a valid {cast_type.__name__}.")
            
def get_input_choice(prompt, choices, default=None):
    if default is not None:
        prompt_with_default = f"{prompt} ({'/'.join(choices)}) [{default}]: "
    else:
        prompt_with_default = f"{prompt} ({'/'.join(choices)}): "
        
    while True:
        val = input(prompt_with_default).strip()
        if val == "" and default is not None:
            return default
        if val in choices:
            return val
        print(f"Invalid choice. Must be one of: {', '.join(choices)}")

def main():
    print("======================================================")
    print("       MEN2 Predictor - Clinical CLI Tool             ")
    print("======================================================")
    print("This tool will run the zero-miss screening model (XGBoost on original data).")
    
    model_path = 'saved_models/xgboost_original_model.pkl'
    model_dict = load_saved_model(model_path)
    
    model = model_dict['model']
    scaler = model_dict['scaler']
    feature_columns = model_dict['feature_columns']
    model_name = model_dict.get('model_name', 'XGBoost')
    optimal_threshold = model_dict.get('threshold', 0.5)

    print("\n--- Enter Patient Data ---")
    
    age = get_input("Age (years)", cast_type=float)
    gender_str = get_input_choice("Gender", ["Female", "Male"], "Female")
    gender = 1 if gender_str == "Male" else 0
    
    ret_variant = input("RET Variant (e.g. K666N, C634Y) [K666N]: ").strip()
    if ret_variant == "":
        ret_variant = "K666N"
        
    ret_risk_level = get_input("ATA RET Risk Level (1=Moderate, 2=High, 3=Highest)", default=1, cast_type=int)
    
    calcitonin_elevated_str = get_input_choice("Calcitonin elevated > upper limit", ["No", "Yes"], default="Yes")
    calcitonin_elevated = 1 if calcitonin_elevated_str == "Yes" else 0
    
    calcitonin_level_numeric = get_input("Calcitonin level numeric value (pg/mL)", cast_type=float)
    cea_level_numeric = get_input("CEA level numeric value (ng/mL) [0.0 if unknown]", default=0.0, cast_type=float)
    
    thyroid_nodules_str = get_input_choice("Thyroid nodules present", ["No", "Yes"], default="No")
    thyroid_nodules_present = 1 if thyroid_nodules_str == "Yes" else 0
    
    multiple_nodules = 0
    if thyroid_nodules_present == 1:
        multiple_nodules_str = get_input_choice("Multiple nodules present", ["No", "Yes"], default="No")
        multiple_nodules = 1 if multiple_nodules_str == "Yes" else 0
        
    family_history_str = get_input_choice("Family history of MTC", ["No", "Yes"], default="Yes")
    family_history_mtc = 1 if family_history_str == "Yes" else 0
    
    pheochromocytoma_str = get_input_choice("Pheochromocytoma present", ["No", "Yes"], default="No")
    pheochromocytoma = 1 if pheochromocytoma_str == "Yes" else 0
    
    hyperparathyroidism_str = get_input_choice("Hyperparathyroidism present", ["No", "Yes"], default="No")
    hyperparathyroidism = 1 if hyperparathyroidism_str == "Yes" else 0
    
    # Feature Derivations
    age_group_elderly = 1 if 50 < age <= 70 else 0
    age_group_middle = 1 if 30 < age <= 50 else 0
    age_group_very_elderly = 1 if age > 70 else 0
    age_group_young = 1 if age <= 30 else 0
    
    age_squared = age ** 2
    calcitonin_age_interaction = calcitonin_level_numeric * age
    nodule_severity = thyroid_nodules_present * multiple_nodules
    risk_calcitonin_interaction = ret_risk_level * calcitonin_level_numeric
    risk_age_interaction = ret_risk_level * age
    
    # Initialize all requested features to 0
    feature_dict = {col: 0.0 for col in feature_columns}
    
    # Map gathered values
    feature_dict['age'] = age
    feature_dict['gender'] = gender
    feature_dict['ret_risk_level'] = ret_risk_level
    feature_dict['calcitonin_elevated'] = calcitonin_elevated
    feature_dict['calcitonin_level_numeric'] = calcitonin_level_numeric
    feature_dict['cea_level_numeric'] = cea_level_numeric
    feature_dict['thyroid_nodules_present'] = thyroid_nodules_present
    feature_dict['family_history_mtc'] = family_history_mtc
    feature_dict['pheochromocytoma'] = pheochromocytoma
    feature_dict['hyperparathyroidism'] = hyperparathyroidism
    
    # Set one-hot variant column if it matches a model-trained variant
    variant_col = f'variant_{ret_variant}'
    if variant_col in feature_dict:
        feature_dict[variant_col] = 1.0
    else:
        print(f"\n[WARNING] Variant {ret_variant} was not in the original training columns. Proceeding without one-hot flag.")
        
    # Map derived categorical/numeric features
    if 'age_group_elderly' in feature_dict: feature_dict['age_group_elderly'] = age_group_elderly
    if 'age_group_middle' in feature_dict: feature_dict['age_group_middle'] = age_group_middle
    if 'age_group_very_elderly' in feature_dict: feature_dict['age_group_very_elderly'] = age_group_very_elderly
    if 'age_group_young' in feature_dict: feature_dict['age_group_young'] = age_group_young
    
    if 'age_squared' in feature_dict: feature_dict['age_squared'] = age_squared
    if 'calcitonin_age_interaction' in feature_dict: feature_dict['calcitonin_age_interaction'] = calcitonin_age_interaction
    if 'nodule_severity' in feature_dict: feature_dict['nodule_severity'] = nodule_severity
    if 'risk_calcitonin_interaction' in feature_dict: feature_dict['risk_calcitonin_interaction'] = risk_calcitonin_interaction
    if 'risk_age_interaction' in feature_dict: feature_dict['risk_age_interaction'] = risk_age_interaction
    
    # Create dataframe enforcing identical column ordering as training
    df_pred = pd.DataFrame([feature_dict])[feature_columns]
    
    # Scale Features
    X_scaled = scaler.transform(df_pred)
    
    # Calculate probability
    prob = model.predict_proba(X_scaled)[0, 1]
    
    # Verdict using the model's dynamically calculated optimal threshold
    pred_class = 1 if prob >= optimal_threshold else 0
    
    print("\n======================================================")
    print("                  PREDICTION RESULT                   ")
    print("======================================================")
    print(f"Algorithm Used: {model_name}")
    print(f"Optimal Threshold Set: {optimal_threshold:.4f}")
    print(f"Calculated Probability: {prob * 100:.2f}%")
    
    print("-" * 54)
    if pred_class == 1:
        print("Verdict: >> HIGH RISK (MTC Likely) <<")
        print("Clinical recommendation: Suggest further confirmation based on guidelines.")
    else:
        print("Verdict: >> LOW RISK (MTC Unlikely) <<")
        print("Clinical recommendation: Routine surveillance.")
    print("======================================================")

if __name__ == '__main__':
    main()
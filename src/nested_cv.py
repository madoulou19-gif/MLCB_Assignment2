import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (matthews_corrcoef, roc_auc_score, balanced_accuracy_score, 
                             f1_score, recall_score, precision_score, average_precision_score, confusion_matrix)
from sklearn.utils import resample
import optuna
import warnings
from sklearn.base import clone
from collections import Counter # <-- NEW: Used to count feature frequencies -- imported after task 3 completion for task 4

# suppress harmless scikit-learn warnings during the thousands of training runs
warnings.filterwarnings('ignore')

# suppress Optuna's massive wall of text
optuna.logging.set_verbosity(optuna.logging.WARNING)

class RepeatedNestedCV:
    """
    A class to perform Repeated Nested Cross-Validation (rnCV) for clinical classification tasks.
    It integrates strict pipeline preprocessing to prevent data leakage, uses Optuna for 
    hyperparameter tuning, and calculates Bootstrap 95% CIs for the median metrics.
    """
    
    def __init__(self, estimators, param_spaces, num_cols, cat_cols, feature_selector=None, R=10, N=5, K=3, random_state=42):
        # store the dictionary of untrained models (e.g., {'Random Forest': RandomForestClassifier()})
        self.estimators = estimators           
        
        # store the Optuna hyperparameter spaces (functions) OR empty dictionaries for the baseline
        self.param_spaces = param_spaces       
        
        # lists of column names to tell the pipeline how to treat different types of data
        self.num_cols = num_cols              
        self.cat_cols = cat_cols               
        
        # --- NEW: Accept an optional Feature Selector --- added for task 4 after task 3 completion
        self.feature_selector = feature_selector
        self.feature_counts = Counter() # keep track of which features are selected

        # cross-validation structural settings from the assignment (R=10, N=5, K=3)
        self.R = R                             
        self.N = N                             
        self.K = K                             
        self.random_state = random_state       
        
        # dictionary to store the final aggregated metrics for each algorithm
        self.results_ = {}                     
        
    def _build_pipeline(self, estimator):
        """Builds a leakage-proof preprocessing pipeline. Everything inside this is fit ONLY on the training folds."""
        
        # Step 1: handling numerical data (impute missing with mean -> scale with StandardScaler)
        num_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler())
        ])
        
        # Step 2: handling categorical data (Impute missing with most frequent -> convert to 1s and 0s via One-Hot)
        cat_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        # Step 3: combine them into a single preprocessor that routes the correct columns to the correct transformer
        preprocessor = ColumnTransformer(transformers=[
            ('num', num_transformer, self.num_cols),
            ('cat', cat_transformer, self.cat_cols)
        ])
        
        # --- NEW: Dynamically build the pipeline steps --- 
        # created for task 4 and replaces the previous task 3 code part commented below so it doesnt run for task 4
        steps = [('preprocessor', preprocessor)]
        
        if self.feature_selector is not None:
            # if a selector is provided, add it to the pipeline!!!
            steps.append(('selector', clone(self.feature_selector)))
            
        steps.append(('classifier', clone(estimator)))
        
        return Pipeline(steps=steps)
    

        # Step 4: Attach the machine learning algorithm to the very end of the preprocessing chain
        # clone the estimator so it is perfectly fresh for every single fold cause i got an error  
        #archived pipeline logic used in task 3 but changed for task 4
        #return Pipeline(steps=[
        #    ('preprocessor', preprocessor),
        #    ('classifier', clone(estimator))
        #])

    def _evaluate_metrics(self, y_true, y_pred, y_prob):
        """Calculates all 8 required clinical evaluation metrics based on the test fold predictions."""
        
        # extract the True Negatives, False Positives, False Negatives, and True Positives from the confusion matrix
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        # calculate Specificity manually since sklearn doesn't have a direct function for it
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        # return a dictionary of the calculated metrics for this specific iteration
        return {
            'MCC': matthews_corrcoef(y_true, y_pred),
            'AUC': roc_auc_score(y_true, y_prob),
            'Balanced Accuracy': balanced_accuracy_score(y_true, y_pred),
            'F1 Score': f1_score(y_true, y_pred),
            'Recall (Sensitivity)': recall_score(y_true, y_pred),
            'Specificity': specificity,
            'Precision': precision_score(y_true, y_pred, zero_division=0),
            'PRAUC': average_precision_score(y_true, y_prob)
        }

    def run(self, X, y, tune_hyperparameters=True):
        """Executes the full rnCV logic (Phase 2) OR the Baseline CV (Phase 1) if tuning is switched off."""
        """Executes the CV loops and tracks feature selection frequencies.""" #new comment for task 4
        
        # print a status message to let us know which mode the code is running in
        mode = "Tuning enabled (Optuna)" if tune_hyperparameters else "Tuning disabled (Baseline)"
        print(f"Starting rnCV: {self.R} Repeats | {self.N} Outer Folds | {self.K} Inner Folds | Mode: {mode}\n" + "="*70)
        
        # define the OUTER LOOP: Using Stratified K-Fold to maintain the 54/46 class balance across all splits
        outer_cv = RepeatedStratifiedKFold(n_splits=self.N, n_repeats=self.R, random_state=self.random_state)
        
        # loop through each algorithm in our dictionary one by one
        for name, estimator in self.estimators.items():
            print(f"Evaluating algorithm: {name}...")
            
            # create an empty list to store the 50 results (10 repeats * 5 folds) for this specific algorithm
            model_metrics = []
            
            # start the OUTER LOOP splits
            for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X, y)):
                # slice the data into Training and Testing sets for this specific fold
                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
                
                # build a fresh, untrained pipeline for this fold
                pipeline = self._build_pipeline(estimator)
                
                # --- PHASE 2 LOGIC: INNER LOOP TUNING (OPTUNA) ---
                if tune_hyperparameters:
                    
                    # define the Optuna "Objective" function that it will try to maximize
                    def objective(trial):
                        # fetch the hyperparameter boundaries we defined in the notebook for this algorithm
                        params = self.param_spaces[name](trial)
                        
                        # apply these guessed parameters to our pipeline
                        pipeline.set_params(**params)
                        
                        # define the INNER LOOP (K=3) to test these parameters
                        inner_cv = StratifiedKFold(n_splits=self.K, shuffle=True, random_state=self.random_state)
                        
                        # Run the inner loop and evaluate it using the F1 Score (chosen due to clinical class imbalance)
                        # n_jobs is set to 1 instead of -1 (all cores) to prevent Out of Memory (OOM) crashes cause this happened and had to re-run all.
                        # n_jobs=-1 duplicates the dataset and model state in RAM for every CPU core. 
                        # for memory-intensive algorithms like CatBoost executing thousands of Optuna trials, instantly exceeds available RAM, and sequential execution (n_jobs=1) guarantees stability.
                        scores = cross_val_score(pipeline, X_train, y_train, cv=inner_cv, scoring='f1', n_jobs=1)
                        
                        # return the average F1 score to Optuna so it knows if its guess was good or bad
                        return scores.mean()
                    
                    # create the Optuna study and tell it to maximize the F1 score over 50 trials (as per the hint)
                    study = optuna.create_study(direction="maximize")
                    study.optimize(objective, n_trials=50)
                    
                    # once the 50 trials are done get the absolute best parameters and apply them to the pipeline
                    pipeline.set_params(**study.best_params)
                    
                    # train this fully optimized pipeline on the entire Outer training set
                    pipeline.fit(X_train, y_train)
                    
                # --- PHASE 1 LOGIC: BASELINE (NO TUNING) ---
                else:
                    #just train the pipeline using the default scikit-learn settings
                    pipeline.fit(X_train, y_train)
                
                ### ---ADDED THIS PART IN BETWEEN FOR TASK 4 - DIDN'T EXIST IN TASK 3
                # --- NEW: FEATURE SELECTION TRACKING LOGIC ---
                # check if we asked the pipeline to do feature selection
                if self.feature_selector is not None:
                    # get the names of all features AFTER they went through One-Hot Encoding
                    feature_names = pipeline.named_steps['preprocessor'].get_feature_names_out()
                    # get the True/False mask of which features won
                    selected_mask = pipeline.named_steps['selector'].get_support()
                    # keep only the names of the winning features
                    winning_features = feature_names[selected_mask]
                    # add them to our tally!
                    self.feature_counts.update(winning_features)

                # --- PREDICT ON THE OUTER TEST FOLD ---
                # predict and evaluate
                # now we test the trained pipeline on the X_test data which it has never seen before
                y_pred = pipeline.predict(X_test)
                
                # we need predict_proba (probability scores) to calculate AUC and PRAUC
                y_prob = pipeline.predict_proba(X_test)[:, 1] 
                
                # calculate the 8 metrics for this fold and save them to our list
                iteration_scores = self._evaluate_metrics(y_test, y_pred, y_prob)
                model_metrics.append(iteration_scores)
            
            # --- STATISTICAL AGGREGATION (BOOTSTRAP CI OF THE MEDIAN) ---
            # convert the list of 50 metric results into a Pandas DataFrame
            metrics_df = pd.DataFrame(model_metrics)
            summary = {}
            
            # loop through each of the 8 metrics (MCC, AUC, etc)
            for col in metrics_df.columns:
                values = metrics_df[col].values
                
                # calculate the standard edian of the 50 evaluation points (requirement for Step 3.2)
                median_val = np.median(values)
                
                # implement Bootstrap Resampling (hint from the assignment)
                # we sample the 50 results WITH replacement 1000 times taking the median each time
                boot_medians = [np.median(resample(values)) for _ in range(1000)]
                
                # calculate the 95% CI by finding the 2.5% and 97.5% marks of our 1000 bootstraps
                ci_low = np.percentile(boot_medians, 2.5)
                ci_high = np.percentile(boot_medians, 97.5)
                
                # format the final string to look clean in the final table (e.g., "0.850 (95% CI: 0.810 - 0.890)")
                summary[col] = f"{median_val:.3f} (95% CI: {ci_low:.3f} - {ci_high:.3f})"
                
            # save the summarized metrics for this algorithm to our results dictionary
            self.results_[name] = summary
            print(f"Finished {name} successfully.\n")
            
        # once all algorithms are done, transpose the dictionary into a DataFrame and return it as the final table
        return pd.DataFrame(self.results_).T


    
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, mean_absolute_error, r2_score,
    confusion_matrix, classification_report
)


def evaluate_classification(y_true, y_pred, model_name="Model", target_names=None, output_dict=False, return_df=False):
    accuracy = accuracy_score(y_true, y_pred)
    precision_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
    recall_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    precision_weighted = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall_weighted = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=target_names, output_dict=True, zero_division=0)
    
    results = {
        'model_name': model_name,
        'task_type': 'classification',
        'metrics': {
            'accuracy': accuracy,
            'precision_macro': precision_macro,
            'recall_macro': recall_macro,
            'f1_macro': f1_macro,
            'precision_weighted': precision_weighted,
            'recall_weighted': recall_weighted,
            'f1_weighted': f1_weighted,
        },
        'confusion_matrix': cm,
        'classification_report': report,
        'target_names': target_names
    }
    
    if return_df:
        return metrics_to_dataframe(results)
    
    if output_dict:
        return results
    
    print_classification_report(results)
    return results


def evaluate_regression(y_true, y_pred, model_name="Model", output_dict=False, return_df=False):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    results = {
        'model_name': model_name,
        'task_type': 'regression',
        'metrics': {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
        }
    }
    
    if return_df:
        return metrics_to_dataframe(results)
    
    if output_dict:
        return results
    
    print_regression_report(results)
    return results


def evaluate_model(y_true, y_pred, model_name="Model", task_type=None, target_names=None, output_dict=False, print_report=True):
    if task_type is None:
        raise ValueError(
            "task_type must be explicitly specified as 'classification' or 'regression'. "
            "Automatic task type detection is disabled to ensure consistent evaluation."
        )
    
    if task_type == 'classification':
        if print_report:
            evaluate_classification(y_true, y_pred, model_name, target_names, output_dict=False, return_df=False)
        results = evaluate_classification(y_true, y_pred, model_name, target_names, output_dict=True, return_df=False)
        return metrics_to_dataframe(results)
    elif task_type == 'regression':
        if print_report:
            evaluate_regression(y_true, y_pred, model_name, output_dict=False, return_df=False)
        results = evaluate_regression(y_true, y_pred, model_name, output_dict=True, return_df=False)
        return metrics_to_dataframe(results)
    else:
        raise ValueError(f"Unknown task_type: {task_type}. Use 'classification' or 'regression'.")


def print_classification_report(results):
    model_name = results['model_name']
    metrics = results['metrics']
    cm = results['confusion_matrix']
    report = results['classification_report']
    target_names = results['target_names']
    
    print("=" * 70)
    print(f" MODEL EVALUATION REPORT: {model_name}")
    print("=" * 70)
    print(f"Task Type: Classification")
    print()
    
    print("┌" + "─" * 68 + "┐")
    print("│" + " " * 20 + "OVERALL METRICS" + " " * 33 + "│")
    print("├" + "─" * 68 + "┤")
    print(f"│  Accuracy:          {metrics['accuracy']:>10.4f}                                      │")
    print(f"│  Precision (Macro): {metrics['precision_macro']:>10.4f}                                      │")
    print(f"│  Recall (Macro):    {metrics['recall_macro']:>10.4f}                                      │")
    print(f"│  F1 Score (Macro):  {metrics['f1_macro']:>10.4f}                                      │")
    print(f"│  Precision (Wtd):   {metrics['precision_weighted']:>10.4f}                                      │")
    print(f"│  Recall (Wtd):      {metrics['recall_weighted']:>10.4f}                                      │")
    print(f"│  F1 Score (Wtd):    {metrics['f1_weighted']:>10.4f}                                      │")
    print("└" + "─" * 68 + "┘")
    print()
    
    print("┌" + "─" * 68 + "┐")
    print("│" + " " * 24 + "CONFUSION MATRIX" + " " * 29 + "│")
    print("├" + "─" * 68 + "┤")
    
    n_classes = cm.shape[0]
    if target_names is None:
        target_names = [f"Class {i}" for i in range(n_classes)]
    
    header = "│" + " " * 12
    for name in target_names:
        header += f"│{name:^10}"
    header += "│"
    print(header)
    print("├" + "─" * 12 + ("┼" + "─" * 10) * n_classes + "┤")
    
    for i, name in enumerate(target_names):
        row = f"│{name:^12}"
        for j in range(n_classes):
            row += f"│{cm[i, j]:^10}"
        row += "│"
        print(row)
    
    print("└" + "─" * 12 + ("┴" + "─" * 10) * n_classes + "┘")
    print("  (Rows = True Labels, Columns = Predicted Labels)")
    print()
    
    print("┌" + "─" * 68 + "┐")
    print("│" + " " * 24 + "CLASSIFICATION REPORT" + " " * 24 + "│")
    print("├" + "─" * 68 + "┤")
    print(f"│{'Class':^14}│{'Precision':^10}│{'Recall':^10}│{'F1-Score':^10}│{'Support':^10}│")
    print("├" + "─" * 14 + "┼" + "─" * 10 + "┼" + "─" * 10 + "┼" + "─" * 10 + "┼" + "─" * 10 + "┤")
    
    for label, metrics in report.items():
        if label in ('accuracy', 'macro avg', 'weighted avg'):
            continue
        class_name = target_names[int(label)] if target_names and label.isdigit() else label
        print(f"│{class_name:^14}│{metrics['precision']:^10.4f}│{metrics['recall']:^10.4f}│{metrics['f1-score']:^10.4f}│{metrics['support']:^10.0f}│")
    
    print("├" + "─" * 14 + "┼" + "─" * 10 + "┼" + "─" * 10 + "┼" + "─" * 10 + "┼" + "─" * 10 + "┤")
    print(f"│{'Macro Avg':^14}│{report['macro avg']['precision']:^10.4f}│{report['macro avg']['recall']:^10.4f}│{report['macro avg']['f1-score']:^10.4f}│{report['macro avg']['support']:^10.0f}│")
    print(f"│{'Weighted Avg':^14}│{report['weighted avg']['precision']:^10.4f}│{report['weighted avg']['recall']:^10.4f}│{report['weighted avg']['f1-score']:^10.4f}│{report['weighted avg']['support']:^10.0f}│")
    print("└" + "─" * 14 + "┴" + "─" * 10 + "┴" + "─" * 10 + "┴" + "─" * 10 + "┴" + "─" * 10 + "┘")
    print("=" * 70)
    print()


def print_regression_report(results):
    model_name = results['model_name']
    metrics = results['metrics']
    
    print("=" * 70)
    print(f" MODEL EVALUATION REPORT: {model_name}")
    print("=" * 70)
    print(f"Task Type: Regression")
    print()
    
    print("┌" + "─" * 68 + "┐")
    print("│" + " " * 22 + "REGRESSION METRICS" + " " * 28 + "│")
    print("├" + "─" * 68 + "┤")
    print(f"│  Mean Squared Error (MSE):   {metrics['mse']:>12.4f}                                │")
    print(f"│  Root Mean Squared Error (RMSE): {metrics['rmse']:>9.4f}                                │")
    print(f"│  Mean Absolute Error (MAE):  {metrics['mae']:>12.4f}                                │")
    print(f"│  R2 Score:                   {metrics['r2']:>12.4f}                                │")
    print("└" + "─" * 68 + "┘")
    print()
    
    if metrics['r2'] >= 0.9:
        interpretation = "Excellent fit (R2 >= 0.9)"
    elif metrics['r2'] >= 0.7:
        interpretation = "Good fit (0.7 <= R2 < 0.9)"
    elif metrics['r2'] >= 0.5:
        interpretation = "Moderate fit (0.5 <= R2 < 0.7)"
    elif metrics['r2'] >= 0.3:
        interpretation = "Weak fit (0.3 <= R2 < 0.5)"
    else:
        interpretation = "Poor fit (R2 < 0.3)"
    
    print(f" Model Interpretation: {interpretation}")
    print("=" * 70)
    print()


def compare_models(results_list):
    if not results_list:
        print("No results to compare.")
        return None
    
    task_type = results_list[0]['task_type']
    
    print("=" * 100)
    print(" MODEL COMPARISON REPORT")
    print("=" * 100)
    print()
    
    if task_type == 'classification':
        print("┌" + "─" * 100 + "┐")
        print("│" + " " * 40 + "CLASSIFICATION MODELS COMPARISON" + " " * 33 + "│")
        print("├" + "─" * 100 + "┤")
        print(f"│{'Model':<25}│{'Accuracy':^10}│{'Precision':^10}│{'Recall':^10}│{'F1-Score':^10}│{'R2 (Wtd)':^10}│")
        print("├" + "─" * 25 + "┼" + "─" * 10 + "┼" + "─" * 10 + "┼" + "─" * 10 + "┼" + "─" * 10 + "┼" + "─" * 10 + "┤")
        
        for results in results_list:
            m = results['metrics']
            print(f"│{results['model_name']:<25}│{m['accuracy']:^10.4f}│{m['precision_weighted']:^10.4f}│{m['recall_weighted']:^10.4f}│{m['f1_weighted']:^10.4f}│{'N/A':^10}│")
        
        print("└" + "─" * 25 + "┴" + "─" * 10 + "┴" + "─" * 10 + "┴" + "─" * 10 + "┴" + "─" * 10 + "┴" + "─" * 10 + "┘")
        
    elif task_type == 'regression':
        print("┌" + "─" * 100 + "┐")
        print("│" + " " * 40 + "REGRESSION MODELS COMPARISON" + " " * 37 + "│")
        print("├" + "─" * 100 + "┤")
        print(f"│{'Model':<25}│{'MSE':^12}│{'RMSE':^12}│{'MAE':^12}│{'R2':^12}│")
        print("├" + "─" * 25 + "┼" + "─" * 12 + "┼" + "─" * 12 + "┼" + "─" * 12 + "┼" + "─" * 12 + "┤")
        
        for results in results_list:
            m = results['metrics']
            print(f"│{results['model_name']:<25}│{m['mse']:^12.4f}│{m['rmse']:^12.4f}│{m['mae']:^12.4f}│{m['r2']:^12.4f}│")
        
        print("└" + "─" * 25 + "┴" + "─" * 12 + "┴" + "─" * 12 + "┴" + "─" * 12 + "┴" + "─" * 12 + "┘")
    
    print()
    print("=" * 100)
    print()
    
    return results_list


def metrics_to_dataframe(results):
    m = results['metrics']
    if results['task_type'] == 'classification':
        df = pd.DataFrame({
            'Model': [results['model_name']] * 7,
            'Metric': ['Accuracy', 'Precision (Macro)', 'Recall (Macro)', 'F1-Score (Macro)',
                      'Precision (Weighted)', 'Recall (Weighted)', 'F1-Score (Weighted)'],
            'Value': [m['accuracy'], m['precision_macro'], m['recall_macro'], m['f1_macro'],
                     m['precision_weighted'], m['recall_weighted'], m['f1_weighted']],
            'Task Type': ['classification'] * 7
        })
    else:
        df = pd.DataFrame({
            'Model': [results['model_name']] * 4,
            'Metric': ['Mean Squared Error (MSE)', 'Root Mean Squared Error (RMSE)',
                      'Mean Absolute Error (MAE)', 'R2 Score'],
            'Value': [m['mse'], m['rmse'], m['mae'], m['r2']],
            'Task Type': ['regression'] * 4
        })
    return df

import matplotlib.pylot as plt
import numpy as np

def dataset_stats(emails: list) -> dict:
    """Return a dict with num_emails, num_spam, num_not_spam and num_empty_messages."""
    num_emails = 0
    num_spam = 0
    num_not_spam = 0
    num_empty_messages = 0 
    for email in emails:
        num_emails+=1
        if email.is_spam:
            num_spam+=1
        else:
            num_not_spam+=1
        if email.message.strip() == '':
            num_empty_messages+=1
    return {
        'num_emails':num_emails,
        'num_spam':num_spam,
        'num_not_spam':num_not_spam,
        'num_empty_messages':num_empty_messages
    }


def top_words(counts: dict, k: int = 20) -> list:
    """Return the k words with the highest counts, as (word, count) pairs."""
    sorted_word_count = sorted(counts.items(),key = lambda x: x[1], reverse = True)
    return sorted_word_count[:k]


def results_table(results: dict) -> list:
    """Turn {detector name: metrics dict} into a list of rows, one row per detector per testset."""
    results_table = []
    for detector_name, test_sets_results in results.items():
        for test_set, metrics in test_sets_results.items():
            compare_metrics = ["accuracy", "precision","recall","f1", "tp", "tn","fp","fpr", "fn", "fnr"]
            metrics_dict = {metric:metrics[metric] for metric in compare_metrics}
            results_table.append({'detector_name':detector_name,'test_set':test_set}.update(metrics_dict))
    return results_table


def plot_confusion_matrix(metrics:dict):
    "Draw confusion matrix with number of tp,tn,fp,fn using matplotlib"
    fig, ax = plt.subplots(figsize=(8,8))

    cm = np.array([[metrics['tn'],metrics['fp']],
                   [metrics['fn'],metrics['tp']]])

    ax.imshow(cm,cmap = 'Blues') #cmap mean highest value dark blue, lower value with lighter blue)

    ax.set_xticks([0, 1], labels=["Not spam", "Spam"])   # trục ngang: thay số 0,1 bằng chữ
    ax.set_yticks([0, 1], labels=["Not spam", "Spam"])
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title('Confusion matrix')

    ax.text(1, 0, f"FP: {cm[0,1]}", ha="center", va="center")
    ax.text(1, 1, f"TP: {cm[1,1]}", ha="center", va="center")
    ax.text(0, 0, f"TN: {cm[0,0]}", ha="center", va="center")
    ax.text(0, 1, f"FN: {cm[1,0]}", ha="center", va="center")

    fig.tight_layout()
    return fig




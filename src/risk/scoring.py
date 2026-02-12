def compute_risk(predictions, warning_threshold, alert_threshold):
    total = len(predictions)
    demo_calls = sum(predictions)
    ratio = demo_calls / total if total > 0 else 0

    if ratio >= alert_threshold:
        status = "WARNING"
    elif ratio >= warning_threshold:
        status = "WASPADA"
    else:
        status = "NORMAL"

    return ratio, status

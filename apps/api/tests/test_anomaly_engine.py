from attention_atlas.services.anomaly_engine import AnomalyEngine


def test_shift_anomaly_detected():
    engine = AnomalyEngine.default()

    baseline = [0.9, 0.1]
    shifted = [0.0, 1.0]

    # Prime history beyond min token index and warmup.
    for idx in range(6):
        engine.evaluate(token_index=idx, layer=0, head=0, weights=baseline, entropy=0.2)

    anomalies = engine.evaluate(token_index=7, layer=0, head=0, weights=shifted, entropy=0.2)
    assert any(a["type"] == "shift" for a in anomalies)


def test_dispersion_anomaly_detected():
    engine = AnomalyEngine.default()

    high_entropy = [0.25, 0.25, 0.25, 0.25]
    for idx in range(8):
        engine.evaluate(token_index=idx, layer=0, head=0, weights=high_entropy, entropy=0.2)
    anomalies = engine.evaluate(token_index=9, layer=0, head=0, weights=high_entropy, entropy=4.0)
    assert any(a["type"] == "dispersion" for a in anomalies)

BASE_B = 2.0
BASE_C = 5.0
DIS_B = 1.5
DIS_C = 3.0


def want_mode(regime, tilt_max, disagreement, budget):
    k = 1.6 - 0.8 * (budget / 100.0)
    if regime == "Suspicious_Drift" or tilt_max > BASE_C * k or disagreement > DIS_C:
        return "C"
    if tilt_max > BASE_B * k or disagreement > DIS_B:
        return "B"
    return "A"

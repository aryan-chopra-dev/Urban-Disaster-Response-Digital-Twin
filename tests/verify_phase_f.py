"""Phase F verification"""
from src.nlp.nlp_pipeline import analyze_text

tests = [
    ("flood", "Flash flood on 5th Avenue. Several vehicles trapped in rising water near bridge underpass."),
    ("fire", "Apartment building fire at Broadway. Smoke visible from multiple blocks."),
    ("structural", "Partial facade collapse at Fulton Street. Debris on sidewalk."),
    ("traffic_accident", "Multi-vehicle collision on Queens Blvd. Serious injuries reported."),
    ("general_emergency", "Gas leak reported at Canal Street. Residents being evacuated."),
]

all_correct = True
for expected_type, t in tests:
    res = analyze_text(t)
    correct = res["incident_type"] == expected_type
    if not correct:
        all_correct = False
    status = "PASS" if correct else "FAIL"
    print(f"[{status}] Expected={expected_type:20s} Got={res['incident_type']:20s} Sev={res['severity']:8s} Conf={res['confidence']:.3f}")

print()
if all_correct:
    print("Phase F: NLP pipeline verification PASSED (5/5 correct)")
else:
    print("Phase F: NLP pipeline verification PARTIAL - check mismatches above")

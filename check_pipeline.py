import joblib
from sklearn.utils.validation import check_is_fitted

try:
    p = joblib.load("pipeline.pkl")
    print("Loaded object type:", type(p))
    try:
        check_is_fitted(p)
        print("✅ Pipeline is fitted and ready to use.")
    except Exception as e:
        print("❌ Pipeline not fitted:", type(e).__name__, e)
        if hasattr(p, "steps"):
            print("Pipeline steps:", p.steps)
except FileNotFoundError as fe:
    print("pipeline.pkl not found in this folder. Put pipeline.pkl here or run the Colab export.")
    print(fe)
except Exception as ex:
    print("Unexpected error while loading pipeline.pkl:", type(ex).__name__, ex)

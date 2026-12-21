import importlib.util
import os

# Service folders aren't packages (each is its own Docker image), so load the module by path.
_path = os.path.join(os.path.dirname(__file__), "..", "evaluation_service", "evaluation_service.py")
_spec = importlib.util.spec_from_file_location("evaluation_service_main", _path)
evaluation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluation)


def test_classify():
    assert evaluation.classify(1, 1) == "TP"
    assert evaluation.classify(0, 0) == "TN"
    assert evaluation.classify(1, 0) == "FP"
    assert evaluation.classify(0, 1) == "FN"

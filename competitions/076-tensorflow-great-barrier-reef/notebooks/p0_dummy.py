from importlib import import_module

env = import_module("greatbarrierreef").make_env()
for _, prediction in env.iter_test():
    if list(prediction.columns) != ["row_num", "annotations"] or len(prediction) != 1:
        raise ValueError("Unexpected prediction template from the competition API")
    prediction["annotations"] = "0.5 0 0 1 1"
    env.predict(prediction)

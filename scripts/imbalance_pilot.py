"""Compare two training-only imbalance treatments on MobileNetV4 fold 0."""


from drtl.config import PROJECT_ROOT
from drtl.run import run_experiment


def main():
    root = PROJECT_ROOT / "outputs" / "imbalance-pilot"
    for variant, resample in (("weighted-loss", False), ("balanced-sampling", True)):
        target = root / variant
        settings = {"training": {"balanced_sampling": resample, "class_weighted_loss": not resample,
                                 "mixed_precision": False, "num_workers": 0}}
        run_experiment("mobilenetv4", "feature_extraction", 0, overrides=settings,
                       output_root=target / "checkpoints", results_dir=target / "runs")


if __name__ == "__main__":
    main()

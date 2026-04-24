from pathlib import Path

from mini_pointnetpp_pipeline import MiniPointNetConfig, export_saved_relative_corners_results


def main() -> None:
    project = Path(__file__).resolve().parent
    cfg = MiniPointNetConfig(
        project_dir=project,
        relative_corners_checkpoint_path=project / "relative_corners_full_data_1000epoch_best.pt",
        relative_corners_history_path=project / "relative_corners_full_data_1000epoch_history.json",
        relative_corners_test_metrics_path=project / "relative_corners_full_data_1000epoch_test_metrics.json",
        relative_corners_test_predictions_path=project / "relative_corners_full_data_1000epoch_test_predictions.json",
    )
    report = export_saved_relative_corners_results(cfg, eval_splits=("test",))
    print(report["metrics"]["test_metrics"])


if __name__ == "__main__":
    main()

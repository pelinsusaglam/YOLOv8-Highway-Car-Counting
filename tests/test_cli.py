"""Tests for CLI argument parsing and execution."""

from highway_car_counting.cli import build_parser, main


def test_cli_parser_defaults():
    parser = build_parser()
    args = parser.parse_args(["--source", "highway.mp4"])
    assert args.source == "highway.mp4"
    assert args.model == "models/yolov8n.pt"
    assert args.output == "outputs/counted.mp4"
    assert args.width == 1280
    assert args.line_ratio == 0.625
    assert args.conf == 0.25


def test_cli_runs_pipeline_with_mocked_run(monkeypatch):
    captured = {}

    def fake_run(self):
        captured["source"] = self.config.source
        captured["output_path"] = self.config.output_path
        captured["target_width"] = self.config.target_width
        return {
            "frames_processed": 10,
            "avg_fps": 25.0,
            "incoming_total": 3,
            "outgoing_total": 2,
            "total_vehicles": 5,
            "by_class": {"car": {"incoming": 3, "outgoing": 2, "total": 5}},
            "output_path": None,
        }

    monkeypatch.setattr(
        "highway_car_counting.cli.HighwayCountingPipeline.run", fake_run
    )
    exit_code = main(["--source", "0", "--output", "none", "--width", "0"])
    assert exit_code == 0
    assert captured["source"] == 0
    assert captured["output_path"] is None
    assert captured["target_width"] is None
